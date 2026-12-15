"""Independent raw/projected evaluation for stage-two IFC1 streams."""
import argparse
import math
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.linalg import inv as lapack_inv
from scipy.optimize import linear_sum_assignment

from audit.usgs_matching import load_splib, match_one
from emit_ifc_receiver import features, forward, unpack
from gpu_opt import endmember_diagnostics, normalize_jobs
from opt_common import (canonical_hash, features_idx, file_record, now, read, save,
                        save_npy, sha, writecsv)


def receiver_model(path):
    """Match the MATLAB receiver's float32 inverse, while retaining M_raw."""
    w, s, h = unpack(path)
    w = {key: value.astype(np.float32) for key, value in w.items()}
    s = {key: value.astype(np.float32) for key, value in s.items()}
    p = int(h["p"])
    Q = ((np.eye(p, dtype=np.float32) + np.tril(w["L_par"], -1)) @ s["Q0"] @
         (np.diag(np.exp(w["r_log"].reshape(-1))) + np.triu(w["R_par"], 1)))
    inverse = lapack_inv(Q)
    Z = s["sD"] * (np.float32(np.sqrt(p)) * inverse[:-1])
    M_raw = s["Up"] @ Z + s["my"]
    M = np.maximum(M_raw, 0)
    if not np.isfinite(M).all() or not np.isfinite(M_raw).all():
        raise FloatingPointError("Non-finite receiver endmember")
    if w["W3"].shape[0] != M.shape[1]:
        raise ValueError("Abundance and endmember dimensions differ")
    return ({key: value.astype(float) for key, value in w.items()}, s, h,
            M.astype(float), Z, inverse[-1:], M_raw.astype(float))


def make_python_abundance(w, h, destination, chunk_size=32768):
    """Software-demo fallback; never accepted as formal native verification."""
    N = int(h["H"] * h["W"])
    p_end = int(w["W3"].shape[0])
    abundance = np.memmap(destination, dtype="<f4", mode="w+", shape=(N, p_end))
    for first in range(0, N, chunk_size):
        last = min(N, first + chunk_size)
        coordinates = features_idx(h["H"], h["W"], h["K"], np.arange(first, last))
        abundance[first:last] = forward(w, coordinates).T
    abundance.flush()
    return np.memmap(destination, dtype="<f4", mode="r", shape=(N, p_end)), {
        "backend": "python_float64_mlp_software_only", "formal_native_verified": False,
        "native_A_sha256": sha(destination),
    }


def verify_native(task, w, h, M, M_raw, prefix, receiver_protocol, chunk_size=32768):
    prefix = Path(prefix)
    abundance_path = Path(str(prefix) + "_A.f32")
    native_path = Path(str(prefix) + "_native.mat")
    done_path = Path(str(prefix) + ".json")
    for path in [abundance_path, native_path, done_path]:
        if not path.exists():
            raise FileNotFoundError(f"Formal MATLAB product missing: {path}")
    native = loadmat(native_path, simplify_cells=True)
    N, p_end = int(h["H"] * h["W"]), M.shape[1]
    abundance = np.memmap(abundance_path, dtype="<f4", mode="r", shape=(N, p_end))
    max_A = max_X = max_X_raw = 0.0
    sample_idx = np.asarray(native["sample_idx"], int).ravel() - 1
    for first in range(0, N, chunk_size):
        last = min(N, first + chunk_size)
        coordinates = features_idx(h["H"], h["W"], h["K"], np.arange(first, last))
        expected_A = forward(w, coordinates)
        actual_A = np.asarray(abundance[first:last]).T
        max_A = max(max_A, float(abs(expected_A - actual_A).max()))
        if not np.allclose(expected_A, actual_A, rtol=3e-4, atol=1e-4):
            raise AssertionError("Native/Python full-A parity failed")
        hit = (sample_idx >= first) & (sample_idx < last)
        if hit.any():
            local = sample_idx[hit] - first
            expected_X = M @ expected_A[:, local]
            expected_X_raw = M_raw @ expected_A[:, local]
            max_X = max(max_X, float(abs(expected_X - native["sample_X"][:, hit]).max()))
            max_X_raw = max(max_X_raw, float(abs(expected_X_raw - native["sample_X_raw"][:, hit]).max()))
            if not np.allclose(expected_X, native["sample_X"][:, hit], rtol=5e-4, atol=2e-4):
                raise AssertionError("Native/Python projected-X parity failed")
            if not np.allclose(expected_X_raw, native["sample_X_raw"][:, hit], rtol=5e-4, atol=2e-4):
                raise AssertionError("Native/Python raw-X parity failed")
    max_M = float(abs(M - native["M"]).max())
    max_M_raw = float(abs(M_raw - native["M_raw"]).max())
    if not np.allclose(M, native["M"], rtol=3e-4, atol=1e-4) or not np.allclose(M_raw, native["M_raw"], rtol=3e-4, atol=1e-4):
        raise AssertionError("Native/Python endmember parity failed")
    checks = {
        "backend": "MATLAB_single_precision_receiver", "formal_native_verified": True,
        "native_A_sha256": sha(abundance_path), "native_mat_sha256": sha(native_path),
        "native_done_sha256": sha(done_path), "max_full_A_abs": max_A,
        "max_sample_X_abs": max_X, "max_sample_X_raw_abs": max_X_raw,
        "max_M_abs": max_M, "max_M_raw_abs": max_M_raw,
    }
    limits = receiver_protocol
    checks["native_checks_pass"] = bool(
        max_A <= limits["max_full_A_abs"] and max_X <= limits["max_sample_X_abs"] and
        max_X_raw <= limits["max_sample_X_abs"] and max_M <= limits["max_M_abs"] and
        max_M_raw <= limits["max_M_abs"]
    )
    if not checks["native_checks_pass"]:
        raise AssertionError(f"Native parity exceeds frozen tolerances: {checks}")
    return abundance, checks


def reconstruction_metrics(Y, abundance, valid, M_raw, M_projected, H, W, output_dir,
                           chunk_size=32768, peak=1.0):
    N, bands = Y.shape
    sums = {name: {"sse": 0.0, "angle": 0.0, "n": 0} for name in ["raw", "projected"]}
    projection_sse, projection_raw_sse = 0.0, 0.0
    maps = {name: np.lib.format.open_memmap(output_dir / f"{name}_rmse_map.npy", mode="w+",
                                            dtype="float32", shape=(H, W))
            for name in ["raw", "projected", "projection_difference"]}
    for first in range(0, N, chunk_size):
        last = min(N, first + chunk_size)
        local_valid = valid[first:last]
        target = np.asarray(Y[first:last], float)[local_valid]
        A = np.asarray(abundance[first:last], float)[local_valid]
        if not len(target):
            continue
        X_raw = M_raw @ A.T
        X_projected = M_projected @ A.T
        for name, X in [("raw", X_raw), ("projected", X_projected)]:
            difference = (X - target.T).T
            squared = difference * difference
            sums[name]["sse"] += float(squared.sum())
            denominator = np.linalg.norm(X.T, axis=1) * np.linalg.norm(target, axis=1)
            cosine = np.clip(np.sum(X.T * target, axis=1) / (denominator + 1e-30), -1, 1)
            sums[name]["angle"] += float(np.arccos(cosine).sum()) * 180 / np.pi
            sums[name]["n"] += len(target)
            maps[name].ravel()[first:last][local_valid] = np.sqrt(squared.mean(axis=1))
        difference = (X_projected - X_raw).T
        projection_sse += float((difference * difference).sum())
        projection_raw_sse += float(((X_raw.T - target) ** 2).sum())
        maps["projection_difference"].ravel()[first:last][local_valid] = np.sqrt((difference * difference).mean(axis=1))
    for map_array in maps.values():
        map_array.flush()
    n = int(valid.sum())
    if any(value["n"] != n for value in sums.values()):
        raise AssertionError("Not all native valid pixels were evaluated")
    result = {}
    for name, value in sums.items():
        mse = value["sse"] / (n * bands)
        result[f"{name}_rmse"] = math.sqrt(mse)
        result[f"{name}_psnr_db"] = -10 * math.log10(mse / (peak * peak) + 1e-30)
        result[f"{name}_sam_deg"] = value["angle"] / n
    result["projection_only_rmse"] = math.sqrt(projection_sse / (n * bands))
    result["projection_only_relative_raw_reconstruction"] = math.sqrt(projection_sse / (projection_raw_sse + 1e-30))
    result["valid_pixels"] = n
    return result


def reference_metrics(M, abundance, reference_prefix, valid, chunk_size=32768):
    reference_M_path = str(reference_prefix) + "_M.mat"
    reference_A_path = str(reference_prefix) + "_A.f64"
    G = np.asarray(loadmat(reference_M_path, simplify_cells=True)["M"], float)
    if G.shape[0] != M.shape[0] or G.shape[1] != M.shape[1]:
        raise ValueError("RMVSA reference and decoded endmember shapes differ")
    reference_norm = np.linalg.norm(G, axis=0)
    decoded_norm = np.linalg.norm(M, axis=0)
    zero_reference = np.flatnonzero(reference_norm == 0)
    zero_decoded = np.flatnonzero(decoded_norm == 0)
    output = {
        "reference_metrics_defined": not (len(zero_reference) or len(zero_decoded)),
        "zero_reference_columns_1based": (zero_reference + 1).tolist(),
        "zero_decoded_columns_1based": (zero_decoded + 1).tolist(),
        "reference_M_sha256": sha(reference_M_path), "reference_A_sha256": sha(reference_A_path),
        "reference_is_physical_GT": False,
    }
    if not output["reference_metrics_defined"]:
        output.update(reference_sad_mean_deg=None, reference_sad_median_deg=None,
                      reference_simplex_rmse_A=None, matching_permutation=None)
        return output
    cost = np.rad2deg(np.arccos(np.clip(G.T @ M / (reference_norm[:, None] * decoded_norm[None, :]), -1, 1)))
    ii, jj = linear_sum_assignment(cost)
    angles = cost[ii, jj]
    reference_A = np.memmap(reference_A_path, dtype="<f8", mode="r", shape=(len(valid), G.shape[1]))
    squared_error, count = 0.0, 0
    for first in range(0, len(valid), chunk_size):
        last = min(len(valid), first + chunk_size)
        local_valid = valid[first:last]
        decoded = np.asarray(abundance[first:last], float)[local_valid][:, jj]
        reference = np.asarray(reference_A[first:last])[local_valid]
        difference = decoded - reference
        squared_error += float((difference * difference).sum())
        count += int(local_valid.sum())
    output.update(
        reference_sad_mean_deg=float(angles.mean()), reference_sad_median_deg=float(np.median(angles)),
        reference_simplex_rmse_A=float(np.sqrt(squared_error / (count * G.shape[1]))),
        matching_permutation=(jj + 1).tolist(), matched_SAD_degrees=angles.tolist(),
    )
    return output


def match_matrix(matrix, waves, entries, topk, min_coverage, min_common_bands, sad_threshold_deg):
    """Apply the unchanged stage-one match_one implementation column by column."""
    results, diagnostics = [], []
    for index in range(matrix.shape[1]):
        candidates, diag = match_one(matrix[:, index], waves, entries, topk, min_coverage, min_common_bands)
        for item in diag:
            item["endmember"] = index + 1
        diagnostics.extend(diag)
        results.append(candidates)
    return results, diagnostics


def library_products(M_raw, M_projected, wavelengths_path, library_dir, out_dir, protocol):
    settings = protocol["evaluation"]
    entries, file_hashes = load_splib(library_dir)
    if not entries:
        raise RuntimeError("No usable library spectra were loaded")
    waves = np.asarray(np.load(wavelengths_path), float).ravel()
    if len(waves) != M_raw.shape[0]:
        raise ValueError("Wavelength count and endmember bands differ")
    results, top_rows, per_endmember, coverage_rows = {}, [], [], []
    for state, matrix in [("raw", M_raw), ("projected", M_projected)]:
        matched, diagnostics = match_matrix(
            matrix, waves, entries, topk=settings["library_top_k"],
            min_coverage=settings["library_min_coverage"],
            min_common_bands=settings["library_min_common_bands"],
            sad_threshold_deg=settings["library_descriptive_sad_deg"],
        )
        results[state] = matched
        for diagnostic in diagnostics:
            coverage_rows.append({"state": state, **diagnostic})
        for endmember, candidates in enumerate(matched, 1):
            for rank, candidate in enumerate(candidates, 1):
                top_rows.append({
                    "state": state, "endmember": endmember, "rank": rank,
                    "library": candidate["name"], "sad_deg": candidate["sad_deg"],
                    "coverage_ratio": candidate["coverage_ratio"], "n_common_bands": candidate["n_common_bands"],
                    "within_descriptive_threshold": candidate["sad_deg"] <= settings["library_descriptive_sad_deg"],
                })
        for index, candidates in enumerate(matched):
            best = candidates[0] if candidates else None
            second = candidates[1] if len(candidates) > 1 else None
            per_endmember.append({
                "endmember": index + 1,
                f"{state}_best_library": best["name"] if best else None,
                f"{state}_best_sad_deg": best["sad_deg"] if best else None,
                f"{state}_margin_deg": second["sad_deg"] - best["sad_deg"] if best and second else None,
                f"{state}_within15deg": bool(best and best["sad_deg"] <= settings["library_descriptive_sad_deg"]),
            })
    merged = []
    for raw_row, projected_row in zip(per_endmember[:M_raw.shape[1]], per_endmember[M_raw.shape[1]:]):
        merged.append({**raw_row, **{key: value for key, value in projected_row.items() if key != "endmember"}})
    writecsv(out_dir / "library_top5.csv", top_rows)
    writecsv(out_dir / "library_coverage_diagnostics.csv", coverage_rows)
    summary = {}
    for state in ["raw", "projected"]:
        candidates = results[state]
        best_angles = [item[0]["sad_deg"] for item in candidates if item]
        margins = [item[1]["sad_deg"] - item[0]["sad_deg"] for item in candidates if len(item) > 1]
        summary[f"{state}_mean_library_sad_deg"] = float(np.mean(best_angles)) if len(best_angles) == M_raw.shape[1] else None
        summary[f"{state}_within15_count"] = int(sum(item and item[0]["sad_deg"] <= settings["library_descriptive_sad_deg"] for item in candidates))
        summary[f"{state}_margin_lt1deg_count"] = int(sum(value < 1 for value in margins))
        summary[f"{state}_missing_candidate_endmembers_1based"] = [i + 1 for i, item in enumerate(candidates) if not item]
        summary[f"{state}_topk_incomplete_endmembers_1based"] = [i + 1 for i, item in enumerate(candidates) if len(item) < settings["library_top_k"]]
    summary["library_file_sha256"] = file_hashes
    return summary, merged


def evaluate_one(task, arm, protocol, output_root, allow_python_receiver=False):
    round_number = int(protocol["training"]["rounds"])
    model_dir = output_root / "models" / arm["arm_id"] / task["unit"]
    training_record = read(model_dir / f"round{round_number}.json")
    round1_record = read(model_dir / "round1.json")
    round2_record = read(model_dir / "round2.json")
    for record in [round1_record, round2_record, training_record]:
        if sha(record["ifc_path"]) != record["ifc_sha256"]:
            raise RuntimeError(f"Training IFC hash mismatch: {record['ifc_path']}")
    if round2_record.get("previous_stream_sha256") != round1_record["ifc_sha256"]:
        raise RuntimeError("Round 2 does not descend from the recorded round 1 stream")
    ifc_path = Path(training_record["ifc_path"])
    out_dir = output_root / "evaluation" / arm["arm_id"] / task["scene"]
    out_dir.mkdir(parents=True, exist_ok=True)
    w, s, h, M, Z, lastrow, M_raw = receiver_model(ifc_path)
    prefix = output_root / "verified" / arm["arm_id"] / f"{task['unit']}_round{round_number}"
    formal_native_required = protocol["receiver"]["require_matlab_native"] and not allow_python_receiver
    if formal_native_required:
        abundance, native_checks = verify_native(task, w, h, M, M_raw, prefix, protocol["receiver"])
    else:
        abundance_path = Path(str(prefix) + "_A.f32")
        abundance_path.parent.mkdir(parents=True, exist_ok=True)
        abundance, native_checks = make_python_abundance(w, h, abundance_path)
    bands = int(h["L"])
    if bands != int(protocol["evaluation"]["bands"]):
        raise ValueError("IFC band count differs from frozen evaluation protocol")
    input_sha256 = sha(task["input"])
    valid_sha256 = sha(task["valid"])
    for key, actual in [("input_sha256", input_sha256), ("valid_sha256", valid_sha256)]:
        if task.get(key) and task[key] != actual:
            raise RuntimeError(f"Actual {key} differs from the scene-job declaration")
        if training_record.get(key) != actual:
            raise RuntimeError(f"Actual {key} differs from the training record")
    Y = np.memmap(task["input"], dtype="<f4", mode="r", shape=(int(h["H"] * h["W"]), bands))
    valid = np.fromfile(task["valid"], dtype="u1").astype(bool)
    if len(valid) != int(h["H"] * h["W"]):
        raise ValueError("Mask length differs from IFC scene size")
    reconstruction = reconstruction_metrics(Y, abundance, valid, M_raw, M, h["H"], h["W"], out_dir,
                                             protocol["training"]["metric_chunk_size"],
                                             protocol["evaluation"].get("peak_for_psnr", 1.0))
    diagnostics = endmember_diagnostics(M_raw, M, **{
        key: protocol["receiver"][key] for key in ["negative_tolerance", "zero_norm_abs", "near_zero_rms_abs", "near_zero_relative"]
    })
    reference = {"projected": {"reference_metrics_defined": None}, "raw": {"reference_metrics_defined": None}}
    if task.get("reference_prefix"):
        reference = {state: reference_metrics(matrix, abundance, task["reference_prefix"], valid,
                                               protocol["training"]["metric_chunk_size"])
                     for state, matrix in [("raw", M_raw), ("projected", M)]}
    elif protocol["experiment_type"] == "formal_paired_pilot":
        raise FileNotFoundError("Formal scene job lacks reference_prefix")
    wavelengths = task.get("wavelengths") or protocol["assets"].get("wavelengths")
    library_dir = protocol["assets"].get("usgs_library_dir")
    library_summary, library_per_endmember = {}, []
    if wavelengths and library_dir and Path(wavelengths).exists() and Path(library_dir).exists():
        library_summary, library_per_endmember = library_products(M_raw, M, wavelengths, library_dir, out_dir, protocol)
    elif protocol["experiment_type"] == "formal_paired_pilot":
        raise FileNotFoundError("Formal USGS wavelengths/library assets are missing")
    else:
        library_summary = {"library_status": "not_applicable_synthetic_software_demo"}

    rows = []
    for index in range(M.shape[1]):
        raw_column, projected_column = M_raw[:, index], M[:, index]
        negative = np.minimum(raw_column, 0)
        energy = float(np.sum(raw_column * raw_column))
        l1 = float(np.abs(raw_column).sum())
        row = {
            "endmember": index + 1,
            "negative_fraction": float(np.mean(raw_column < -protocol["receiver"]["negative_tolerance"])),
            "negative_L1_fraction": float(np.abs(negative).sum() / l1) if l1 else 0.0,
            "negative_squared_energy_sum": float(np.sum(negative * negative)),
            "raw_squared_energy_sum": energy,
            "negative_squared_energy_fraction": float(np.sum(negative * negative) / energy) if energy else 0.0,
            "projection_relative_change": float(np.linalg.norm(projected_column - raw_column) / (np.linalg.norm(raw_column) + 1e-30)),
            "projected_zero_norm": bool(np.linalg.norm(projected_column) <= protocol["receiver"]["zero_norm_abs"]),
        }
        if library_per_endmember:
            row.update(library_per_endmember[index])
        rows.append(row)
    writecsv(out_dir / "endmember_metrics.csv", rows)

    incomplete_reasons = []
    if protocol["experiment_type"] == "formal_paired_pilot":
        if not native_checks["formal_native_verified"]:
            incomplete_reasons.append("MATLAB native verification absent or failed")
        for state in ["raw", "projected"]:
            if library_summary.get(f"{state}_mean_library_sad_deg") is None:
                incomplete_reasons.append(f"{state} library SAD undefined because candidate coverage is incomplete")
            if library_summary.get(f"{state}_topk_incomplete_endmembers_1based"):
                incomplete_reasons.append(f"{state} Top-k candidate list incomplete")
        if not np.isfinite(diagnostics["negative_squared_energy_fraction"]):
            incomplete_reasons.append("raw negative squared-energy fraction is non-finite")
    complete = not incomplete_reasons
    record = {
        "ok": 1, "complete": complete, "incomplete_reasons": incomplete_reasons,
        "experiment_type": protocol["experiment_type"],
        "protocol_id": protocol["protocol_id"], "protocol_sha256": canonical_hash(protocol),
        "scene": task["scene"], "role": task.get("role"), "arm_id": arm["arm_id"],
        "lambda_nn": float(arm["lambda_nn"]), "round": round_number,
        "ifc_path": str(ifc_path), "ifc_sha256": sha(ifc_path), "ifc_bytes": ifc_path.stat().st_size,
        "source_ifc_sha256": training_record["source_ifc_sha256"],
        "input_sha256": input_sha256, "valid_sha256": valid_sha256,
        "round1_ifc_sha256": round1_record["ifc_sha256"],
        "round1_M_raw_sha256": round1_record["M_raw_sha256"],
        "round1_M_projected_sha256": round1_record["M_projected_sha256"],
        "round2_previous_stream_sha256": round2_record["previous_stream_sha256"],
        "round2_minibatch_seed": round2_record.get("minibatch_seed"),
        "round3_minibatch_seed": training_record.get("minibatch_seed"),
        "minibatch_seed": training_record.get("minibatch_seed"),
        "native_checks": native_checks, "endmember_diagnostics": diagnostics,
        "raw_negative_squared_energy_sum": diagnostics["negative_squared_energy_sum"],
        "raw_squared_energy_sum": diagnostics["raw_squared_energy_sum"],
        "raw_negative_squared_energy_fraction": diagnostics["negative_squared_energy_fraction"],
        "negative_fraction": diagnostics["negative_fraction"], "negative_L1_fraction": diagnostics["negative_L1_fraction"],
        "projection_relative_change": diagnostics["projection_relative_change"],
        **reconstruction, **library_summary,
        "reference_raw": reference["raw"], "reference_projected": reference["projected"],
        "products": {
            "M_raw": file_record(training_record["M_raw_path"]),
            "M_projected": file_record(training_record["M_projected_path"]),
            "endmember_metrics_csv": str(out_dir / "endmember_metrics.csv"),
            "raw_rmse_map": str(out_dir / "raw_rmse_map.npy"),
            "projected_rmse_map": str(out_dir / "projected_rmse_map.npy"),
            "projection_difference_map": str(out_dir / "projection_difference_rmse_map.npy"),
        },
        "physical_ground_truth": False, "created": now(),
    }
    if library_summary.get("library_file_sha256") is not None:
        record["library_top5_csv"] = str(out_dir / "library_top5.csv")
        record["library_coverage_diagnostics_csv"] = str(out_dir / "library_coverage_diagnostics.csv")
    save(out_dir / "scene_metrics.json", record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--jobs", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--scene", action="append")
    parser.add_argument("--allow-python-receiver", action="store_true",
                        help="Software demo only; formal protocol never uses this fallback")
    args = parser.parse_args()
    protocol, jobs = read(args.protocol), normalize_jobs(read(args.jobs))
    selected = set(args.scene or [item["scene"] for item in protocol["scenes"]])
    output_root = args.output_root.resolve()
    if protocol["experiment_type"] == "formal_paired_pilot":
        from run_stage2 import initialize_output
        initialize_output(args.protocol, args.jobs, output_root)
    records = []
    for arm in protocol["arms"]:
        for scene in protocol["scenes"]:
            if scene["scene"] not in selected:
                continue
            job = next(item for item in jobs if item["scene"] == scene["scene"])
            task = {**job, **scene, "unit": job["scene"] + "_A1_full",
                    "source_ifc": job.get("source_ifc")}
            records.append(evaluate_one(task, arm, protocol, output_root, args.allow_python_receiver))
    writecsv(output_root / "evaluation" / "scene_metrics_index.csv", [{
        "scene": record["scene"], "arm_id": record["arm_id"], "lambda_nn": record["lambda_nn"],
        "complete": record["complete"], "psnr_db": record["projected_psnr_db"],
        "sam_deg": record["projected_sam_deg"],
        "raw_negative_squared_energy_fraction": record["raw_negative_squared_energy_fraction"],
        "projected_mean_library_sad_deg": record.get("projected_mean_library_sad_deg"),
        "scene_metrics_json": str(output_root / "evaluation" / record["arm_id"] / record["scene"] / "scene_metrics.json"),
    } for record in records])


if __name__ == "__main__":
    main()
