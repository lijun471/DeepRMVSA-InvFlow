"""Paired scene-level analysis and preregistered stage-two gates."""
import argparse
import itertools
from pathlib import Path

import numpy as np

from opt_common import canonical_hash, now, read, save, writecsv


def sign_flip_pvalue(values):
    values = np.asarray(values, float)
    if not len(values):
        return None
    observed = abs(float(values.mean()))
    statistics = [abs(float(np.mean(values * np.asarray(signs)))) for signs in itertools.product([-1, 1], repeat=len(values))]
    return float(np.mean(np.asarray(statistics) >= observed - 1e-15))


def effect_summary(values, seed, repetitions=5000):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(values, size=(repetitions, len(values)), replace=True), axis=1)
    return {
        "n": len(values), "mean_delta": float(values.mean()), "median_delta": float(np.median(values)),
        "min_delta": float(values.min()), "max_delta": float(values.max()),
        "median_bootstrap_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "exact_sign_flip_p_two_sided": sign_flip_pvalue(values),
        "improved_count_variant_minus_baseline_negative": int(np.sum(values < 0)),
    }


def holm_adjust(pvalues):
    indexed = sorted((value, index) for index, value in enumerate(pvalues))
    adjusted = [None] * len(pvalues)
    running = 0.0
    for rank, (value, index) in enumerate(indexed):
        running = max(running, min(1.0, (len(pvalues) - rank) * value))
        adjusted[index] = running
    return adjusted


def analyze(protocol, output_root):
    baseline = next(arm for arm in protocol["arms"] if arm["role"] == "legacy baseline")
    variant = next(arm for arm in protocol["arms"] if arm["role"] != "legacy baseline")
    rows, records = [], {}
    engineering_failures = []
    for scene_info in protocol["scenes"]:
        scene = scene_info["scene"]
        pair = {}
        for arm in [baseline, variant]:
            path = output_root / "evaluation" / arm["arm_id"] / scene / "scene_metrics.json"
            if not path.exists():
                engineering_failures.append(f"missing:{arm['arm_id']}:{scene}")
                continue
            pair[arm["arm_id"]] = read(path)
        if len(pair) != 2:
            continue
        b, v = pair[baseline["arm_id"]], pair[variant["arm_id"]]
        records[scene] = pair
        paired_fields = [
            "source_ifc_sha256", "input_sha256", "valid_sha256",
            "round1_ifc_sha256", "round1_M_raw_sha256", "round1_M_projected_sha256",
            "round2_previous_stream_sha256", "round2_minibatch_seed", "round3_minibatch_seed",
        ]
        for key in paired_fields:
            if b.get(key) != v.get(key):
                engineering_failures.append(f"pair_mismatch:{scene}:{key}")
        for arm_id, record in pair.items():
            if record.get("round2_previous_stream_sha256") != record.get("round1_ifc_sha256"):
                engineering_failures.append(f"round1_round2_lineage_mismatch:{scene}:{arm_id}")
            if not record.get("complete"):
                engineering_failures.append(f"incomplete:{scene}:{arm_id}")
            if record["endmember_diagnostics"]["projected_negative_below_tolerance"] != 0:
                engineering_failures.append(f"negative_projected:{scene}:{arm_id}")
            for key in ["raw_negative_squared_energy_fraction", "raw_psnr_db", "projected_psnr_db", "raw_sam_deg", "projected_sam_deg"]:
                if record.get(key) is None or not np.isfinite(record[key]):
                    engineering_failures.append(f"nonfinite:{scene}:{arm_id}:{key}")
            if protocol["experiment_type"] == "formal_paired_pilot" and (record.get("projected_mean_library_sad_deg") is None or not np.isfinite(record["projected_mean_library_sad_deg"])):
                engineering_failures.append(f"undefined_co_primary_library_sad:{scene}:{arm_id}")
        bzero = set(b["endmember_diagnostics"]["zero_endmembers_1based"] + b["endmember_diagnostics"]["near_zero_endmembers_1based"])
        vzero = set(v["endmember_diagnostics"]["zero_endmembers_1based"] + v["endmember_diagnostics"]["near_zero_endmembers_1based"])
        row = {
            "scene": scene, "role": scene_info["role"],
            "baseline_arm": baseline["arm_id"], "variant_arm": variant["arm_id"],
            "baseline_lambda_nn": baseline["lambda_nn"], "variant_lambda_nn": variant["lambda_nn"],
            "delta_raw_negative_squared_energy_sum": v["raw_negative_squared_energy_sum"] - b["raw_negative_squared_energy_sum"],
            "delta_raw_negative_squared_energy_fraction": v["raw_negative_squared_energy_fraction"] - b["raw_negative_squared_energy_fraction"],
            "relative_reduction_raw_negative_squared_energy": ((b["raw_negative_squared_energy_fraction"] - v["raw_negative_squared_energy_fraction"]) /
                                                                (abs(b["raw_negative_squared_energy_fraction"]) + 1e-30)),
            "delta_negative_fraction": v["negative_fraction"] - b["negative_fraction"],
            "delta_projection_relative_change": v["projection_relative_change"] - b["projection_relative_change"],
            "delta_projection_only_rmse": v["projection_only_rmse"] - b["projection_only_rmse"],
            "delta_projected_mean_library_sad_deg": (v.get("projected_mean_library_sad_deg") - b.get("projected_mean_library_sad_deg"))
                                                     if v.get("projected_mean_library_sad_deg") is not None and b.get("projected_mean_library_sad_deg") is not None else None,
            "delta_raw_psnr_db": v["raw_psnr_db"] - b["raw_psnr_db"],
            "delta_projected_psnr_db": v["projected_psnr_db"] - b["projected_psnr_db"],
            "delta_raw_sam_deg": v["raw_sam_deg"] - b["raw_sam_deg"],
            "delta_projected_sam_deg": v["projected_sam_deg"] - b["projected_sam_deg"],
            "delta_ifc_bytes": v["ifc_bytes"] - b["ifc_bytes"],
            "relative_ifc_byte_change": (v["ifc_bytes"] - b["ifc_bytes"]) / b["ifc_bytes"],
            "new_zero_or_near_zero_endmembers": len(vzero - bzero),
            "baseline_projected_mean_library_sad_deg": b.get("projected_mean_library_sad_deg"),
            "variant_projected_mean_library_sad_deg": v.get("projected_mean_library_sad_deg"),
            "baseline_projected_psnr_db": b["projected_psnr_db"], "variant_projected_psnr_db": v["projected_psnr_db"],
            "baseline_raw_negative_squared_energy_fraction": b["raw_negative_squared_energy_fraction"],
            "variant_raw_negative_squared_energy_fraction": v["raw_negative_squared_energy_fraction"],
        }
        for state in ["raw", "projected"]:
            bref, vref = b[f"reference_{state}"], v[f"reference_{state}"]
            row[f"delta_{state}_reference_sad_deg"] = (vref.get("reference_sad_mean_deg") - bref.get("reference_sad_mean_deg")) if vref.get("reference_sad_mean_deg") is not None and bref.get("reference_sad_mean_deg") is not None else None
            row[f"delta_{state}_reference_simplex_rmse_A"] = (vref.get("reference_simplex_rmse_A") - bref.get("reference_simplex_rmse_A")) if vref.get("reference_simplex_rmse_A") is not None and bref.get("reference_simplex_rmse_A") is not None else None
        rows.append(row)
    analysis_dir = output_root / "paired_analysis"
    writecsv(analysis_dir / "paired_scene_deltas.csv", rows)

    analysis_rows = [row for row in rows if row["role"] == "high_projection_change"]
    control_rows = [row for row in rows if row["role"] == "no_negative_control"]
    effects = {}
    endpoint_columns = {
        "raw_negative_squared_energy_fraction": "delta_raw_negative_squared_energy_fraction",
        "projected_mean_library_sad_deg": "delta_projected_mean_library_sad_deg",
    }
    for endpoint, column in endpoint_columns.items():
        values = [row[column] for row in analysis_rows if row[column] is not None]
        effects[endpoint] = effect_summary(values, protocol["evaluation"]["bootstrap_seed"], protocol["evaluation"]["bootstrap_repetitions"]) if values else None
    for endpoint, column in {"projected_psnr_db": "delta_projected_psnr_db", "projected_sam_deg": "delta_projected_sam_deg"}.items():
        values = [row[column] for row in rows]
        effects[endpoint] = effect_summary(values, protocol["evaluation"]["bootstrap_seed"], protocol["evaluation"]["bootstrap_repetitions"]) if values else None
    available_p = [effects[key]["exact_sign_flip_p_two_sided"] for key in endpoint_columns if effects.get(key)]
    adjusted = holm_adjust(available_p)
    for (key, _), value in zip(((key, value) for key, value in effects.items() if key in endpoint_columns and value), adjusted):
        effects[key]["Holm_p_two_co_primary"] = value

    expected_runs = protocol["acceptance"]["engineering"]["expected_completed_runs"] if protocol["experiment_type"] == "formal_paired_pilot" else len(rows) * 2
    observed_runs = sum(record["complete"] for pair in records.values() for record in pair.values())
    engineering = {
        "expected_runs": expected_runs, "observed_complete_runs": observed_runs,
        "failures": engineering_failures,
        "pass": not engineering_failures and len(rows) == len(protocol["scenes"]) and observed_runs == expected_runs,
    }
    scientific = {"assessed": protocol["experiment_type"] == "formal_paired_pilot" and engineering["pass"]}
    if scientific["assessed"]:
        gates = protocol["acceptance"]
        energy_reductions = [row["relative_reduction_raw_negative_squared_energy"] for row in analysis_rows]
        energy_improved = [row["delta_raw_negative_squared_energy_fraction"] < 0 for row in analysis_rows]
        sad_deltas = [row["delta_projected_mean_library_sad_deg"] for row in analysis_rows]
        psnr_deltas = [row["delta_projected_psnr_db"] for row in rows]
        sam_deltas = [row["delta_projected_sam_deg"] for row in rows]
        control = control_rows[0]
        control_baseline = records[control["scene"]][baseline["arm_id"]]
        checks = {
            "mechanism_scene_count": sum(energy_improved) >= gates["mechanism_support"]["minimum_scenes_with_reduced_raw_negative_squared_energy"],
            "mechanism_median_relative_reduction": float(np.median(energy_reductions)) >= gates["mechanism_support"]["minimum_median_relative_reduction"],
            "library_scene_count": sum(value < 0 for value in sad_deltas) >= gates["library_support"]["minimum_scenes_with_improved_projected_mean_library_sad"],
            "library_median_reduction": float(np.median(sad_deltas)) <= -gates["library_support"]["minimum_median_sad_reduction_deg"],
            "median_psnr_guardrail": float(np.median(psnr_deltas)) >= gates["reconstruction_guardrails"]["minimum_median_psnr_delta_db"],
            "single_scene_psnr_guardrail": min(psnr_deltas) >= -gates["reconstruction_guardrails"]["maximum_allowed_single_scene_psnr_drop_db"],
            "median_sam_guardrail": float(np.median(sam_deltas)) <= gates["reconstruction_guardrails"]["maximum_median_sam_increase_deg"],
            "zero_endmember_guardrail": sum(row["new_zero_or_near_zero_endmembers"] for row in rows) <= gates["reconstruction_guardrails"]["maximum_new_zero_or_near_zero_endmembers"],
            "no_negative_control_baseline_confirmed": (control_baseline["negative_fraction"] <= gates["no_negative_control"]["baseline_max_negative_fraction"] and
                                                          control_baseline["raw_negative_squared_energy_fraction"] <= gates["no_negative_control"]["baseline_max_negative_squared_energy_fraction"]),
            "no_negative_control_psnr": control["delta_projected_psnr_db"] >= -gates["no_negative_control"]["maximum_psnr_drop_db"],
            "no_negative_control_library": control["delta_projected_mean_library_sad_deg"] <= gates["no_negative_control"]["maximum_projected_mean_library_sad_increase_deg"],
        }
        scientific.update({"checks": checks, "pass": all(checks.values()),
                           "recommendation": "expand_preregistered_confirmation" if all(checks.values()) else "do_not_expand__inspect_null_or_negative_result"})
    report = {
        "protocol_id": protocol["protocol_id"], "protocol_sha256": canonical_hash(protocol),
        "created": now(), "delta_convention": "variant minus baseline; negative SAD/SAM/negative-energy deltas are improvements, positive PSNR delta is improvement",
        "engineering": engineering, "effects_high_projection_change_scenes": effects,
        "scientific_gate": scientific, "paired_scene_csv": str(analysis_dir / "paired_scene_deltas.csv"),
        "interpretation_guardrail": "USGS matching is descriptive, RMVSA is not physical ground truth, and this pilot cannot establish universal superiority.",
    }
    save(analysis_dir / "paired_analysis.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    protocol = read(args.protocol)
    output_root = args.output_root.resolve()
    if protocol["experiment_type"] == "formal_paired_pilot":
        from run_stage2 import code_manifest
        from opt_common import sha
        if sha(args.protocol) != sha(output_root / "protocol" / "stage2_protocol.json"):
            raise RuntimeError("Analysis protocol differs from the training snapshot")
        manifest = read(output_root / "run_manifest.json")
        if manifest["code_sha256"] != code_manifest():
            raise RuntimeError("Analysis code differs from the training manifest; use a reviewed new run")
    report = analyze(protocol, output_root)
    print({"engineering_pass": report["engineering"]["pass"], "scientific_gate": report["scientific_gate"]})


if __name__ == "__main__":
    main()
