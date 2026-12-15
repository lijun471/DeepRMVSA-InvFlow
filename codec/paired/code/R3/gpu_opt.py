"""Stage-two R3 trainer with an explicit nonnegative soft-penalty factor.

Only the rounds-2/3 loss coefficient is experimental.  IFC1, Q=L Q0 R,
quantized STE tensors, FISTA projection, optimization seeds and export remain
those of the legacy R3 implementation.
"""
import argparse
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from opt_common import (R, canonical_hash, features_idx, forward, ident, log, model_with_raw,
                        now, read, save, save_npy, sha, spectral_export, units)


def nonnegative_penalty(linear):
    """The original penalty: mean(min(M_raw, 0)^2), not an extra constraint on Z."""
    return linear.clamp_max(0).square().mean()


def training_objective(mse, linear, lambda_nn, reconstruction_scale=1000.0):
    penalty = nonnegative_penalty(linear)
    return reconstruction_scale * (mse + float(lambda_nn) * penalty), penalty


def net(w, coordinates):
    abundance = torch.softmax(
        w["W3"] @ torch.tanh(w["W2"] @ torch.tanh(w["W1"] @ coordinates + w["b1"]) + w["b2"]) + w["b3"],
        dim=0,
    )
    gate = torch.sigmoid(w["Wg2"] @ torch.tanh(w["Wg1"] @ coordinates + w["bg1"]) + w["bg2"])
    return abundance + w["c_par"] * gate * abundance * abundance


def qste(value):
    lo, hi = value.detach().min(), value.detach().max()
    span = hi - lo
    if float(span) < 1e-12:
        return value
    quantized = lo + torch.floor((value - lo) / span * 255 + 0.5).clamp(0, 255) * span / 255
    return value + (quantized - value).detach()


def metrics(w, M, Y, coordinates, valid, chunk_size=32768):
    squared_error, angle_sum, count = 0.0, 0.0, 0
    bands = int(M.shape[0])
    with torch.no_grad():
        for first in range(0, len(valid), chunk_size):
            indices = valid[first:first + chunk_size]
            abundance = net(w, coordinates[:, indices])
            reconstructed = (M @ abundance).T
            target = Y[indices]
            difference = (reconstructed - target).double()
            squared_error += float((difference * difference).sum())
            denominator = reconstructed.norm(dim=1) * target.norm(dim=1)
            cosine = ((reconstructed * target).sum(1).double() / denominator.double().clamp_min(1e-30)).clamp(-1, 1)
            angle_sum += float(torch.acos(cosine).sum()) * 180 / np.pi
            count += len(indices)
    assert count == len(valid)
    mse = squared_error / (count * bands)
    return {"sse": squared_error, "rmse": math.sqrt(mse),
            "psnr_db": -10 * math.log10(mse + 1e-30), "sam_deg": angle_sum / count}


def endmember_diagnostics(M_raw, M_projected, negative_tolerance=1e-9,
                          zero_norm_abs=1e-12, near_zero_rms_abs=1e-6,
                          near_zero_relative=1e-6):
    raw = np.asarray(M_raw, float)
    projected = np.asarray(M_projected, float)
    negative = np.minimum(raw, 0)
    denominator = float(np.sum(raw * raw))
    absolute_denominator = float(np.abs(raw).sum())
    rms = np.sqrt(np.mean(projected * projected, axis=0))
    norms = np.linalg.norm(projected, axis=0)
    zero = norms <= zero_norm_abs
    near_zero = (rms <= near_zero_rms_abs) | (rms <= near_zero_relative * max(float(rms.max()), 1e-30))
    return {
        "raw_min": float(raw.min()),
        "negative_fraction": float(np.mean(raw < -negative_tolerance)),
        "negative_L1_fraction": float(np.abs(negative).sum() / absolute_denominator) if absolute_denominator else 0.0,
        "negative_squared_energy_sum": float(np.sum(negative * negative)),
        "raw_squared_energy_sum": denominator,
        "negative_squared_energy_fraction": float(np.sum(negative * negative) / denominator) if denominator else 0.0,
        "projection_relative_change": float(np.linalg.norm(projected - raw) / (np.linalg.norm(raw) + 1e-30)),
        "zero_endmembers_1based": (np.flatnonzero(zero) + 1).tolist(),
        "near_zero_endmembers_1based": (np.flatnonzero(near_zero) + 1).tolist(),
        "projected_negative_below_tolerance": int(np.sum(projected < -negative_tolerance)),
    }


def export_round_products(destination, round_number, M_raw, M_projected, receiver_protocol):
    product_dir = destination / "products"
    save_npy(product_dir / f"round{round_number}_M_raw.npy", M_raw)
    save_npy(product_dir / f"round{round_number}_M_projected.npy", M_projected)
    return {
        "M_raw_path": str(product_dir / f"round{round_number}_M_raw.npy"),
        "M_raw_sha256": sha(product_dir / f"round{round_number}_M_raw.npy"),
        "M_projected_path": str(product_dir / f"round{round_number}_M_projected.npy"),
        "M_projected_sha256": sha(product_dir / f"round{round_number}_M_projected.npy"),
        "endmember_diagnostics": endmember_diagnostics(
            M_raw, M_projected,
            negative_tolerance=receiver_protocol["negative_tolerance"],
            zero_norm_abs=receiver_protocol["zero_norm_abs"],
            near_zero_rms_abs=receiver_protocol["near_zero_rms_abs"],
            near_zero_relative=receiver_protocol["near_zero_relative"],
        ),
    }


def _guard_run_directory(destination, identity):
    identity_path = destination / "run_identity.json"
    if identity_path.exists():
        previous = read(identity_path)
        previous_fixed = {key: value for key, value in previous.items() if key != "created"}
        identity_fixed = {key: value for key, value in identity.items() if key != "created"}
        if canonical_hash(previous_fixed) != canonical_hash(identity_fixed):
            raise RuntimeError(f"Existing run identity differs; refusing to overwrite {destination}")
    elif destination.exists() and any(destination.iterdir()):
        raise RuntimeError(f"Nonempty directory has no matching run identity: {destination}")
    else:
        save(identity_path, identity)


def run_unit(task, arm, protocol, output_root, device=None):
    training = protocol["training"]
    receiver_protocol = protocol["receiver"]
    output_root = output_root.resolve()
    destination = output_root / "models" / arm["arm_id"] / task["unit"]
    destination.mkdir(parents=True, exist_ok=True)
    maxround = int(training["rounds"])
    done = destination / f"round{maxround}.json"
    protocol_hash = canonical_hash(protocol)
    identity = {
        "protocol_id": protocol["protocol_id"], "protocol_sha256": protocol_hash,
        "arm_id": arm["arm_id"], "lambda_nn": float(arm["lambda_nn"]),
        "unit": task["unit"], "task_sha256": canonical_hash(task),
        "created": now(),
    }
    _guard_run_directory(destination, identity)
    if done.exists():
        previous = read(done)
        if previous.get("protocol_sha256") != protocol_hash or previous.get("arm_id") != arm["arm_id"]:
            raise RuntimeError(f"Completed run belongs to another configuration: {done}")
        if sha(previous["ifc_path"]) != previous["ifc_sha256"]:
            raise RuntimeError(f"Completed IFC hash mismatch: {previous['ifc_path']}")
        return previous

    device = device or training["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Formal protocol requires CUDA; use the separate synthetic demo for CPU software checks")
    torch.set_num_threads(int(training["torch_threads"]))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(int(training["base_seed"]))
    np.random.seed(int(training["base_seed"]))

    source = Path(task["source_ifc"])
    w, s, h, M, Z, lastrow, linear = model_with_raw(source)
    if (h["H"], h["W"], h["p"]) != (task["H"], task["W"], task["p"]):
        raise ValueError("Source IFC and scene-job dimensions differ")
    source_sha256 = sha(source)
    if task.get("source_ifc_sha256") and source_sha256 != task["source_ifc_sha256"]:
        raise RuntimeError("Source IFC SHA-256 differs from the frozen job")
    input_sha256 = sha(task["input"])
    valid_sha256 = sha(task["valid"])
    if task.get("input_sha256") and input_sha256 != task["input_sha256"]:
        raise RuntimeError("Input SHA-256 differs from the frozen job")
    if task.get("valid_sha256") and valid_sha256 != task["valid_sha256"]:
        raise RuntimeError("Valid-mask SHA-256 differs from the frozen job")
    start = time.time()
    H, W, bands = int(h["H"]), int(h["W"]), int(h["L"])
    expected_bands = int(protocol["evaluation"]["bands"])
    if bands != expected_bands:
        raise ValueError(f"IFC band count {bands} != frozen protocol band count {expected_bands}")
    N = H * W
    mask = np.fromfile(task["valid"], dtype="u1").astype(bool)
    if len(mask) != N:
        raise ValueError("Valid-mask length differs from H*W")
    valid_np = np.flatnonzero(mask)
    if len(valid_np) != int(task["valid_pixels"]):
        raise ValueError("Valid-pixel count differs from scene job")
    mmap = np.memmap(task["input"], dtype="<f4", mode="r", shape=(N, bands))
    Y = torch.as_tensor(np.array(mmap), device=device)
    coordinates = torch.as_tensor(features_idx(H, W, h["K"], np.arange(N)).astype("f4"), device=device)
    valid = torch.as_tensor(valid_np, device=device)
    w0 = {key: torch.tensor(value.astype("f4"), device=device) for key, value in w.items()}
    Up = torch.tensor(s["Up"].astype("f4"), device=device)
    my = torch.tensor(s["my"].astype("f4"), device=device)

    sample = np.unique(np.linspace(0, N - 1, min(2048, N)).astype(int))
    numpy_abundance = forward(w, features_idx(H, W, h["K"], sample))
    torch_abundance = net(w0, coordinates[:, sample]).detach().cpu().numpy()
    parity = float(abs(numpy_abundance - torch_abundance).max())
    if not np.allclose(numpy_abundance, torch_abundance, rtol=3e-4, atol=1e-4):
        raise AssertionError(f"Initial MLP parity failed: {parity}")

    common = {
        **task, "arm_id": arm["arm_id"], "lambda_nn": float(arm["lambda_nn"]),
        "protocol_id": protocol["protocol_id"], "protocol_sha256": protocol_hash,
        "source_ifc_sha256": source_sha256, "input_sha256": input_sha256,
        "valid_sha256": valid_sha256, "initial_mlp_parity_abs": parity,
        "device": device, "reconstruction_scale": float(training["reconstruction_scale"]),
    }
    chunk_size = int(training["metric_chunk_size"])

    def finish_round(round_number, path, condition, extra, previous_path=None):
        wr, sr, hr, mr, zr, lr, raw = model_with_raw(path)
        wg = {key: torch.tensor(value.astype("f4"), device=device) for key, value in wr.items()}
        projected_metrics = metrics(wg, torch.tensor(mr.astype("f4"), device=device), Y, coordinates, valid, chunk_size)
        raw_metrics = metrics(wg, torch.tensor(raw.astype("f4"), device=device), Y, coordinates, valid, chunk_size)
        products = export_round_products(destination, round_number, raw, mr, receiver_protocol)
        record = dict(
            ok=1, **common, round=round_number, ifc_path=str(path), ifc_sha256=sha(path),
            ifc_bytes=path.stat().st_size, **projected_metrics,
            raw_sse=raw_metrics["sse"], raw_rmse=raw_metrics["rmse"],
            raw_psnr_db=raw_metrics["psnr_db"], raw_sam_deg=raw_metrics["sam_deg"],
            simplex_condition=condition, zero_endmembers=np.flatnonzero(np.linalg.norm(mr, axis=0) == 0).tolist(),
            **products, **extra,
        )
        if previous_path is not None:
            record["previous_stream_sha256"] = sha(previous_path)
        save(destination / f"round{round_number}.json", record)
        return record

    if not (destination / "round1.json").exists():
        n_end = M.shape[1]
        G = np.zeros((n_end, n_end))
        C = np.zeros((bands, n_end))
        target_ss = 0.0
        with torch.no_grad():
            for first in range(0, len(valid_np), chunk_size):
                indices = valid[first:first + chunk_size]
                abundance = net(w0, coordinates[:, indices])
                target = Y[indices].T
                G += (abundance @ abundance.T).cpu().numpy().astype(float)
                C += (target @ abundance.T).cpu().numpy().astype(float)
                target_ss += float((target.double() ** 2).sum())
        U, mean = s["Up"], s["my"]
        largest_eigenvalue = float(np.linalg.eigvalsh(G).max())
        if not np.isfinite(largest_eigenvalue) or largest_eigenvalue <= 0:
            raise FloatingPointError("FISTA Gram matrix has no positive finite largest eigenvalue")
        step = 0.99 / largest_eigenvalue
        z, momentum_z, moment, restarts = Z.copy(), Z.copy(), 1.0, 0

        def objective(value):
            raw_value = U @ value + mean
            projected = np.maximum(raw_value, 0)
            value_objective = float(np.sum((projected @ G) * projected) - 2 * np.sum(projected * C) + target_ss)
            return value_objective, projected, raw_value > 0

        objective_value, projected, positive = objective(z)
        initial_objective = objective_value
        iterations = int(training["fista_max_iterations"])
        for iteration in range(iterations):
            momentum_value, momentum_m, momentum_positive = objective(momentum_z)
            gradient = U.T @ ((momentum_m @ G - C) * momentum_positive)
            candidate = momentum_z - step * gradient
            candidate_value, candidate_m, candidate_positive = objective(candidate)
            if candidate_value > objective_value + 1e-10 * max(1, abs(objective_value)):
                restarts += 1
                moment, momentum_z = 1, z
                gradient = U.T @ ((projected @ G - C) * positive)
                candidate = z - step * gradient
                candidate_value, candidate_m, candidate_positive = objective(candidate)
            if candidate_value > objective_value + 1e-9 * max(1, abs(objective_value)):
                break
            old = z
            change = objective_value - candidate_value
            z, objective_value, projected, positive = candidate, candidate_value, candidate_m, candidate_positive
            next_moment = (1 + np.sqrt(1 + 4 * moment * moment)) / 2
            momentum_z = z + (moment - 1) / next_moment * (z - old)
            moment = next_moment
            if 0 <= change < 1e-12 * max(1, abs(objective_value)):
                break
        path = destination / "round1.ifc"
        condition = spectral_export(w, s, h, z, lastrow, path)
        finish_round(1, path, condition, {
            "FISTA_iterations": iteration + 1, "FISTA_initial_objective": initial_objective,
            "FISTA_final_objective": objective_value, "FISTA_restarts": restarts,
            "train_elapsed_s": time.time() - start,
        })

    for round_number in range(2, maxround + 1):
        if (destination / f"round{round_number}.json").exists():
            continue
        previous = destination / f"round{round_number - 1}.ifc"
        w, s, h, M, Z, lastrow, linear = model_with_raw(previous)
        wparam = {key: torch.nn.Parameter(torch.tensor(w[key].astype("f4"), device=device), requires_grad=key != "c_par")
                  for key in w if key in ["W1", "b1", "W2", "b2", "W3", "b3", "Wg1", "bg1", "Wg2", "bg2", "c_par"]}
        zp = torch.nn.Parameter(torch.tensor(Z.astype("f4"), device=device))
        learning_rate = float(training["learning_rates"][str(round_number)])
        parameters = [value for value in wparam.values() if value.requires_grad] + [zp]
        optimizer = torch.optim.Adam(parameters, lr=learning_rate)
        losses = []
        seed = int(training["base_seed"]) + round_number
        torch.manual_seed(seed)
        round_start = time.time()
        updates = int(training["updates_rounds_2_3"])
        for iteration in range(updates):
            indices = valid[torch.randint(len(valid), (int(training["batch_size"]),), device=device)]
            target = Y[indices].T
            coordinate_batch = coordinates[:, indices]
            quantized_weights = {key: qste(value) for key, value in wparam.items()}
            abundance = net(quantized_weights, coordinate_batch)
            raw = Up @ zp + my
            projected = raw.clamp_min(0)
            prediction = projected @ abundance
            mse = ((prediction - target) ** 2).mean()
            loss, penalty = training_objective(mse, raw, arm["lambda_nn"], training["reconstruction_scale"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, training["gradient_clip_norm"])
            optimizer.step()
            if iteration % 250 == 0 or iteration == updates - 1:
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Non-finite training loss")
                losses.append({
                    "step": iteration, "mse": float(mse.detach()), "nonnegative_penalty": float(penalty.detach()),
                    "weighted_nonnegative_penalty": float(arm["lambda_nn"] * penalty.detach()),
                    "loss": float(loss.detach()), "gradient_norm_before_clip": float(gradient_norm.detach()),
                })
        final_weights = {**w, **{key: value.detach().cpu().numpy() for key, value in wparam.items()}}
        path = destination / f"round{round_number}.ifc"
        condition = spectral_export(final_weights, s, h, zp.detach().cpu().numpy(), lastrow, path)
        checkpoint_tmp = destination / f"round{round_number}_checkpoint.pt.tmp"
        torch.save({
            "weights": {key: value.detach().cpu() for key, value in wparam.items()},
            "Z": zp.detach().cpu(), "optimizer": optimizer.state_dict(), "updates": updates,
            "arm_id": arm["arm_id"], "lambda_nn": float(arm["lambda_nn"]), "protocol_sha256": protocol_hash,
        }, checkpoint_tmp)
        os.replace(checkpoint_tmp, destination / f"round{round_number}_checkpoint.pt")
        finish_round(round_number, path, condition, {
            "updates": updates, "lr": learning_rate, "minibatch_seed": seed,
            "loss_history": losses, "train_elapsed_s": time.time() - round_start,
        }, previous)
        log("UNIT", arm["arm_id"], task["unit"], "round", round_number, "seconds", time.time() - round_start)

    del Y, coordinates, valid
    if device == "cuda":
        torch.cuda.empty_cache()
    return read(done)


def normalize_jobs(value):
    return value["jobs"] if isinstance(value, dict) and "jobs" in value else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--scene", action="append")
    parser.add_argument("--device")
    args = parser.parse_args()
    protocol, jobs = read(args.protocol), normalize_jobs(read(args.jobs))
    arms = {arm["arm_id"]: arm for arm in protocol["arms"]}
    if args.arm not in arms:
        parser.error(f"Unknown arm {args.arm}")
    selected = set(args.scene or [item["scene"] for item in protocol["scenes"]])
    output_root = type(R)(args.output_root)
    for job in jobs:
        if job["scene"] not in selected:
            continue
        task = units(job, "R3_global")[0]
        for key in ["role", "source_ifc_sha256", "input_sha256", "valid_sha256", "reference_prefix", "wavelengths", "metadata"]:
            if key in job:
                task[key] = job[key]
        run_unit(task, arms[args.arm], protocol, output_root, args.device)
    save(output_root / "audit" / f"gpu_{args.arm}_done.json",
         {"ok": 1, "date": now(), "arm": args.arm, "scenes": sorted(selected), "worker": ident(os.getpid())})


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
