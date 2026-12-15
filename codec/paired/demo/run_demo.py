"""Synthetic software-only demo of the actual stage-two R3 code path.

No result produced here is a formal EMIT experiment or a paper result.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code" / "R3"
sys.path.insert(0, str(CODE))

from opt_common import pack, read, save, sha  # noqa: E402
from gpu_opt import run_unit, nonnegative_penalty  # noqa: E402
from evaluate_stage2 import evaluate_one  # noqa: E402
from paired_analysis import analyze  # noqa: E402


def synthetic_protocol(base):
    protocol = copy.deepcopy(base)
    protocol.update(
        protocol_id="SYNTHETIC-SOFTWARE-ONLY-nonnegative-demo-v1",
        experiment_type="synthetic_software_only",
        scientific_status="software verification only; forbidden as formal experimental evidence",
        scenes=[{"scene": "SYNTHETIC-01", "role": "high_projection_change"}],
    )
    protocol["training"].update(
        updates_rounds_2_3=24, batch_size=64, metric_chunk_size=128,
        fista_max_iterations=100, device="cpu", torch_threads=2,
    )
    protocol["receiver"]["require_matlab_native"] = False
    protocol["evaluation"].update(bands=24, bootstrap_repetitions=200)
    protocol["assets"] = {"wavelengths": None, "usgs_library_dir": None}
    protocol["acceptance"]["engineering"]["expected_completed_runs"] = 2
    return protocol


def make_source_and_job(work):
    rng = np.random.default_rng(20261120)
    H = W = 8
    L, p_ifc, p_end, hidden, K = 24, 5, 5, 8, 2
    N = H * W
    inputs = work / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    side = {
        "Q0": np.diag(np.linspace(1.0, 1.5, p_ifc)).astype(float),
        "Up": np.linalg.qr(rng.normal(size=(L, p_ifc - 1)))[0],
        "sD": np.linspace(0.7, 1.1, p_ifc - 1)[:, None],
        "my": (-0.08 + 0.02 * rng.normal(size=(L, 1))),
    }
    features_dim = 2 + 4 * K
    weights = {
        "W1": 0.2 * rng.normal(size=(hidden, features_dim)), "b1": 0.05 * rng.normal(size=(hidden, 1)),
        "W2": 0.2 * rng.normal(size=(hidden, hidden)), "b2": 0.05 * rng.normal(size=(hidden, 1)),
        "W3": 0.2 * rng.normal(size=(p_end, hidden)), "b3": 0.05 * rng.normal(size=(p_end, 1)),
        "Wg1": 0.2 * rng.normal(size=(hidden, features_dim)), "bg1": 0.05 * rng.normal(size=(hidden, 1)),
        "Wg2": 0.2 * rng.normal(size=(p_end, hidden)), "bg2": 0.05 * rng.normal(size=(p_end, 1)),
        "c_par": np.asarray(0.05), "L_par": np.zeros((p_ifc, p_ifc)),
        "R_par": np.zeros((p_ifc, p_ifc)), "r_log": np.zeros((p_ifc, 1)),
    }
    header = {
        "L": L, "H": H, "W": W, "p": p_ifc, "hidden": hidden, "K": K,
        "side": [{"name": key, "shape": list(value.shape)} for key, value in side.items()],
        "tensors": [{"name": key, "shape": list(value.shape)} for key, value in weights.items()],
    }
    source = inputs / "SYNTHETIC-01_A1_full_q8.ifc"
    pack(weights, side, header, source)

    from emit_ifc_receiver import forward, features
    abundance = forward(weights, features(H, W, K))
    wavelengths = np.linspace(400, 2500, L)
    true_endmembers = np.stack([
        0.4 + 0.3 * np.exp(-((wavelengths - center) / width) ** 2)
        for center, width in [(700, 180), (1200, 220), (1600, 210), (1900, 250), (2250, 160)]
    ], axis=1)
    Y = (true_endmembers @ abundance).T + rng.normal(0, 0.003, size=(N, L))
    input_path = inputs / "SYNTHETIC-01_input.f32"
    valid_path = inputs / "SYNTHETIC-01_valid.u1"
    np.asarray(Y, dtype="<f4").tofile(input_path)
    np.ones(N, dtype="u1").tofile(valid_path)
    job = {
        "scene": "SYNTHETIC-01", "role": "high_projection_change", "H": H, "W": W,
        "p": p_ifc, "hidden": hidden, "input": str(input_path), "valid": str(valid_path),
        "valid_pixels": N, "source_ifc": str(source), "source_ifc_sha256": sha(source),
        "input_sha256": sha(input_path), "valid_sha256": sha(valid_path),
        "data_status": "SYNTHETIC_SOFTWARE_ONLY_NOT_PHYSICAL_GT",
    }
    return job


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "demo" / "output_software_only")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose an empty or new output directory.")
    output.mkdir(parents=True, exist_ok=True)
    base = read(ROOT / "config" / "stage2_protocol.json")
    protocol = synthetic_protocol(base)
    job = make_source_and_job(output)
    protocol_path, jobs_path = output / "demo_protocol.json", output / "demo_jobs.json"
    save(protocol_path, protocol)
    save(jobs_path, [job])
    task = {
        **job, "family": "R3_global", "unit": job["scene"] + "_A1_full", "r0": 0, "c0": 0,
    }
    for arm in protocol["arms"]:
        run_unit(task, arm, protocol, output, "cpu")
        evaluate_one(task, arm, protocol, output, allow_python_receiver=True)
    report = analyze(protocol, output)
    summary = {
        "status": "PASS" if report["engineering"]["pass"] else "FAIL",
        "scope": "synthetic software-only; not a formal experiment and not paper evidence",
        "completed_runs": report["engineering"]["observed_complete_runs"],
        "engineering_pass": report["engineering"]["pass"],
        "paired_analysis": str(output / "paired_analysis" / "paired_analysis.json"),
    }
    save(output / "DEMO_RESULT.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
