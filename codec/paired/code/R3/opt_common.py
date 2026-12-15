"""Shared IFC1 helpers for the stage-two nonnegative paired variant.

Derived from the user's SD37_EMIT/R3/opt_common.py.  The inverse transform,
quantization and spectral_export equations are unchanged.  New helpers expose
M_raw explicitly and make experiment roots configurable.
"""
from pathlib import Path
import os

for _k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ.setdefault(_k, "4")

import csv
import datetime
import hashlib
import json
import struct
import time
import zlib

import numpy as np
import psutil

from emit_ifc_receiver import unpack, forward

S = Path(__file__).resolve().parents[1]
B = S.parent
R = Path(os.environ.get("DEEPRMVSA_R3_ROOT", "outputs/paired"))
AUD = S / "audit"
NET = ["W1", "b1", "W2", "b2", "W3", "b3", "Wg1", "bg1", "Wg2", "bg2", "c_par"]
QNET = ["L_par", "R_par", "r_log"]


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def save_npy(path, array):
    """Atomic .npy output; never writes through a partially visible file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, np.asarray(array), allow_pickle=False)
    os.replace(tmp, path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def canonical_hash(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha_bytes(payload.encode("utf-8"))


def file_record(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": sha(path), "bytes": path.stat().st_size}


def ident(pid):
    process = psutil.Process(pid)
    return {"pid": pid, "created": process.create_time(), "cmdline": process.cmdline()}


def log(*values):
    print(now(), *values, flush=True)


def writecsv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty CSV")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def features_idx(H, W, K, idx):
    idx = np.asarray(idx)
    x = -1 + 2 * (idx % W) / max(1, W - 1)
    y = -1 + 2 * (idx // W) / max(1, H - 1)
    freq = np.pi * 2.0 ** np.arange(K)
    return np.vstack([x, y, np.sin(freq[:, None] * x), np.cos(freq[:, None] * x),
                      np.sin(freq[:, None] * y), np.cos(freq[:, None] * y)])


def model_with_raw(path):
    """Decode both physical raw and projected endmembers from an IFC1 stream.

    Q = L Q0 R is exactly the legacy equation.  The last inverse row remains
    reserved for export; M_raw is recovered in the physical (band) domain.
    """
    w, s, h = unpack(path)
    w = {key: value.astype(float) for key, value in w.items()}
    s = {key: value.astype(float) for key, value in s.items()}
    p = int(h["p"])
    Q = ((np.eye(p) + np.tril(w["L_par"], -1)) @ s["Q0"] @
         (np.diag(np.exp(w["r_log"].reshape(-1))) + np.triu(w["R_par"], 1)))
    inverse = np.linalg.inv(Q)
    Z = s["sD"] * np.sqrt(p) * inverse[:-1]
    linear = s["Up"] @ Z + s["my"]
    M = np.maximum(linear, 0)
    if not np.isfinite(M).all() or not np.isfinite(linear).all():
        raise FloatingPointError("Non-finite decoded endmember")
    n_end = M.shape[1]
    if w["W3"].shape[0] != n_end:
        raise ValueError(f"Abundance dimension {w['W3'].shape[0]} != M columns {n_end}; "
                         "do not confuse IFC p with endmember count")
    return w, s, h, M, Z, inverse[-1:], linear


def model(path):
    """Legacy-compatible six-value interface."""
    return model_with_raw(path)[:6]


def pack(w, s, h, path):
    hd = dict(magic="IFC1", version=1, qbits=8, L=h["L"], H=h["H"], W=h["W"],
              p=h["p"], hidden=h["hidden"], K=h["K"], compression="zlib",
              side=[], tensors=[])
    buffers = []
    for item in h["side"]:
        name = item["name"]
        shape = item["shape"]
        value = np.asarray(s[name], dtype="<f4").reshape(shape)
        hd["side"].append(dict(name=name, shape=shape))
        buffers.append(value.tobytes(order="C"))
    original = {tensor["name"]: tensor["shape"] for tensor in h["tensors"]}
    for name in NET + QNET:
        shape = original[name]
        value = np.asarray(w[name], float).reshape(shape or ())
        lo, hi = float(value.min()), float(value.max())
        quantized = (np.zeros(value.shape, dtype="u1") if hi - lo < 1e-12 else
                     np.clip(np.floor((value - lo) / (hi - lo) * 255 + 0.5), 0, 255).astype("u1"))
        raw = quantized.tobytes(order="C")
        buffers.append(raw)
        hd["tensors"].append(dict(name=name, shape=shape, vmin=lo, vmax=hi, nbytes=len(raw)))
    header = json.dumps(hd, separators=(",", ":")).encode("utf-8")
    data = b"IFC1" + struct.pack("<I", len(header)) + header + zlib.compress(b"".join(buffers), 9)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    _, sr, _ = unpack(path)
    for name in s:
        assert np.array_equal(sr[name].ravel(), np.asarray(s[name], np.float32).ravel())
    return data


def spectral_export(w, s, h, Z, lastrow, path):
    p = int(h["p"])
    inverse = np.vstack([np.asarray(Z, float) / (np.sqrt(p) * s["sD"]), lastrow])
    condition = float(np.linalg.cond(inverse))
    assert np.isfinite(condition) and condition < 1e10, condition
    w = {key: np.array(value, copy=True) for key, value in w.items()}
    s = {key: np.array(value, copy=True) for key, value in s.items()}
    w["L_par"] = np.zeros((p, p))
    w["R_par"] = np.zeros((p, p))
    w["r_log"] = np.zeros((p, 1))
    s["Q0"] = np.linalg.inv(inverse)
    pack(w, s, h, path)
    return condition


def units(job, family):
    if family != "R3_global":
        raise ValueError("Stage two intentionally supports R3_global only")
    source_root = Path(os.environ.get("DEEPRMVSA_SOURCE_IFC_ROOT", "inputs/models"))
    source = job.get("source_ifc", source_root / f"{job['scene']}_A1_full_q8.ifc")
    return [dict(scene=job["scene"], family=family, unit=job["scene"] + "_A1_full",
                 r0=0, c0=0, H=job["H"], W=job["W"], p=job["p"], hidden=32,
                 input=job["input"], valid=job["valid"], valid_pixels=job["valid_pixels"],
                 source_ifc=str(source))]


def frozen_guard():
    """Optional legacy source guard; stage-two records its own manifest."""
    for relative, expected in read(AUD / "source_sha256.json").items():
        assert sha(S / relative) == expected, relative
