"""Independent IFC1 receiver; legacy receive() output is unchanged."""
from pathlib import Path
import json
import struct
import zlib

import numpy as np


def features(h=128, w=128, k=6, layout="ifc"):
    x, y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    order = "C" if layout == "ifc" else "F"
    x, y = x.ravel(order=order), y.ravel(order=order)
    freq = np.pi * 2.0 ** np.arange(k)
    ff = lambda t: [np.sin(freq[:, None] * t), np.cos(freq[:, None] * t)]
    return np.vstack([x, y] + ff(x) + ff(y)) if layout == "ifc" else np.vstack([x] + ff(x) + [y] + ff(y))


def unpack(bs):
    if isinstance(bs, (str, Path)):
        bs = Path(bs).read_bytes()
    assert bs[:4] == b"IFC1"
    n = struct.unpack("<I", bs[4:8])[0]
    hd = json.loads(bs[8:8 + n])
    raw = zlib.decompress(bs[8 + n:]) if hd["compression"] == "zlib" else bs[8 + n:]
    offset = 0
    side, weights = {}, {}
    for item in hd["side"]:
        count = int(np.prod(item["shape"]))
        value = np.frombuffer(raw, dtype="<f4", count=count, offset=offset).copy()
        offset += 4 * count
        side[item["name"]] = value.reshape(item["shape"]) if len(item["shape"]) != 1 else value[:, None]
    for tensor in hd["tensors"]:
        count = int(np.prod(tensor["shape"])) if tensor["shape"] else 1
        buf = raw[offset:offset + tensor["nbytes"]]
        offset += tensor["nbytes"]
        quantized = np.frombuffer(buf, dtype="<u2" if hd["qbits"] == 16 else "u1")
        if hd["qbits"] == 4:
            quantized = np.column_stack([quantized >> 4, quantized & 15]).ravel()[:count]
        value = (tensor["vmin"] + quantized.astype(np.float64) / (2 ** hd["qbits"] - 1) *
                 (tensor["vmax"] - tensor["vmin"])).astype(np.float32)
        shape = tensor["shape"]
        weights[tensor["name"]] = value.reshape(shape) if len(shape) > 1 else value.reshape(-1, 1)
    assert offset == len(raw)
    return weights, side, hd


def forward(w, co):
    h1 = np.tanh(w["W1"] @ co + w["b1"])
    h2 = np.tanh(w["W2"] @ h1 + w["b2"])
    z = w["W3"] @ h2 + w["b3"]
    expz = np.exp(z - z.max(0, keepdims=True))
    abundance = expz / expz.sum(0, keepdims=True)
    gate = 1 / (1 + np.exp(-(w["Wg2"] @ np.tanh(w["Wg1"] @ co + w["bg1"]) + w["bg2"])))
    return abundance + w["c_par"] * gate * abundance * abundance


def receive_with_raw(path):
    """Return projected and raw receiver products from the transmitted stream."""
    w, s, h = unpack(path)
    w = {key: value.astype(np.float64) for key, value in w.items()}
    s = {key: value.astype(np.float64) for key, value in s.items()}
    p = int(h["p"])
    Q = ((np.eye(p) + np.tril(w["L_par"], -1)) @ s["Q0"] @
         (np.diag(np.exp(w["r_log"][:, 0])) + np.triu(w["R_par"], 1)))
    inverse = np.linalg.inv(Q)
    M_raw = s["Up"] @ (s["sD"] * (np.sqrt(p) * inverse[:p - 1])) + s["my"]
    M = np.maximum(M_raw, 0)
    A = forward(w, features(h["H"], h["W"], h["K"]))
    X = M @ A
    X_raw = M_raw @ A
    assert np.isfinite(X).all() and np.isfinite(A).all() and np.isfinite(M).all() and np.isfinite(M_raw).all()
    if w["W3"].shape[0] != M.shape[1]:
        raise ValueError("Abundance and endmember dimensions differ")
    return X, A, M, h, M_raw, X_raw


def receive(path):
    return receive_with_raw(path)[:4]
