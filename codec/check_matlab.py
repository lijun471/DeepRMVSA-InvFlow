"""Compare independent Python decoding to the outputs of demo_ifc1.m."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parent / "paired" / "code" / "R3"))
from emit_ifc_receiver import receive


def check(folder):
    saved = loadmat(folder / "decoded.mat")
    x, a, m, _ = receive(folder / "synthetic.ifc")
    for key, actual in (("X", x), ("A", a), ("M", m)):
        reference = saved[key]
        if actual.shape != reference.shape or not np.isfinite(actual).all():
            raise ValueError(f"Invalid decoded matrix {key}")
        err = np.max(np.abs(actual-reference))
        print(f"{key} {actual.shape}   max absolute difference {err:.6g}")
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-5, equal_nan=False)
    print("PASS independent IFC1 decoding")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory written by demo_ifc1")
    check(parser.parse_args().folder)
