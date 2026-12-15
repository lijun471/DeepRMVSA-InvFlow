"""Check the archived residual codec with generated 128 x 128 x 202 data."""
from pathlib import Path
import sys
import argparse
import numpy as np
from IFR2_codec import encode, decode
from ifc_receiver import receive

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paired" / "code" / "R3"))
from opt_common import pack


def check(folder):
    rng = np.random.default_rng(107)
    p, size, hidden, k, bands = 5, 128, 8, 2, 202
    width = 2 + 4 * k
    side = dict(my=np.full((bands, 1), 0.4), sD=np.full((p - 1, 1), 0.5),
                Q0=np.eye(p), Up=np.linalg.qr(rng.normal(size=(bands, p-1)))[0])
    shapes = dict(W1=(hidden, width), b1=(hidden, 1), W2=(hidden, hidden),
                  b2=(hidden, 1), W3=(p, hidden), b3=(p, 1), Wg1=(hidden, width),
                  bg1=(hidden, 1), Wg2=(p, hidden), bg2=(p, 1))
    weights = {name: 0.2*rng.normal(size=shape) for name, shape in shapes.items()}
    weights.update(c_par=np.array(0.05), L_par=np.zeros((p,p)), R_par=np.zeros((p,p)),
                   r_log=np.zeros((p,1)))
    def describe(items):
        return [dict(name=name, shape=list(value.shape)) for name, value in items.items()]
    header = dict(H=size, W=size, L=bands, p=p, hidden=hidden, K=k,
                  side=describe(side), tensors=describe(weights))
    base_file = folder / 'synthetic.ifc'
    residual_file = folder / 'synthetic.ifr'
    pack(weights, side, header, base_file)
    base = receive(base_file.read_bytes())[0]
    y = np.clip(base.T.reshape(size,size,bands) + 0.02*rng.standard_normal((size,size,bands)),0,1)
    info, reference = encode(y, base, base_file.read_bytes(), residual_file)
    restored = decode(residual_file)
    np.testing.assert_allclose(restored, reference, atol=1e-10, rtol=1e-10)
    assert restored.shape == (bands, size*size) and residual_file.stat().st_size == info['actual_bytes']
    print("PASS IFR2 synthetic round trip, maximum absolute difference", np.max(np.abs(restored-reference)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs_residual"))
    folder = parser.parse_args().output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    check(folder)
