import numpy as np
from scipy.signal import fftconvolve
def metrics(x, y):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    ps = 10 * np.log10(1 / max(np.mean((x - y) ** 2), 1e-30))
    dot = np.sum(x * y, axis=2)
    cos = dot / (np.sqrt(np.sum(x * x, axis=2) * np.sum(y * y, axis=2)) + 1e-30)
    sam = float(np.mean(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
    axis = np.arange(-5, 6, dtype=np.float64)
    g = np.exp(-axis ** 2 / (2 * 1.5 ** 2))
    g /= g.sum()
    kernel = np.outer(g, g)[:, :, None]
    conv = lambda a: fftconvolve(a, kernel, mode='valid', axes=(0, 1))
    mx, my = (conv(x), conv(y))
    vx, vy = (conv(x * x) - mx * mx, conv(y * y) - my * my)
    cov = conv(x * y) - mx * my
    ssim = (2 * mx * my + 0.01 ** 2) * (2 * cov + 0.03 ** 2) / ((mx * mx + my * my + 0.01 ** 2) * (vx + vy + 0.03 ** 2))
    return (float(ps), sam, float(np.mean(ssim)))
