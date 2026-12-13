"""Shared, editable style and non-overwriting output helpers.

Adjust colours, fonts and export defaults here to affect every regenerated figure.
No scientific values are stored in this module.
"""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PACKAGE_ROOT / "SourceData"
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "重绘输出_不覆盖签准图件"

# Main tuning entry: colours and typography.
COLORS = {
    "blue": "#2B6F9F", "orange": "#D9822B", "green": "#238B68",
    "red": "#C44747", "purple": "#7654A6", "grey": "#7F8C96",
    "light": "#DCE6EE", "dark": "#19324A", "gold": "#C59A27",
    "navy": "#18324B", "teal": "#3D8178", "ochre": "#B17A43",
    "coral": "#A9645B", "muted": "#6F7A82", "line": "#8B959B",
    "pale": "#F6F8F9", "pale_blue": "#EDF3F6",
    "pale_teal": "#EDF5F2", "pale_ochre": "#F8F2EA",
    "pale_rose": "#F8EFED", "grid": "#E7EBEE",
}
FONT = {
    "family": "DejaVu Sans", "size": 8.5, "axes_label": 9.0,
    "axes_title": 10.0, "tick": 8.0, "legend": 7.5, "panel": 12.0,
}
EXPORT = {"main_dpi": 300.0, "si_dpi": 320.0, "schematic_dpi": 600.0}


def apply_style() -> None:
    """Apply editable global Matplotlib styling."""
    mpl.rcParams.update({
        "font.family": FONT["family"], "font.size": FONT["size"],
        "axes.labelsize": FONT["axes_label"],
        "axes.titlesize": FONT["axes_title"],
        "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
        "legend.fontsize": FONT["legend"], "axes.linewidth": 0.7,
        "lines.linewidth": 1.4, "figure.dpi": 120,
        "savefig.dpi": EXPORT["main_dpi"], "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
    })


def parser(description: str, default_dpi: float | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                   help="Root containing analysis_ledgers, figure_source_data and registered_containers")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT,
                   help="New directory for regenerated PDF/PNG files; existing figures are never overwritten")
    p.add_argument("--dpi", type=float, default=default_dpi or EXPORT["main_dpi"],
                   help="PNG raster resolution; PDF remains vector except embedded image panels")
    return p


def save_figure(fig: mpl.figure.Figure, output_dir: Path, stem: str,
                dpi: float, *, bbox_inches: str | None = "tight",
                pad_inches: float = 0.04) -> tuple[Path, Path]:
    """Write PDF and PNG without overwriting either approved or earlier output files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{stem}.pdf"
    png_path = output_dir / f"{stem}.png"
    existing = [str(p) for p in (pdf_path, png_path) if p.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing output: " + ", ".join(existing)
            + ". Choose a new --output-dir."
        )
    # Render to memory first, then use exclusive file creation. This avoids partial
    # output if rendering fails and also works on filesystems without fileno support.
    pdf_buffer = BytesIO()
    png_buffer = BytesIO()
    fig.savefig(pdf_buffer, format="pdf", bbox_inches=bbox_inches, pad_inches=pad_inches)
    fig.savefig(png_buffer, format="png", bbox_inches=bbox_inches, pad_inches=pad_inches, dpi=dpi)
    plt.close(fig)
    try:
        with pdf_path.open("xb") as f:
            f.write(pdf_buffer.getvalue())
        with png_path.open("xb") as f:
            f.write(png_buffer.getvalue())
    except Exception:
        # Do not leave a half-written new deliverable behind.
        for p in (pdf_path, png_path):
            if p.exists():
                p.unlink()
        raise
    return pdf_path, png_path


def ledger(data_root: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(data_root / "analysis_ledgers" / name)


def source_csv(data_root: Path, name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(data_root / "figure_source_data" / name, **kwargs)


def ci95(values) -> tuple[float, float, float]:
    """Return n, mean and half-width of the two-sided Student-t 95% CI."""
    x = pd.Series(values).dropna().astype(float).to_numpy()
    n = len(x)
    if n == 0:
        raise ValueError("Cannot compute a confidence interval for an empty sample")
    mean = float(np.mean(x))
    half = float(student_t.ppf(0.975, n - 1) * np.std(x, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return n, mean, half


def panel(ax, label: str, title: str | None = None) -> None:
    """Place the panel letter beside the title, above the plotting area."""
    ax.annotate(label, xy=(0, 1), xycoords="axes fraction",
                xytext=(-19, 8), textcoords="offset points",
                fontsize=FONT["panel"], fontweight="bold", ha="left",
                va="baseline", annotation_clip=False)
    if title:
        ax.set_title(title, loc="left", fontweight="bold", pad=8)


def clean(ax, *, grid: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=COLORS["grid"], lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def grid_from_pixels(frame: pd.DataFrame, value: str, valid: np.ndarray | None = None,
                     *, sparse: bool = False) -> np.ndarray:
    """Restore an archived row/col pixel table without synthesising any values.

    sparse=True is for the explicitly stride-sampled SI browser: distinct archived
    coordinates are compressed to a contiguous thumbnail grid, with no interpolation.
    """
    row_values = frame.row.to_numpy(dtype=int)
    col_values = frame.col.to_numpy(dtype=int)
    if sparse:
        row_levels = np.unique(row_values)
        col_levels = np.unique(col_values)
        rows, cols = len(row_levels), len(col_levels)
        row_index = np.searchsorted(row_levels, row_values)
        col_index = np.searchsorted(col_levels, col_values)
    else:
        rows = int(row_values.max()) + 1
        cols = int(col_values.max()) + 1
        if len(frame) != rows * cols:
            raise ValueError(f"Expected a complete row/col grid, got {len(frame)} rows for {rows}x{cols}")
        row_index, col_index = row_values, col_values
    out = np.full((rows, cols), np.nan, dtype=float)
    out[row_index, col_index] = frame[value].to_numpy(dtype=float)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.ndim == 1:
            valid = valid.reshape(rows, cols)
        if valid.shape != out.shape:
            raise ValueError(f"valid mask shape {valid.shape} does not match grid {out.shape}")
        out[~valid] = np.nan
    return out


def stretched_rgb(frame: pd.DataFrame, prefix: str, low, high, *, sparse: bool = False) -> np.ndarray:
    """Restore archived RGB reflectance and apply its documented per-scene display stretch."""
    valid = frame.valid.to_numpy(dtype=bool) if "valid" in frame else np.ones(len(frame), bool)
    channels = [grid_from_pixels(frame, f"{prefix}_{c}", valid, sparse=sparse) for c in ("R", "G", "B")]
    rgb = np.stack(channels, axis=-1)
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    rgb = np.clip((rgb - low) / (high - low), 0, 1)
    rgb[~np.isfinite(rgb)] = 1.0
    return rgb
