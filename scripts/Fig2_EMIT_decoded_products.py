"""Fig2_EMIT_decoded_products from archived per-pixel EMIT products.

Required large files are the original registered ZIP containers. The script does not
infer spatial fields from summary metrics. Edit SCENES, ROI, colour maps and layout below.
"""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patches
from figure_style import (apply_style, parser, save_figure, source_csv,
                          grid_from_pixels, stretched_rgb, COLORS, EXPORT, FONT)

SCENES = [
    {"id": "EMIT-07", "rank": "ascending-PSNR rank 10/20", "class": "lower median",
     "zip": "Fig2_EMIT-07_全景像元.zip", "csv": "Fig2_EMIT-07_全景像元.csv"},
    {"id": "EMIT-05", "rank": "ascending-PSNR rank 5/20", "class": "lower quartile",
     "zip": "Fig2_EMIT-05_全景像元.zip", "csv": "Fig2_EMIT-05_全景像元.csv"},
]
ABUNDANCE_CHANNELS = ["abundance_ch12", "abundance_ch11", "abundance_ch2"]
RGB_CMAP = None
RMSE_CMAP = "magma"
RMSE_VMAX = 0.10
ABUNDANCE_CMAP = "viridis"
ABUNDANCE_VMAX = 1.0


def read_product(data_root: Path, spec: dict) -> pd.DataFrame:
    path = data_root / "registered_containers" / spec["zip"]
    with ZipFile(path) as z:
        with z.open(spec["csv"]) as f:
            return pd.read_csv(f)


def build_figure(data_root: Path):
    apply_style()
    meta = source_csv(data_root, "Fig2_场景与显示参数.csv").set_index("scene_id")
    spectra = source_csv(data_root, "Fig2c_EMIT07_端元光谱.csv")
    matching = source_csv(data_root, "Fig2c_EMIT07_SAD与端元匹配.csv")
    products = {s["id"]: read_product(data_root, s) for s in SCENES}

    fig = plt.figure(figsize=(7.25, 9.35), facecolor="white")
    gs = fig.add_gridspec(4, 3, height_ratios=[1.00, 1.00, 1.14, 0.83],
                          hspace=0.59, wspace=0.13, left=0.115, right=0.91,
                          top=0.965, bottom=0.065)

    def panel_letter(row, letter):
        fig.text(0.018, gs[row, 0].get_position(fig).y1, letter,
                 fontsize=FONT["panel"], fontweight="bold", va="top")

    def show_rgb(ax, rgb):
        ax.imshow(rgb, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_linewidth(0.45)

    # a,b: archived full-swath input, reconstruction and 244-band RMSE.
    for (row, letter), spec in zip(((0, "a"), (1, "b")), SCENES):
        scene = spec["id"]
        d = products[scene]
        m = meta.loc[scene]
        low = np.fromstring(m.stretch_min_RGB, sep=";")
        high = np.fromstring(m.stretch_max_RGB, sep=";")
        valid = d.valid.to_numpy(dtype=bool)
        rgb_in = stretched_rgb(d, "Input", low, high)
        rgb_out = stretched_rgb(d, "Decoded", low, high)
        rmse = grid_from_pixels(d, "RMSE_244bands", valid)
        axes = [fig.add_subplot(gs[row, j]) for j in range(3)]
        show_rgb(axes[0], rgb_in); show_rgb(axes[1], rgb_out)
        im = axes[2].imshow(rmse, cmap=RMSE_CMAP, vmin=0, vmax=RMSE_VMAX,
                            interpolation="nearest")
        axes[2].set_xticks([]); axes[2].set_yticks([])
        for ax, title in zip(axes, ["Input reflectance", "R3 reconstruction",
                                    "Pixel spectral RMSE (244 bands)"]):
            ax.set_title(title, fontsize=7.5, pad=5)
        axes[0].set_ylabel(
            f"{scene} | {spec['class']}\n{spec['rank']}\n"
            f"{m.PSNR_dB:.2f} dB · SAM {m.SAM_deg:.2f}°",
            fontsize=7.2)
        panel_letter(row, letter)
        if row == 0:
            bounds = axes[2].get_position()
            cax = fig.add_axes([0.925, bounds.y0, 0.014, bounds.height])
            cb = fig.colorbar(im, cax=cax); cb.set_label("Spectral RMSE", fontsize=7.5)
            cb.ax.tick_params(labelsize=7)

    # c: common 256 × 256-pixel ROI, with a full-swath locator for each channel.
    scene = "EMIT-07"; d = products[scene]; m = meta.loc[scene]
    valid_grid = grid_from_pixels(d, "valid").astype(bool)
    r0, r1 = int(m.zoom_row0), int(m.zoom_row1_exclusive)
    c0, c1 = int(m.zoom_col0), int(m.zoom_col1_exclusive)
    abundance_images = []
    for j, channel in enumerate(ABUNDANCE_CHANNELS):
        ax = fig.add_subplot(gs[2, j])
        full = grid_from_pixels(d, channel, valid_grid)
        roi = full[r0:r1, c0:c1]
        im = ax.imshow(roi, cmap=ABUNDANCE_CMAP, vmin=0, vmax=ABUNDANCE_VMAX,
                       interpolation="nearest")
        abundance_images.append(im)
        ax.set_xticks([]); ax.set_yticks([])
        mean_value = np.nanmean(full)
        channel_number = channel.replace("abundance_ch", "")
        ax.set_title(f"Channel {channel_number} · mean {mean_value:.3f}\nROI {r1-r0}×{c1-c0}",
                     fontsize=7.5, pad=5)
        inset = ax.inset_axes([0.67, 0.035, 0.30, 0.30])
        inset.imshow(full, cmap=ABUNDANCE_CMAP, vmin=0, vmax=ABUNDANCE_VMAX,
                     interpolation="nearest")
        inset.add_patch(patches.Rectangle((c0 - 0.5, r0 - 0.5), c1-c0, r1-r0,
                                          fill=False, ec="white", lw=0.8))
        inset.set_xticks([]); inset.set_yticks([])
        for spine in inset.spines.values(): spine.set_edgecolor("white"); spine.set_linewidth(0.4)
        if j == 0:
            ax.set_ylabel("EMIT-07 | decoded abundances\n(three channels · common ROI)", fontsize=7.2)
            panel_letter(2, "c")
    bounds = ax.get_position()
    cax = fig.add_axes([0.925, bounds.y0, 0.014, bounds.height])
    cb = fig.colorbar(abundance_images[0], cax=cax); cb.set_label("Decoded abundance", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)

    # d: the three displayed one-to-one decoded/RMVSA pairs on original signed scales.
    shown = matching[matching.shown.astype(bool)].copy()
    # Approved display order: decoded channels 12, 11, 2.
    order = [12, 11, 2]
    shown["_order"] = shown.decoded_channel.map({v:i for i,v in enumerate(order)})
    shown = shown.sort_values("_order")
    for j, pair in enumerate(shown.itertuples()):
        ax = fig.add_subplot(gs[3, j])
        z = spectra[(spectra.decoded_channel == pair.decoded_channel) &
                    (spectra.rmvsa_reference_channel == pair.rmvsa_reference_channel)]
        wavelength = z.wavelength_nm.to_numpy()/1000.0
        ax.plot(wavelength, z.decoded_reflectance, color=COLORS["teal"], lw=0.9,
                label="Decoded R3")
        ax.plot(wavelength, z.rmvsa_reference_reflectance, color=COLORS["ochre"],
                lw=0.9, ls=(0, (3, 1.5)), label="Same-data RMVSA")
        ax.axhline(0, color="#A7ADB2", lw=0.5)
        ax.set_xlabel("Wavelength (µm)", fontsize=7.2)
        ax.set_title(f"Decoded ch. {pair.decoded_channel} / RMVSA ch. {pair.rmvsa_reference_channel}\n"
                     + r"SAD$^{\mathrm{or}}$ = " + f"{pair.SAD_deg_reported:.1f}°",
                     fontsize=7.5, pad=5)
        ax.tick_params(labelsize=7)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        if j == 0:
            ax.set_ylabel("Reflectance", fontsize=7.2)
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, frameon=False, fontsize=7, ncol=2,
                       loc="upper center", bbox_to_anchor=(0.51, 0.018))
            panel_letter(3, "d")
    return fig


def main():
    args = parser("Regenerate Fig2_EMIT_decoded_products", EXPORT["schematic_dpi"]).parse_args()
    paths = save_figure(build_figure(args.data_root), args.output_dir,
                        "Fig2_EMIT_decoded_products", args.dpi)
    print("Wrote:", *paths, sep="\n")


if __name__ == "__main__":
    main()
