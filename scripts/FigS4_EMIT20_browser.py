"""FigS4_EMIT20_browser from the 20 archived native point-sampled RGB arrays."""
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from figure_style import apply_style, parser, save_figure, source_csv, stretched_rgb

MAIN_FIGURE_LINKS = {"EMIT-07": "Fig. 2a, 2c, 2d", "EMIT-05": "Fig. 2b"}


def build_figure(data_root):
    apply_style()
    meta=source_csv(data_root,"SI2_20景指标与显示参数.csv")
    archive=data_root/"registered_containers"/"SI2_20景缩略图.zip"
    fig,axes=plt.subplots(4,5,figsize=(7.1,8.8),facecolor="white")
    with ZipFile(archive) as z:
        for ax,m in zip(axes.ravel(),meta.itertuples()):
            member=f"SI2_20景缩略图/{m.scene}.csv"
            with z.open(member) as f: d=pd.read_csv(f)
            low=np.fromstring(m.stretch_min_RGB,sep=";"); high=np.fromstring(m.stretch_max_RGB,sep=";")
            rgb=stretched_rgb(d,"Input",low,high,sparse=True)
            ax.imshow(rgb,interpolation="nearest",aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            link=f" · {MAIN_FIGURE_LINKS[m.scene]}" if m.scene in MAIN_FIGURE_LINKS else ""
            ax.set_title(f"{m.scene}{link}\n{m.PSNR_dB:.2f} dB · {m.SAM_deg:.2f}°",fontsize=6.4,pad=3)
            for spine in ax.spines.values(): spine.set_linewidth(0.35)
    fig.subplots_adjust(left=0.025,right=0.985,top=0.975,bottom=0.025,hspace=0.38,wspace=0.10)
    return fig


def main():
    args=parser("Regenerate FigS4_EMIT20_browser",144).parse_args()
    paths=save_figure(build_figure(args.data_root),args.output_dir,"FigS4_EMIT20_browser",args.dpi,bbox_inches=None,pad_inches=0)
    print("Wrote:",*paths,sep="\n")

if __name__=="__main__": main()
