"""FigS1_synthetic_scale from archived seed-0 abundance pixels at 256^2 and 1000^2."""
import numpy as np
import matplotlib.pyplot as plt
from figure_style import apply_style, parser, save_figure, source_csv, grid_from_pixels, panel

ABUNDANCE_CMAP="viridis"
ERROR_CMAP="inferno"
ERROR_VMAX=0.25


def build_figure(data_root):
    apply_style()
    info=source_csv(data_root,"SI1_尺寸与误差指标.csv").set_index("size")
    frames={h:source_csv(data_root,f"SI1_SD42_{h}_丰度像元.csv") for h in (256,1000)}
    fig,axes=plt.subplots(2,3,figsize=(7.0,5.65),facecolor="white")
    abundance_artist=error_artist=None
    for row,h in enumerate((256,1000)):
        d=frames[h]; m=info.loc[h]
        arrays=[grid_from_pixels(d,c) for c in ("ground_truth_abundance","decoded_abundance","absolute_error")]
        for col,(a,title) in enumerate(zip(arrays,["Ground-truth abundance","Decoded abundance","Absolute abundance error"])):
            ax=axes[row,col]
            if col<2:
                im=ax.imshow(a,cmap=ABUNDANCE_CMAP,vmin=0,vmax=1,interpolation="nearest"); abundance_artist=im
            else:
                im=ax.imshow(a,cmap=ERROR_CMAP,vmin=0,vmax=ERROR_VMAX,interpolation="nearest"); error_artist=im
            ax.set_xticks([]); ax.set_yticks([])
            if row==0: ax.set_title(title,fontsize=9,fontweight="bold",pad=8)
            if col==0:
                ax.set_ylabel(f"{h} × {h}, seed 0\nGT ch. {int(m.GT_channel)} → decoded ch. {int(m.decoded_channel)}",fontsize=8)
                panel(ax, "ab"[row])
            if col==2:
                sat=100*np.mean(a>=ERROR_VMAX)
                suffix=f"\n{sat:.4f}% ≥ {ERROR_VMAX}" if sat>0 else ""
                ax.text(0,-0.035,f"shown-ch. RMSE {m.shown_channel_RMSE:.4f}\nall-ch. scene RMSE {m.scene_GT_abundance_RMSE:.5f}{suffix}",
                        transform=ax.transAxes,fontsize=6.7,va="top")
    fig.subplots_adjust(left=0.16,right=0.98,top=0.92,bottom=0.22,hspace=0.32,wspace=0.04)
    cax1=fig.add_axes([0.16,0.085,0.39,0.025]); cb1=fig.colorbar(abundance_artist,cax=cax1,orientation="horizontal"); cb1.set_label("Abundance fraction",fontsize=8)
    cax2=fig.add_axes([0.61,0.085,0.37,0.025]); cb2=fig.colorbar(error_artist,cax=cax2,orientation="horizontal"); cb2.set_label(f"Absolute error (≥ {ERROR_VMAX} saturated)",fontsize=8)
    return fig


def main():
    args=parser("Regenerate FigS1_synthetic_scale",144).parse_args()
    paths=save_figure(build_figure(args.data_root),args.output_dir,"FigS1_synthetic_scale",args.dpi)
    print("Wrote:",*paths,sep="\n")

if __name__=="__main__": main()
