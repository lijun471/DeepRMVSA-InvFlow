"""FigS3_reference_diagnostics from the reference-diagnostic subset ledger."""
import numpy as np
import matplotlib.pyplot as plt
from figure_style import apply_style, parser, save_figure, ledger, panel, clean, COLORS


def build_figure(data_root):
    apply_style(); C=COLORS
    d=ledger(data_root,"SD9_hyspecnet_reference_bounds.csv")
    native=d[d.method=="original_IFC1"].sort_values("qbits",ascending=False).copy()
    ref=d[d.method=="raw_RMVSA"].iloc[0]
    fig,axs=plt.subplots(1,2,figsize=(9.3,3.25),facecolor="white",gridspec_kw={"width_ratios":[1.25,1]})
    ax=axs[0]; panel(ax,"a","Stable observed-reference agreement across precisions")
    labels=[f"q{int(q)}" for q in native.qbits]+["RMVSA\nreference"]
    values=native.independent_reference_sad_deg_tile_macro_mean.tolist()+[0.0]
    bars=ax.bar(np.arange(4),values,color=[C["blue"]]*3+[C["grey"]],width=0.62)
    ax.set_xticks(np.arange(4),labels); ax.set_ylabel(r"Tile-macro mean SAD$^{\mathrm{or}}$ (degrees)")
    ax.set_ylim(0,46); clean(ax)
    for b,v in zip(bars,values): ax.text(b.get_x()+b.get_width()/2,v+0.8,f"{v:.2f}°",ha="center",fontsize=8,fontweight="bold" if v else "normal")
    ax=axs[1]; panel(ax,"b","Constraint-aware interpretation of the reference")
    bound=ref.nonnegative_endmember_SAD_lower_bound_mean_deg_tile_macro_mean
    ax.bar([0],[bound],color=C["orange"],width=0.52)
    ax.set_xticks([0],["Non-negative estimate\nversus signed RMVSA"]); ax.set_ylabel("Unavoidable SAD lower bound (°)"); ax.set_ylim(0,26)
    ax.text(0,bound+0.8,f"{bound:.2f}°",ha="center",fontweight="bold"); clean(ax)
    fig.text(0.68,0.045,f"Reference negative-entry fraction: {ref.negative_endmember_fraction_tile_macro_mean:.3f}; {int(ref.total_rows)} patches from {int(ref.tiles)} tiles",ha="center",fontsize=8)
    fig.subplots_adjust(left=0.075,right=0.98,top=0.82,bottom=0.25,wspace=0.38)
    return fig


def main():
    args=parser("Regenerate FigS3_reference_diagnostics",320).parse_args()
    paths=save_figure(build_figure(args.data_root),args.output_dir,"FigS3_reference_diagnostics",args.dpi)
    print("Wrote:",*paths,sep="\n")

if __name__=="__main__": main()
