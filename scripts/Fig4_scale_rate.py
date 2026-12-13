"""Fig4_scale_rate: native byte accounting, amortization, scaling and R3/R5 operating points."""
import numpy as np
import matplotlib.pyplot as plt
from figure_style import apply_style, parser, save_figure, ledger, panel, clean, COLORS


def build_figure(data_root):
    apply_style(); C=COLORS
    emit=ledger(data_root,"SD1_emit_native_scene_metrics.csv")
    native=emit[(emit.scale=="full")&(emit.qbits==8)].copy()
    scale=ledger(data_root,"SD39_synthetic_scale_metrics.csv")
    frozen=ledger(data_root,"SD37_emit_20_scene_development_metrics.csv")
    fig,axs=plt.subplots(2,2,figsize=(9.9,7.15),facecolor="white")

    ax=axs[0,0]; panel(ax,"a","Native EMIT: near-fixed model bytes")
    ax.scatter(native.valid_pixels,native.bare_ifc_bytes,s=32,color=C["blue"],label="Bare IFC stream")
    ax.scatter(native.valid_pixels,native.complete_bytes,s=32,color=C["orange"],label="Complete container")
    ax.set_xlabel("Valid pixels $N$"); ax.set_ylabel("Bytes"); ax.ticklabel_format(axis="x",style="sci",scilimits=(6,6))
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(0.60,0.67)); clean(ax)

    ax=axs[0,1]; panel(ax,"b",r"Near-fixed bytes yield rate $\propto 1/N$")
    ax.scatter(native.valid_pixels,native.bare_bpppb,s=32,color=C["blue"])
    xx=np.linspace(native.valid_pixels.min(),native.valid_pixels.max(),300)
    median_bytes=np.median(native.bare_ifc_bytes)
    ax.plot(xx,8*median_bytes/(xx*244),color=C["grey"],ls="--",lw=1,label="Median-byte $1/N$ scaling")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Valid pixels $N$"); ax.set_ylabel("Bare-stream bpppb")
    ax.legend(frameon=False,loc="upper right")
    ax.text(0.04,0.12,f"8-bit, 244 bands; 20 native scenes\nBare rate: {native.bare_bpppb.min():.2e}–{native.bare_bpppb.max():.2e} bpppb\nNear-fixed bytes ⇒ bpppb ∝ $1/N$",
            transform=ax.transAxes,fontsize=7.6,va="bottom"); clean(ax)

    ax=axs[1,0]; panel(ax,"c","Near-fixed model bytes over a 1,000× pixel range")
    g=scale.groupby("N").nbytes.agg(["median","min","max"]).reset_index(); ns=g.N.to_numpy(); med=g["median"].to_numpy()
    ax.plot(ns,med,"o-",color=C["blue"]); ax.fill_between(ns,g["min"],g["max"],color=C["blue"],alpha=0.16)
    ax.set_xscale("log"); ax.set_xlabel("Pixels $N$"); ax.set_ylabel("Stored model stream (bytes; expanded scale)"); ax.set_ylim(8300,8580)
    ax.text(0.04,0.90,f"{scale.nbytes.min():,}–{scale.nbytes.max():,} bytes\n{scale.nbytes.max()-scale.nbytes.min()}-byte full range (approximately {(scale.nbytes.max()-scale.nbytes.min())/scale.nbytes.mean()*100:.2f}%)",
            transform=ax.transAxes,fontsize=7.6,va="top")
    ax.text(0.04,0.10,"$10^5$–$10^7$: five runs per size\n$10^8$: single large-scale run",transform=ax.transAxes,fontsize=7.6); clean(ax)

    ax=axs[1,1]; panel(ax,"d","Complete-container operating points")
    summary={}
    for arm,col in [("R3",C["blue"]),("R5",C["orange"])]:
        x=frozen[f"{arm} optimized rate (bpppb)"]; y=frozen[f"{arm} optimized PSNR (dB)"]
        summary[arm]=(x.mean(),y.mean())
        ax.scatter(x,y,s=28,color=col,alpha=0.68,label=arm)
        ax.scatter(x.mean(),y.mean(),s=145,marker="*",color=col,edgecolor="white",lw=0.7)
    ax.set_xscale("log"); ax.set_xlabel("Complete-container rate (bpppb)"); ax.set_ylabel("PSNR (dB)")
    ratio=summary["R5"][0]/summary["R3"][0]
    ax.text(0.26,0.94,f"Frozen 20-scene development cohort\nR3: {summary['R3'][1]:.3f} dB at {summary['R3'][0]:.3e} bpppb\nR5: {summary['R5'][1]:.3f} dB at {summary['R5'][0]:.5f} bpppb\nR5 mean rate ≈ {ratio:.0f}× R3",
            transform=ax.transAxes,fontsize=7.5,va="top")
    ax.legend(frameon=False,ncol=2,loc="lower right",title="Points: scenes; stars: means",title_fontsize=7,fontsize=7); clean(ax)
    fig.subplots_adjust(left=0.085,right=0.98,top=0.91,bottom=0.10,hspace=0.48,wspace=0.29)
    return fig


def main():
    args=parser("Regenerate Fig4_scale_rate").parse_args()
    paths=save_figure(build_figure(args.data_root),args.output_dir,"Fig4_scale_rate",args.dpi)
    print("Wrote:",*paths,sep="\n")

if __name__=="__main__": main()
