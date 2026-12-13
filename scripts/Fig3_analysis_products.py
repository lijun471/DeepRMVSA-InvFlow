"""Fig3_analysis_products: synthetic GT, external L2B and native same-data reference."""
import numpy as np
import matplotlib.pyplot as plt
from figure_style import apply_style, parser, save_figure, ledger, ci95, panel, clean, COLORS


def build_figure(data_root):
    apply_style(); C = COLORS
    syn = ledger(data_root, "SD42_synthetic_product_metrics.csv")
    l2b = ledger(data_root, "SD5_emit_l2b_calibrated_tests.csv")
    frozen = ledger(data_root, "SD37_emit_20_scene_development_metrics.csv")

    fig = plt.figure(figsize=(11.6, 6.65), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], hspace=0.52, wspace=0.26,
                          left=0.07, right=0.975, top=0.91, bottom=0.12)
    ax = fig.add_subplot(gs[0,0]); panel(ax,"a","Controlled generator ground truth at $256^2$ pixels")
    qs=[4,8,16]
    means=[]; halves=[]
    for q in qs:
        _,mean,half=ci95(syn[(syn.H==256)&(syn.qbits==q)].GT_A_RMSE); means.append(mean); halves.append(half)
    ax.errorbar(qs,means,yerr=halves,fmt="o-",color=C["blue"],capsize=3)
    ax.set_yscale("log"); ax.set_xticks(qs); ax.set_xlabel("Weight precision (bits)")
    ax.set_ylabel("GT abundance RMSE (log scale)"); clean(ax)
    ax2=ax.twinx(); psnr=[syn[(syn.H==256)&(syn.qbits==q)].PSNR_db.mean() for q in qs]
    ax2.plot(qs,psnr,"s--",color=C["orange"]); ax2.set_ylabel("PSNR (dB)")
    ax2.tick_params(axis="y",colors=C["orange"]); ax2.spines["top"].set_visible(False)
    sad={q:(syn[(syn.H==256)&(syn.qbits==q)].GT_SAD_deg.mean(),syn[(syn.H==256)&(syn.qbits==q)].GT_SAD_deg.std(ddof=1)) for q in qs}
    counts=[int(syn[(syn.H==256)&(syn.qbits==q)].joint_PASS.sum()) for q in qs]
    ax.text(0.97,0.43,
        "GT endmember SAD (mean ± s.d.):\n"
        f"q4: {sad[4][0]:.3f} ± {sad[4][1]:.3f}°; q8/q16: {sad[8][0]:.3f} ± {sad[8][1]:.3f}°\n"
        + r"SAD$^{\mathrm{or}}$ ≤ 1° and abundance RMSE$^{\mathrm{or}}$ ≤ 0.02:" + "\n"
        f"{counts[0]}/40, {counts[1]}/40, {counts[2]}/40 scenes (4, 8, 16 bits)",
        transform=ax.transAxes,fontsize=7.4,ha="right",va="top",
        bbox={"facecolor":"white","edgecolor":"none","alpha":0.9,"pad":2})

    ax=fig.add_subplot(gs[1,0]); panel(ax,"b","External EMIT L2B spatial consistency")
    d=l2b[l2b.verdict!="insufficient support"].copy().sort_values("contrast",ascending=True)
    labels=[f"{r.scene} · {r.mineral}" for r in d.itertuples()]; y=np.arange(len(d))
    colors=[C["blue"] if v=="PASS" else C["orange"] for v in d.verdict]
    ax.barh(y,d.contrast,color=colors,alpha=0.9,height=0.62)
    ax.set_yticks(y,labels); ax.axvline(0,color=C["grey"],lw=0.8)
    ax.set_xlabel("Median abundance contrast (inside − outside L2B support)")
    ax.set_xlim(-0.009,0.0085); clean(ax,grid="x"); ax.grid(axis="y",visible=False)
    ax.text(0.97,0.08,"6/25 candidates supported\n5 screen-positive after Holm correction\nNontronite retained as screen-negative",
            transform=ax.transAxes,fontsize=7.2,ha="right",va="bottom")

    ax=fig.add_subplot(gs[:,1]); panel(ax,"c","Native EMIT: estimator-dependent decomposition agreement")
    sad_col="Scene-mean endmember SAD_or (deg)"; rmse_col="Abundance RMSE_or"
    x=frozen[rmse_col]; y=frozen[sad_col]
    ax.scatter(x,y,s=36,color=C["purple"],alpha=0.75,edgecolor="white",lw=0.4,label="20 scenes")
    ax.scatter(x.mean(),y.mean(),s=170,marker="*",color=C["gold"],edgecolor="white",lw=0.7,label="Cohort mean",zorder=4)
    ax.set_xlabel(r"Abundance RMSE$^{\mathrm{or}}$")
    ax.set_ylabel(r"Scene-mean endmember SAD$^{\mathrm{or}}$ (degrees)")
    ax.set_ylim(0,75); ax.set_xlim(0,0.145); clean(ax)
    ax.text(0.04,0.96,f"Mean SAD$^{{\\mathrm{{or}}}}$ = {y.mean():.2f}°; abundance RMSE$^{{\\mathrm{{or}}}}$ = {x.mean():.4f}\nSame-data estimator agreement\nFixed 20-scene EMIT development cohort",
            transform=ax.transAxes,fontsize=7.8,va="top")
    ax.legend(frameon=False,loc="lower right",fontsize=7)
    return fig


def main():
    args=parser("Regenerate Fig3_analysis_products").parse_args()
    paths=save_figure(build_figure(args.data_root),args.output_dir,"Fig3_analysis_products",args.dpi)
    print("Wrote:",*paths,sep="\n")

if __name__=="__main__": main()
