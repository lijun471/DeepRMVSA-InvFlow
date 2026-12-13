"""Fig6_deployment: measured Jetson encoding, energy and pushbroom line timings."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from figure_style import apply_style, parser, save_figure, ledger, panel, clean, COLORS

POINT_SAMPLE_PER_LINE_GROUP=400
JITTER_SEED=4


def build_figure(data_root):
    apply_style(); C=COLORS
    jet=ledger(data_root,"SD32_emit_jetson_multiscene.csv")
    jreal=jet[(jet.platform=="Jetson25W")&(jet.input_kind=="real_EMIT")].copy()
    scenejet=jreal.groupby("scene").agg(encode_s=("full_encode_s","median"),encode_min=("full_encode_s","min"),
        encode_max=("full_encode_s","max"),energy_J=("net_energy_J_VDD_IN_minus_idle","median"),
        energy_min=("net_energy_J_VDD_IN_minus_idle","min"),energy_max=("net_energy_J_VDD_IN_minus_idle","max")).reset_index()
    scenejet=scenejet.sort_values("encode_s").reset_index(drop=True); x=np.arange(len(scenejet))
    opt=ledger(data_root,"SD31_emit_jetson_optimization.csv")
    opt15=opt[opt.group.str.contains("optimized configuration",regex=False)]
    control=opt[opt.group.str.contains("no-refinement",regex=False)]
    lines=ledger(data_root,"SD34_emit_pushbroom_line_latency.csv")

    fig,axs=plt.subplots(2,2,figsize=(9.85,7.05),facecolor="white")
    ax=axs[0,0]; panel(ax,"a","Jetson Orin Nano: optimized 25 W scene encoding")
    ax.errorbar(x,scenejet.encode_s,yerr=[scenejet.encode_s-scenejet.encode_min,scenejet.encode_max-scenejet.encode_s],fmt="o",color=C["blue"],capsize=3)
    ax.set_xticks(x,scenejet.scene,rotation=45,ha="right"); ax.set_ylabel("End-to-end encode time (s)"); ax.set_xlabel("EMIT scene (five runs each)"); clean(ax)
    ax=axs[0,1]; panel(ax,"b","Idle-subtracted encoding energy")
    ax.errorbar(x,scenejet.energy_J,yerr=[scenejet.energy_J-scenejet.energy_min,scenejet.energy_max-scenejet.energy_J],fmt="o",color=C["orange"],capsize=3)
    ax.set_xticks(x,scenejet.scene,rotation=45,ha="right"); ax.set_ylabel("Net energy (J)"); ax.set_xlabel("EMIT scene (same order as a)"); clean(ax)

    ax=axs[1,0]; panel(ax,"c","Optimized 15 W configuration on EMIT-02")
    vals=[control.encode_s.median(),opt15.encode_s.median()]; mins=[control.encode_s.min(),opt15.encode_s.min()]; maxs=[control.encode_s.max(),opt15.encode_s.max()]
    ax.bar([0,1],vals,color=[C["grey"],C["green"]],width=0.58,yerr=[np.array(vals)-mins,np.array(maxs)-vals],capsize=4)
    ax.set_xticks([0,1],["No-refinement\ncontrol","Optimized\nconfiguration"]); ax.set_ylabel("Encode time (s)"); ax.set_ylim(0,52)
    for i,v in enumerate(vals): ax.text(i,v+1.5,f"{v:.1f} s",ha="center",fontweight="bold")
    ax.text(0.03,0.94,f"Optimized: {opt15.PSNR_dB.median():.3f} dB PSNR, {opt15.SAM_deg.median():.3f}° SAM\nControl: {control.PSNR_dB.iloc[0]:.3f} dB PSNR, {control.SAM_deg.iloc[0]:.3f}° SAM",
            transform=ax.transAxes,fontsize=7.5,va="top"); clean(ax)

    ax=axs[1,1]; panel(ax,"d","Forward processing meets the 8-ms line budget")
    parts=[lines.MLP_forward_ms,lines.update_plus_MLP_ms]
    bp=ax.boxplot(parts,positions=[0,1],widths=0.50,patch_artist=True,showfliers=False,medianprops={"color":C["dark"]})
    for b,col in zip(bp["boxes"],[C["blue"],C["red"]]): b.set_facecolor(col); b.set_alpha(0.55); b.set_edgecolor(col)
    for i,z in enumerate(parts):
        rng=np.random.default_rng(JITTER_SEED+i); sample=z.sample(min(POINT_SAMPLE_PER_LINE_GROUP,len(z)),random_state=2)
        ax.scatter(rng.normal(i,0.055,len(sample)),sample,s=3,color=[C["blue"],C["red"]][i],alpha=0.18)
    ax.axhline(8,color=C["red"],ls="--",lw=1,label="8 ms line budget"); ax.set_yscale("log")
    ax.set_xticks([0,1],["MLP forward","Update + MLP"]); ax.set_ylabel("Processing time per line (ms, log scale)")
    ax.legend(frameon=False,loc="upper left")
    byscene=lines.groupby("scene").MLP_forward_ms.mean() if "scene" in lines else pd.Series([lines.MLP_forward_ms.mean()])
    update_byscene=lines.groupby("scene").update_plus_MLP_ms.mean() if "scene" in lines else pd.Series([lines.update_plus_MLP_ms.mean()])
    n_lines=len(lines); forward_over=int((lines.MLP_forward_ms>8).sum()); update_over=int((lines.update_plus_MLP_ms>8).sum())
    ax.text(0.98,0.39,f"Forward: mean {byscene.min():.3f}–{byscene.max():.3f} ms; max. {lines.MLP_forward_ms.max():.3f} ms\nForward over 8 ms: {forward_over:,}/{n_lines:,}\nUpdate + MLP: mean {update_byscene.min():.2f}–{update_byscene.max():.2f} ms\nUpdate-inclusive over 8 ms: {update_over:,}/{n_lines:,}",
            transform=ax.transAxes,fontsize=7.0,ha="right",va="bottom",
            bbox={"facecolor":"white","edgecolor":"none","alpha":0.85,"pad":1.5}); clean(ax)
    fig.subplots_adjust(left=0.085,right=0.98,top=0.91,bottom=0.14,hspace=0.54,wspace=0.28)
    return fig


def main():
    args=parser("Regenerate Fig6_deployment").parse_args()
    paths=save_figure(build_figure(args.data_root),args.output_dir,"Fig6_deployment",args.dpi)
    print("Wrote:",*paths,sep="\n")

if __name__=="__main__": main()
