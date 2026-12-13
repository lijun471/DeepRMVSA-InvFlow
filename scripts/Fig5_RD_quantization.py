"""Fig5_RD_quantization: measured HySpecNet RD, paired budgets and quantization ECDFs."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figure_style import apply_style, parser, save_figure, ledger, ci95, panel, clean, COLORS

METHOD_STYLE={
 "DeepRMVSA-InvFlow":("#2B6F9F","o"),"PCA+JPEG2000":("#D9822B","s"),
 "JPEG2000":("#7F8C96","^"),"CCSDS-123.0-B-2":("#238B68","D"),
 "3D-CAE":("#7654A6","v"),"HyCoT":("#C59A27","P"),
 "SSCNet (2D-CAE)":("#8B5E83","X"),"1D-CAE":("#4D908E","<"),
}


def build_figure(data_root):
    apply_style(); C=COLORS
    resid=ledger(data_root,"SD17_hyspecnet_residual_rd.csv")
    paired=ledger(data_root,"SD38_hyspecnet_paired_budget.csv")
    qa=ledger(data_root,"SD40_hyspecnet_quantization_bbans.csv")
    q8=ledger(data_root,"SD40_hyspecnet_q8_paired_loss.csv")
    oldq4loss=qa.old_q16_psnr_db-qa.old_q4_psnr_db
    fig,axs=plt.subplots(2,2,figsize=(11.2,8.15),facecolor="white")

    for ax,name,label,title in [
        (axs[0,0],"SD14_hyspecnet_easy_rd.csv","a","HySpecNet easy split ($128^2$ patches)"),
        (axs[0,1],"SD15_hyspecnet_hard_rd.csv","b","HySpecNet hard RD split ($128^2$ patches)")]:
        d=ledger(data_root,name); panel(ax,label,title)
        for method,(col,mark) in METHOD_STYLE.items():
            z=d[d.Method==method]
            if len(z): ax.scatter(z["Rate (bpppb)"],z["PSNR (dB)"],s=25 if method!="DeepRMVSA-InvFlow" else 52,
                                  color=col,marker=mark,alpha=0.82)
        if label=="a":
            z=resid[resid.Method.str.startswith("RSZ2")]
            ax.plot(z.bpppb,z["PSNR (dB)"],"o-",color=C["red"],ms=3.5,lw=1.1)
            z=resid[resid.Method=="IFR2 rank-4 q4"]
            ax.scatter(z.bpppb,z["PSNR (dB)"],s=75,color=C["red"],marker="*")
        ax.set_xscale("log"); ax.set_xlabel("Measured rate (bpppb)"); ax.set_ylabel("PSNR (dB)")
        ax.set_ylim(23,59)
        n_above = int((d["PSNR (dB)"] > ax.get_ylim()[1]).sum())
        ax.text(0.98, 0.04, f"{n_above} baseline points above the displayed range\nFull values in SD{14 if label == 'a' else 15}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
        clean(ax)

    handles=[Line2D([0],[0],marker=m,color="none",markerfacecolor=c,markeredgecolor=c,markersize=5,label=k)
             for k,(c,m) in METHOD_STYLE.items()]
    handles += [Line2D([0],[0],marker="o",color=C["red"],lw=1,markersize=4,label="DeepRMVSA-InvFlow + scalar residual"),
                Line2D([0],[0],marker="*",color="none",markerfacecolor=C["red"],markeredgecolor=C["red"],markersize=8,label="DeepRMVSA-InvFlow + rank-4 residual")]
    fig.legend(handles=handles,frameon=False,fontsize=6.8,ncol=5,loc="upper center",bbox_to_anchor=(0.53,0.995))

    ax=axs[1,0]; panel(ax,"c","Paired 64-patch budget-controlled follow-up")
    g=paired.groupby("target").agg(actual=("actual_bpppb","mean"),baseline=("baseline_rate","mean"),gain=("PSNR_gain","mean")).reset_index()
    ax.plot(g.target,g.target,"k--",lw=0.9,label="Nominal target")
    ax.plot(g.target,g.actual,"o-",color=C["blue"],label="Budget-controlled configuration")
    ax.plot(g.target,g.baseline,"s--",color=C["orange"],label="Registered rank-64 reference")
    ax.set_xlabel("Nominal target rate (bpppb)"); ax.set_ylabel("Measured mean rate (bpppb)")
    ax.legend(frameon=False,loc="upper left",fontsize=7)
    for i,row in enumerate(g.itertuples()):
        offset, alignment = (7, -9), "left"
        if i == 0:
            offset = (7, 0)
        if i == len(g) - 1:
            offset, alignment = (-8, -34), "right"
        ax.annotate(f"+{row.gain:.3f} dB", (row.target, row.actual), xytext=offset,
                    textcoords="offset points", fontsize=7.2, color=C["green"],
                    ha=alignment, va="center")
    ax.text(0.98,0.06,"All actual rates remain below target.\nLabels: paired PSNR gain over rank-64 reference.",transform=ax.transAxes,fontsize=7.4,ha="right"); clean(ax)

    ax=axs[1,1]; panel(ax,"d","Quantization robustness on 1,000 patches")
    fixed_over=int((oldq4loss>2).sum()); adaptive_over=int((qa.PSNR_loss_vs_q16_db>2).sum()); q8max=q8.PSNR_loss_vs_q16_db.max()
    for vals,col,label in [(oldq4loss,C["red"],f"Fixed 4-bit ({fixed_over}/1000 > 2 dB)"),
                           (qa.PSNR_loss_vs_q16_db,C["blue"],f"Adaptive 4-bit ({adaptive_over}/1000 > 2 dB)"),
                           (q8.PSNR_loss_vs_q16_db,C["green"],f"8-bit (max. loss {q8max:.4f} dB)")]:
        v=np.sort(np.asarray(vals)); y=np.arange(1,len(v)+1)/len(v); ax.plot(v,y,color=col,label=label,lw=1.8)
    ax.axvline(2,color=C["grey"],ls="--",lw=1); ax.set_xlim(-0.25,2.45)
    ax.set_xlabel("PSNR loss versus 16-bit (dB)"); ax.set_ylabel("Empirical cumulative fraction")
    ax.legend(frameon=False,loc="lower right",bbox_to_anchor=(0.81,0.06),fontsize=7); clean(ax)
    fig.subplots_adjust(left=0.075,right=0.98,top=0.87,bottom=0.09,hspace=0.40,wspace=0.25)
    return fig


def main():
    args=parser("Regenerate Fig5_RD_quantization").parse_args()
    paths=save_figure(build_figure(args.data_root),args.output_dir,"Fig5_RD_quantization",args.dpi)
    print("Wrote:",*paths,sep="\n")

if __name__=="__main__": main()
