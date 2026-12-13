"""FigS5_paired_ablation: paired full-minus-ablated effects with Holm-aware colour."""
import numpy as np
import matplotlib.pyplot as plt
from figure_style import apply_style, parser, save_figure, ledger, panel, clean, COLORS


def build_figure(data_root):
    apply_style(); C=COLORS
    ab=ledger(data_root,"SD45_ablation_paired_statistics.csv")
    fig,axs=plt.subplots(2,2,figsize=(9.6,5.55),facecolor="white")
    settings=[("synthetic","sad_deg","a","Synthetic: endmember SAD"),
              ("synthetic","rmse_a","b","Synthetic: abundance RMSE"),
              ("real","psnr_db","c","Real: PSNR"),
              ("real","sam_deg","d","Real: SAM")]
    for ax,(kind,metric,label,title) in zip(axs.ravel(),settings):
        d=ab[(ab.kind==kind)&(ab.metric==metric)].copy()
        # Preserve archived comparison order; labels are external-readable descriptions.
        y=np.arange(len(d)); panel(ax,label,title)
        colours=[]
        for row in d.itertuples():
            favourable=((row.mean_delta>0 and row.favorable_direction=="positive") or
                        (row.mean_delta<0 and row.favorable_direction=="negative"))
            colours.append(C["green"] if favourable and row.p_holm<0.05 else C["grey"])
        ax.errorbar(d.mean_delta,y,xerr=[d.mean_delta-d.ci95_low,d.ci95_high-d.mean_delta],
                    fmt="none",ecolor=C["dark"],capsize=3,lw=0.9)
        ax.scatter(d.mean_delta,y,c=colours,s=38,zorder=3)
        ax.axvline(0,color="black",lw=0.8)
        comparison_labels={"flow_off":"Flow removed","polish_off":"Polishing removed","volume_off":"Volume term removed"}
        labels=[comparison_labels.get(s.replace("full minus ",""),s) for s in d.comparison]
        ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlabel("Full − ablated (95% CI)")
        if kind=="synthetic" and metric=="rmse_a":
            ax.set_xlim(-0.0022,0.0021)
            ax.set_xticks([-0.002,-0.001,0,0.001,0.002])
        clean(ax,grid="x"); ax.grid(axis="y",visible=False)
    fig.subplots_adjust(left=0.16,right=0.98,top=0.91,bottom=0.12,hspace=0.48,wspace=0.52)
    return fig


def main():
    args=parser("Regenerate FigS5_paired_ablation",320).parse_args()
    paths=save_figure(build_figure(args.data_root),args.output_dir,"FigS5_paired_ablation",args.dpi)
    print("Wrote:",*paths,sep="\n")

if __name__=="__main__": main()
