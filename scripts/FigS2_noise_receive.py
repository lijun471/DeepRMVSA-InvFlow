"""FigS2_noise_receive: covariance sensitivity and independent receive-discrepancy ECDFs."""
import numpy as np
import matplotlib.pyplot as plt
from figure_style import apply_style, parser, save_figure, ledger, panel, clean, COLORS

RECEIVE_GUIDE=3.7e-7


def build_figure(data_root):
    apply_style(); C=COLORS
    noise=ledger(data_root,"SD7_synthetic_noise_summary.csv")
    receive=ledger(data_root,"SD7_synthetic_noise_receive.csv")
    fig,axs=plt.subplots(1,3,figsize=(10.15,3.0),facecolor="white",gridspec_kw={"width_ratios":[1,1,1.15]})
    x = np.arange(len(noise))
    labs = [label.replace("scale", "scale\n").replace("corr-", "corr\n")
            for label in noise.condition]
    settings=[(axs[0],"mean_SAD_deg_mean","GT endmember SAD (degrees)","a","Endmember stability"),
              (axs[1],"abundance_RMSE_mean","GT abundance RMSE","b","Abundance stability")]
    for ax,col,ylabel,label,title in settings:
        panel(ax,label,title)
        err=1.96*noise[col.replace("_mean","_sample_sd")]/np.sqrt(noise.n_total)
        ax.errorbar(x,noise[col],yerr=err,fmt="o-",color=C["blue"],capsize=3,ms=3.5)
        ax.set_xticks(x, labs, fontsize=6.7)
        ax.set_ylabel(ylabel); clean(ax)
    ax=axs[2]; panel(ax,"c",f"Independent reception: {receive.ok.astype(bool).sum()}/{len(receive)} passed")
    for col,label,c in [("M_max_error","Endmembers",C["blue"]),("full_A_max_error","Complete abundances",C["orange"]),("X2048_max_error","Sampled reconstruction",C["green"])]:
        vals=np.sort(receive[col].to_numpy()*1e7); ax.plot(vals,np.arange(1,len(vals)+1)/len(vals),label=label,color=c,lw=1.5)
    ax.axvline(RECEIVE_GUIDE*1e7,color=C["grey"],ls="--",lw=0.8)
    ax.set_xlabel(r"Maximum absolute receive discrepancy ($\times 10^{-7}$)"); ax.set_ylabel("Empirical cumulative fraction")
    ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(0,-0.23),fontsize=7); clean(ax)
    fig.subplots_adjust(left=0.065,right=0.985,top=0.82,bottom=0.23,wspace=0.36)
    return fig


def main():
    args=parser("Regenerate FigS2_noise_receive",320).parse_args()
    paths=save_figure(build_figure(args.data_root),args.output_dir,"FigS2_noise_receive",args.dpi)
    print("Wrote:",*paths,sep="\n")

if __name__=="__main__": main()
