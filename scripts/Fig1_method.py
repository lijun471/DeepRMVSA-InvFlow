"""Regenerate the current Fig1_method schematic; no observational input data required.

The uploaded Fig1_redraw_v4_code.py is an earlier, different schematic and is retained
separately in provenance/. This script follows the signed-off three-panel composition.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches
from figure_style import apply_style, parser, save_figure, COLORS, EXPORT, FONT


def build_figure():
    apply_style()
    C = COLORS
    NAVY, BLUE, TEAL = C["navy"], "#3F708E", C["teal"]
    OCHRE, CORAL, MUTED, LINE = C["ochre"], C["coral"], C["muted"], C["line"]
    PALE, PALEBLUE = C["pale"], C["pale_blue"]
    PALETEAL, PALEOCHRE, PALEROSE = C["pale_teal"], C["pale_ochre"], C["pale_rose"]

    # Edit canvas and logical coordinate system here.
    fig = plt.figure(figsize=(9.4, 6.612), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 13.2); ax.set_ylim(0, 9.28); ax.axis("off")

    def box(x, y, w, h, fc="white", ec=LINE, lw=0.8, r=0.09, ls="-", z=2):
        p = patches.FancyBboxPatch((x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
            linestyle=ls, zorder=z)
        ax.add_patch(p); return p

    def text(x, y, s, size=8, color=NAVY, weight="normal", ha="center",
             va="center", style="normal", rotation=0, z=8):
        return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
            ha=ha, va=va, fontstyle=style, rotation=rotation, zorder=z, linespacing=1.22)

    def arrow(p0, p1, color=NAVY, lw=1.2, rad=0, ls="-", ms=10, z=6):
        p = patches.FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms,
            color=color, lw=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}",
            shrinkA=2, shrinkB=2, capstyle="round", zorder=z)
        ax.add_patch(p); return p

    def heading(x, y, letter, title):
        text(x, y, letter, FONT["panel"], weight="bold", ha="left")
        text(x + 0.34, y, title, 10.5, weight="bold", ha="left")

    def cube(x, y, w, h, layers=5):
        cols = plt.cm.viridis(np.linspace(0.12, 0.88, layers))
        for k in range(layers - 1, -1, -1):
            dx, dy = 0.055*k, 0.065*k
            ax.add_patch(patches.Rectangle((x+dx, y+dy), w, h,
                fc=cols[layers-1-k], ec="white", lw=0.55, alpha=0.9, zorder=4))
        ax.add_patch(patches.Rectangle((x, y), w, h, fc="none", ec=NAVY, lw=0.75, zorder=5))
        for i in range(1, 5): ax.plot([x+w*i/5]*2, [y, y+h], color="white", lw=0.32, zorder=5)
        for i in range(1, 4): ax.plot([x, x+w], [y+h*i/4]*2, color="white", lw=0.32, zorder=5)

    def matrix(x, y, w, h, kind, cmap):
        a = np.ones((7, 7))*0.12
        if kind == "L":
            for i in range(7):
                for j in range(7):
                    if i >= j: a[i, j] = 0.25 + 0.65*(i-j+1)/7
        elif kind == "R":
            for i in range(7): a[i, i] = 0.25 + 0.65*i/6
        else:
            a = np.array([[0.18+0.78*(np.sin(1.7*i+2.1*j)+1)/2
                           for j in range(7)] for i in range(7)])
        ax.imshow(a, extent=(x, x+w, y, y+h), cmap=cmap, vmin=0, vmax=1,
                  alpha=0.9, zorder=5, aspect="auto")
        ax.add_patch(patches.Rectangle((x, y), w, h, fc="none", ec=NAVY, lw=0.55, zorder=6))

    def simplex(x, y, s, fc="white", ec=NAVY, margin=True):
        A, B, Cp = np.array([x,y]), np.array([x+s,y]), np.array([x+s/2,y+0.86*s])
        ax.add_patch(patches.Polygon([A,B,Cp], closed=True, fc=fc, ec=ec, lw=0.9, zorder=5))
        if margin:
            for frac, lw, ls in [(0.32,1.25,"-"),(0.48,0.8,(0,(3,2)))]:
                p1, p2 = A+frac*(Cp-A), A+frac*(B-A)
                ax.plot([p1[0],p2[0]],[p1[1],p2[1]],color=CORAL,lw=lw,ls=ls,zorder=6)
        return A, B, Cp

    # a | Scene-specific encoding
    heading(0.28, 8.98, "a", "Scene-specific encoding")
    cube(0.55, 7.66, 1.45, 0.73, 6)
    text(1.34, 7.42, "Hyperspectral scene", 7.5, weight="bold")
    box(2.55, 7.48, 2.30, 1.04, fc=PALE)
    text(3.70, 8.30, "Streaming reduction", 8.5, weight="bold")
    text(3.70, 7.91, "PCA basis + offset", 7.4, color=MUTED)
    arrow((2.12,7.99),(2.51,7.99))
    box(0.55,4.65,4.30,2.30,fc="white",ec=BLUE,lw=1.0)
    text(2.70,6.72,"Joint scene fitting",9,weight="bold",color=BLUE)
    box(0.75,5.15,1.82,1.23,fc=PALEBLUE,ec="#B8CBD6",lw=0.65,r=0.06)
    text(1.66,6.16,"Coordinate MLP",7.3,weight="bold")
    node_cols=[0.96,1.29,1.64,1.99,2.33]; counts=[2,4,4,4,2]; nodes=[]
    for ci,(xx,nn) in enumerate(zip(node_cols,counts)):
        col=[]
        for yy in np.linspace(5.39,5.86,nn):
            ax.add_patch(patches.Circle((xx,yy),0.034,fc="white",ec=BLUE,lw=0.45,zorder=7)); col.append((xx,yy))
        nodes.append(col)
    for ci in range(4):
        for p0 in nodes[ci]:
            for p1 in nodes[ci+1]: ax.plot([p0[0],p1[0]],[p0[1],p1[1]],color=MUTED,lw=0.22,alpha=0.55,zorder=6)
    text(1.66,5.23,"Fourier features + softmax",6.2,color=MUTED)
    box(2.79,5.15,1.84,1.23,fc=PALEOCHRE,ec="#DBC6AC",lw=0.65,r=0.06)
    text(3.71,6.16,"Invertible simplex",7.3,weight="bold")
    text(3.71,5.94,r"$Q=LQ_0R$",8.2)
    for k,(kind,lab,cmap) in enumerate([("L","$L$","Blues"),("Q0","$Q_0$","Oranges"),("R","$R$","Blues")]):
        matrix(2.99+k*0.49,5.39,0.29,0.29,kind,cmap); text(3.135+k*0.49,5.25,lab,6.4)
        if k<2:text(3.40+k*0.49,5.53,r"$\times$",7,color=MUTED)
    arrow((3.70,7.45),(3.70,6.99))
    box(0.55,2.86,4.30,1.30,fc=PALE)
    text(2.70,3.91,"Quantize + package",8.7,weight="bold")
    for k,(lab,fc) in enumerate([("4",PALEROSE),("8",PALEBLUE),("16",PALETEAL)]):
        box(2.30+k*0.52,3.48,0.40,0.29,fc=fc,ec=LINE,lw=0.55,r=0.05); text(2.50+k*0.52,3.625,lab,7.2,weight="bold")
    text(1.01,3.62,"Bits per tensor",6.2,color=MUTED,ha="left")
    xx=0.82
    for lab,ww,cc in [("network",1.10,BLUE),("simplex",0.96,OCHRE),("metadata",1.02,TEAL)]:
        box(xx,3.00,ww,0.30,fc=cc,ec="white",lw=0.35,r=0.035,z=4); text(xx+ww/2,3.15,lab,6.0,color="white"); xx+=ww+0.10
    text(2.70,2.68,"optional residual",6.2,color=MUTED)
    text(2.70,2.37,"Rate from measured bytes",8.4,weight="bold",color=BLUE)
    arrow((2.70,4.62),(2.70,4.19))
    route=ax.plot([4.91,5.38,5.38],[3.50,3.50,7.99],color=BLUE,lw=1.35,ls=(0,(5,3)),zorder=4)[0]
    route.set_dash_capstyle("round"); arrow((5.38,7.99),(5.92,7.99),color=BLUE,lw=1.35,ms=11)
    text(5.21,5.65,"downlink",6.8,color=BLUE,rotation=90)

    # b | Shared product decoding
    heading(5.82,8.98,"b","Shared product decoding")
    box(6.02,7.48,1.85,1.02,fc=PALEBLUE,ec=BLUE,lw=0.9)
    text(6.945,8.29,"Receive",8.5,weight="bold"); text(6.945,7.89,"dequantize",7,color=MUTED)
    box(8.43,7.35,3.94,1.28,fc="white",ec=TEAL,lw=1.0)
    text(10.40,8.39,"Shared decoder",9,weight="bold",color=TEAL)
    text(10.40,7.89,"one forward pass",7.2,color=MUTED)
    arrow((7.90,7.99),(8.39,7.99))
    out_y,out_h=5.05,1.52
    for x0,w,title,fc,ec in [(6.02,1.86,"Abundances",PALE,"#B8CBD6"),(8.22,1.86,"Endmembers",PALEOCHRE,"#DBC6AC"),(10.42,1.95,"Spectral cube",PALETEAL,"#B7D0C8")]:
        box(x0,out_y,w,out_h,fc=fc,ec=ec); text(x0+w/2,6.34,title,8,weight="bold")
    yy,xx=np.mgrid[0:32,0:32]
    raw=np.array([np.exp(-((xx-cx)**2+(yy-cy)**2)/sig)+0.03 for cx,cy,sig in [(10,21,85),(23,20,70),(15,8,80)]])
    raw/=raw.sum(axis=0,keepdims=True)
    for k in range(3):
        x0=6.15+k*0.54
        ax.imshow(raw[k],extent=(x0,x0+0.46,5.34,5.99),cmap="inferno",zorder=5,aspect="auto")
    wl=np.linspace(0,1,120)
    for k,cc in enumerate([BLUE,CORAL,TEAL,OCHRE]):
        sp=0.18+np.exp(-((wl-(0.20+0.14*k))**2)/0.010)+0.38*np.exp(-((wl-(0.78-0.04*k))**2)/0.026)
        ax.plot(8.43+wl*1.43,5.35+0.67*sp/sp.max(),color=cc,lw=1.05,zorder=6)
    cube(10.85,5.43,1.05,0.52,5); text(11.37,5.21,"optional residual",6,color=MUTED)
    arrow((9.18,7.33),(7.00,6.61),rad=0.14); arrow((10.37,7.33),(9.17,6.61),rad=0.08); arrow((11.50,7.33),(11.38,6.61),rad=-0.04)

    # c | Optimization and receive checks
    heading(5.82,4.63,"c","Optimization and receive checks")
    cy,ch,cw=1.12,2.86,2.08
    cards=[(6.02,PALEROSE,CORAL,"Noise-aware margins"),(8.43,PALEOCHRE,OCHRE,"Guarded polish"),(10.84,PALEBLUE,BLUE,"Receive checks")]
    for x0,fc,ec,title in cards:
        box(x0,cy,cw,ch,fc=fc,ec=ec,lw=0.85); text(x0+cw/2,3.75,title,7.4,weight="bold",color=ec)
    simplex(6.42,1.79,1.25,fc="white")
    text(7.06,3.35,"facet constraints",6.5,color=MUTED); text(7.06,1.50,"pointwise",7,weight="bold")
    A,B,Cp=simplex(8.81,1.79,1.25,fc="white")
    p0=A+0.17*(Cp-A)+np.array([0.06,-0.02]); p1=A+0.37*(Cp-A)+np.array([0.055,0.025])
    ax.add_patch(patches.Circle(p0,0.035,fc="white",ec=NAVY,lw=0.7,zorder=7)); ax.add_patch(patches.Circle(p1,0.035,fc=CORAL,ec=NAVY,lw=0.7,zorder=7)); arrow(p0,p1,color=CORAL,lw=1.0,ms=8,z=8)
    text(9.47,1.49,"guarded acceptance",6.7,weight="bold")
    box(11.10,2.63,0.62,0.62,fc=NAVY,ec=NAVY,r=0.05); text(11.41,2.94,"IFC1",7,color="white",weight="bold"); arrow((11.74,2.94),(12.02,2.94),lw=1.0,ms=8)
    for k,(lab,cc) in enumerate([("$M$",OCHRE),("$A$",TEAL),(r"$\hat X$",BLUE)]):
        y0=3.25-k*0.34; ax.add_patch(patches.Rectangle((12.04,y0-0.09),0.14,0.14,fc="white",ec=cc,lw=0.8,zorder=6)); text(12.25,y0,lab,6.2,ha="left")
    text(11.89,1.51,"decoded products",6.7,weight="bold")
    arrow((8.13,2.55),(8.39,2.55),lw=1.0,ms=8); arrow((10.54,2.55),(10.80,2.55),lw=1.0,ms=8)
    return fig


def main():
    args = parser("Regenerate Fig1_method", EXPORT["schematic_dpi"]).parse_args()
    paths = save_figure(build_figure(), args.output_dir, "Fig1_method", args.dpi,
                        bbox_inches=None, pad_inches=0)
    print("Wrote:", *paths, sep="\n")


if __name__ == "__main__":
    main()
