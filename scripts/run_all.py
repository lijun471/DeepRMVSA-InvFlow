"""Run any or all 11 figure scripts sequentially without overwriting existing outputs.

Examples:
  python run_all.py --output-dir ../试绘_001 --dpi 144
  python run_all.py --only Fig3_analysis_products Fig5_RD_quantization --dpi 300
"""
from pathlib import Path
import argparse
import subprocess
import sys

SCRIPTS=[
 "Fig1_method.py","Fig2_EMIT_decoded_products.py","Fig3_analysis_products.py",
 "Fig4_scale_rate.py","Fig5_RD_quantization.py","Fig6_deployment.py",
 "FigS1_synthetic_scale.py","FigS2_noise_receive.py","FigS3_reference_diagnostics.py",
 "FigS4_EMIT20_browser.py","FigS5_paired_ablation.py",
]
SCRIPT_DIR=Path(__file__).resolve().parent
PACKAGE_ROOT=SCRIPT_DIR.parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only",nargs="*",choices=[Path(s).stem for s in SCRIPTS],help="Subset of figure stems; default is all 11")
    p.add_argument("--data-root",type=Path,default=PACKAGE_ROOT/"SourceData")
    p.add_argument("--output-dir",type=Path,default=PACKAGE_ROOT/"重绘输出_不覆盖签准图件")
    p.add_argument("--dpi",type=float,default=None,help="Override every script's default PNG resolution")
    args=p.parse_args()
    requested_scripts=[s for s in SCRIPTS if not args.only or Path(s).stem in args.only]
    for script in requested_scripts:
        cmd=[sys.executable,str(SCRIPT_DIR/script),"--data-root",str(args.data_root.resolve()),"--output-dir",str(args.output_dir.resolve())]
        if args.dpi is not None: cmd += ["--dpi",str(args.dpi)]
        print("\n===",script,"===",flush=True)
        subprocess.run(cmd,check=True,cwd=SCRIPT_DIR)
    print(f"\nCompleted {len(requested_scripts)} figure(s). Outputs: {args.output_dir.resolve()}")

if __name__=="__main__": main()
