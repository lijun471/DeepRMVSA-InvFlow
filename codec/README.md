# DeepRMVSA-InvFlow codec examples

Run all commands from the repository root. Use a clean environment and a new output folder per run. These checks use generated inputs and do not need the Zenodo archive. All reported tolerances apply to the software checks only.

## 1. Encode a synthetic scene and decode the IFC1 file in MATLAB

Start MATLAB in the repository root with its default search path. Add only the folder shown here. An unrelated `VCA.m` elsewhere on the path can change the initialization. The encoder includes a fallback routine. The example uses 8-bit weights, no QP polish, 48 × 48 pixels, 24 bands and five endmembers.

```matlab
addpath(fullfile(pwd,'codec','matlab'))
demo_ifc1('outputs_ifc1')
```

The demo trains the coordinate model on generated spectra, writes `synthetic.ifc`, decodes it and checks the dimensions, finite values and matrix product. It writes `decoded.mat` containing the reconstructed spectra X, abundances A and endmembers M. The interfaces are `invflow_encoder(Y,cfg)` and `invflow_decoder(file)`. The input has bands in rows and pixels in columns. See the source headers for configuration options.

## 2. Check the same file with the independent Python receiver

Use Python 3.11 or later. The first command also installs the figure and table dependencies. A CPU build of PyTorch is sufficient for the paired test.

```sh
python -m pip install -r requirements.txt
python -m pip install -r codec/paired/requirements.txt
python codec/check_matlab.py outputs_ifc1
```

The Python decoder reads the transmitted stream and checks all elements of X, A and M against MATLAB to absolute tolerance 1e-5. The decoder in `paired/code/R3/emit_ifc_receiver.py` can also be used directly.

## 3. Run the paired CPU example without MATLAB

```sh
python codec/paired/demo/run_demo.py --output outputs_cpu
```

The paired example generates an 8 × 8 scene and an IFC1 initialization, then runs two variants of the R3 nonnegativity protocol. It uses `gpu_opt.py` on the CPU, `evaluate_stage2.py` for evaluation and `paired_analysis.py` for the paired comparison. Look for `PASS` and two completed runs in `outputs_cpu/DEMO_RESULT.json`. The example overrides the research configuration with a short synthetic protocol. It does not run the eight-scene study.

## 4. Check residual coding without MATLAB

```sh
python codec/residual/demo_residual.py --output outputs_residual
```

The example generates a 128 × 128 × 202 test input, packages a base stream, encodes a rank-four, four-bit residual and compares the IFR2 receiver result to the encoder-side reconstruction. The tolerance is 1e-10 absolute plus 1e-10 relative. The two binary files remain in the output folder.

## Scope

The main MATLAB implementation is from the EMIT native code. The Python paired example is derived from the SD51 pilot. The residual branch uses the archived HySpecNet receiver and IFR2 implementation. The examples supply generated inputs and local output paths. The two MATLAB decoder variants are kept in separate directories. Do not add the entire repository recursively to the MATLAB path.

These tests exercise the software interfaces. Repeating the formal scene fitting, third-party baseline runs, native EMIT measurements or Jetson and GPU timing studies requires their original inputs, configurations and platforms. For plots and table summaries from the archived results, see the [reproduction guide](../docs/reproduction.md).

## 中文运行提示

在仓库根目录执行命令，每次指定新的输出目录。第 1 步生成 IFC1 文件，第 2 步用独立的 Python 接收器逐元素比对。只使用 Python 时，安装第 2 步的依赖即可运行第 3、4 步。正式实验的硬件计时与观测数据拟合需另备环境及原始输入。
