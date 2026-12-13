# 全部正文与 SI 图件 Python 微调代码

对应论文：*Downlinking representations, not pixels: Analysis-ready onboard compression of hyperspectral Earth observations*。

本包覆盖六张正文图和五张正式 SI 图，并附带实际绘图所需的归档 Source Data。默认同时输出 PDF 和 PNG，且拒绝覆盖已有输出。

## 重要的源码血缘说明

当前签准图件的最终历史绘图脚本没有完整保留：

- 用户上传的 `Fig1_redraw_v4_code.py` 是较早且构图不同的方法图版本，不是当前 `Fig1_method` 的原样源码。
- 工作目录中的 `create_figures.py` 使用旧图号、旧面板和旧标题，与当前正式图件不一致。
- SI 的 `render_si_figures.py` 仅复制已生成文件，不是绘图源码。

因此，本包的十一张脚本是**依据当前签准图件、图注、验证记录和真实归档 Source Data 整理的可编辑重建脚本**。它们重新生成相同的科学内容、数据点和显示协议，但不声称与签准 PDF／PNG 逐像素或逐字节一致。早期脚本不作为当前图的权威生成器混入本包。

空间产品直接读取逐像元归档 ZIP／CSV；没有从均值、标准差、图注或图片反推空间数组、逐初始化、逐 patch 或逐流数据。

## 图件范围

正文：

1. `Fig1_method`
2. `Fig2_EMIT_decoded_products`
3. `Fig3_analysis_products`
4. `Fig4_scale_rate`
5. `Fig5_RD_quantization`
6. `Fig6_deployment`

正式 SI：

1. `FigS1_synthetic_scale`
2. `FigS2_noise_receive`
3. `FigS3_reference_diagnostics`
4. `FigS4_EMIT20_browser`
5. `FigS5_paired_ablation`

旧别名 `FigS1_noise_receive` 和 `FigS2_synthetic_scale` 不另设生成器；它们不是当前正式 SI 的独立图件。

## 环境与运行

建议使用 Python 3.10 或更新版本。依赖见 `requirements.txt`：

```bash
python -m pip install -r requirements.txt
```

试绘全部十一图，使用较低 PNG 分辨率：

```bash
cd scripts
python run_all.py --output-dir ../试绘_001 --dpi 144
```

按各图默认正式分辨率生成：

```bash
python run_all.py --output-dir ../正式重绘_001
```

只重绘指定图：

```bash
python run_all.py \
  --only Fig2_EMIT_decoded_products Fig5_RD_quantization \
  --output-dir ../局部微调_001
```

单独运行一张图：

```bash
python Fig3_analysis_products.py --output-dir ../Fig3微调_001 --dpi 300
```

如果数据目录移动，显式指定：

```bash
python run_all.py --data-root /你的路径/SourceData --output-dir /你的路径/新输出目录
```

**每次请使用新的输出目录。** 如果目标 PDF 或 PNG 已存在，脚本会抛出 `FileExistsError`，不会覆盖签准图件或前一次试绘。

## 微调入口

### 全局样式

编辑 `scripts/figure_style.py`：

- `COLORS`：全部主色、辅助色和网格色。
- `FONT`：字体族、正文字号、标题、刻度和图例字号。
- `EXPORT`：正文、SI 和方法示意图的默认 DPI。
- `apply_style()`：线宽、PDF 字体类型和其他 Matplotlib 参数。
- `save_figure()`：PDF／PNG 导出及非覆盖保护。

### 单图布局

每张图均有独立脚本，可直接修改：

- `figsize`：画布尺寸。
- `subplots_adjust` 或 `add_gridspec`：面板位置、间距和宽度比。
- `panel()` 的 `x`、`y`：a、b、c、d 标签位置。
- `set_xlim`、`set_ylim`、`set_xticks`：坐标范围和刻度。
- `cmap`、`vmin`、`vmax`：色图及显示范围。

Fig. 2 的主要显示参数集中在脚本顶部：`SCENES`、`ABUNDANCE_CHANNELS`、`RMSE_CMAP`、`RMSE_VMAX`、`ABUNDANCE_CMAP` 和 `ABUNDANCE_VMAX`。场景 ROI 和 RGB 拉伸仍从归档参数表读取，避免把显示参数与科学数据分离。

Fig. S1 的丰度与误差色图、`ERROR_VMAX` 位于脚本顶部。Fig. S4 的场景缩略图按归档坐标进行间隔采样恢复，不做插值或面积平均。

## 数据目录

- `SourceData/analysis_ledgers/`：逐场景、逐 patch、逐流及实测统计账本。
- `SourceData/figure_source_data/`：作图参数、端元光谱、真实丰度像元和显示指标。
- `SourceData/registered_containers/`：Fig. 2 两个全场景逐像元产品，以及 Fig. S4 的 20 景缩略像元产品。

完整包包含大文件，因此解压后需要足够磁盘空间。Fig. 2 会读取两个较大的 ZIP；处理时还需要相应内存。若只需修改统计图，可用 `--only` 跳过 Fig. 2。

逐图输入对应关系见 `图件_脚本_数据对应清单.csv`。输入数据保持归档内容，不在绘图时改写。

## 科学内容保护

微调样式时不应改变以下证据边界：

- Fig. 1 保留 **one forward pass**。
- Fig. 3 保留 q4 的参考联合通过数 `0/40` 和 Nontronite 负例。
- Fig. 3c 使用固定的 20 景 EMIT 开发队列，队列形成时依据了前期实验结果，结论限于该开发队列。
- 推扫场景账本 SD4 保留 30 景。PSNR 从高到低排序，同分时依次按 SAM 从低到高、场景编号排序，前 20 个名次定义探索性子集。队列标记见 `in_20_scene_group`。
- Fig. 5 保留 fixed 4-bit 的 `5/1000 > 2 dB` 尾部。
- Fig. 6 保留前向全部满足 8 ms，而 update-inclusive `5,120/5,120` 超过 8 ms。
- Fig. S1 保留两种空间尺度、实际显示通道 RMSE 和误差饱和信息。
- Fig. S5 保留有利、非显著和方向相反的全部配对效应。

这些脚本只负责作图，不重新运行压缩实验，不生成新的科学结果，也不改变稿件的验收状态。

## 验证范围

已完成：

- 十一个脚本的 Python 语法检查。
- 十一张图的端到端低分辨率试绘。
- PDF／PNG 双格式导出检查。
- 全图联系表视觉复核，并修正掩码、间隔采样、刻度和面板标签问题。
- 关键图面数值与归档账本交叉检查。
- 非覆盖行为检查。

验证输出和签准图件属于不同渲染实例；本包不宣称二者逐像素一致。正式替换稿件图件前，请再次检查所需 DPI、字体嵌入和 LaTeX 页面尺寸。
