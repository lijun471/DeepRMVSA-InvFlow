# DeepRMVSA-InvFlow 编解码与图表复现

**Downlinking representations, not pixels: Analysis-ready onboard compression of hyperspectral Earth observations**

[English README](README.md) · [复现指南](docs/reproduction.md) · [引用信息](CITATION.cff)

仓库提供 IFC1 编码器与解码器、残差编解码、评估脚本和合成示例。先运行 `python verify_package.py` 检查代码包，再按[编解码示例](codec/README.md)测试 MATLAB 编解码、Python 独立接收、CPU 配对优化和残差重建。合成示例只检查程序功能，论文中的观测结果来自独立实验。

图表流程导出原稿图 1 的矢量示意图，使用归档数据重新绘制其余 10 幅图并复算数值表 S2–S13。配套数据另行提供，Zenodo 标识符为 `10.5281/zenodo.25146490`。DOI 注册前请通过作者提供的审稿渠道获取数据。

## 从哪里开始

| 位置 | 用途 |
| --- | --- |
| [`reproduce.py`](reproduce.py) | 一条命令校验数据、重绘图件和复算表格 |
| [`scripts/`](scripts/) | 单图脚本、统一绘图样式和批量入口 |
| [`tools/`](tools/) | 源数据校验与 SI 表格复算 |
| [`docs/`](docs/) | 复现范围、图件与数据对应表、数据校验清单 |
| [`examples/`](examples/) | 无需数据的示意图示例和使用源数据的单图示例 |

## 安装与快速检查

使用 Python 3.11 或更新版本。在仓库根目录安装依赖，再试画方法示意图。

```sh
python -m pip install -r requirements.txt
python scripts/Fig1_method.py --output-dir outputs_demo --dpi 144
```

## 复现正文和补充材料图表

解压与本版代码配套的 `DeepRMVSA_SourceData.zip`。将 `--data-root` 指向解压出的 **`SourceData` 文件夹**。如果它在别的位置，把示例中的路径改成实际位置。

```sh
python reproduce.py --data-root ./SourceData --output-dir ./outputs --dpi 144
```

脚本先按[源数据校验清单](docs/SOURCE_DATA_SHA256SUMS.txt)检查 51 个归档文件。图件以 PDF 和 PNG 输出至 `outputs/figures/`，12 张表以 CSV 输出至 `outputs/si_tables/`。每次运行指定一个新输出目录；单独复现某张图或只复算表格的命令见[复现指南](docs/reproduction.md)。

## 数据范围、引用与许可

每张图使用的数据可以在[图件与数据对应表](docs/figure-sources.csv)中查到。Fig. 3c 的结论对应依据前期结果形成的固定 20 景开发队列。SD4 探索账本记录全部 30 景推扫实验，其中 `in_20_scene_group` 标记 PSNR 排名前 20 的场景，同分依次按 SAM 升序和场景编号排序。Fig. 2 代表场景的展示规则另见复现指南。

使用代码时请参照 [`CITATION.cff`](CITATION.cff)，引用研究结果时请引用配套论文。[中英文代码许可](LICENSE.txt)允许经授权开展非商业研究和评审，商业使用与再分发须事先取得书面许可。获取受限源数据或申请其他代码使用权限，请联系通信作者 Jun Li 和 Xian Sun。源数据适用随附的数据条款。
