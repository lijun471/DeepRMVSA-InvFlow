# Reproduction guide

The repository uses the archived results accompanying *Downlinking representations, not pixels: Analysis-ready onboard compression of hyperspectral Earth observations*. The figure scripts reproduce scientific content and display protocols. Fonts, rasterization and metadata can vary with the software environment. The numerical table exporter covers Tables S2–S13. The manuscript's configuration and abbreviation tables are typeset in LaTeX.

## Prepare the data

Obtain the matching archive from the corresponding authors and extract it. The data root is the directory containing `analysis_ledgers/`, `figure_source_data/` and `registered_containers/`. The archive's logical file count includes tables inside registered containers. The [checksum list](SOURCE_DATA_SHA256SUMS.txt) covers the 51 physical inputs expected at their archived paths. Leave the nested product ZIPs in place.

```text
SourceData/
  analysis_ledgers/        # Scene, patch, stream and deployment measurements
  figure_source_data/      # Spectra, pixels and archived display settings
  registered_containers/  # Full-scene products and thumbnail arrays
```

The [figure-to-source map](figure-sources.csv) points to the primary archived inputs. Supplementary Section S10 describes the inventory. The file `SourceData/SourceData_65项索引.csv` maps individual SD labels to locations and checksums. The checksums identify the archived snapshot used for this workflow.

## Run from the repository root

| Task | Command |
| --- | --- |
| Check inputs only | `python reproduce.py --data-root ./SourceData --check-only` |
| Figures plus numerical SI tables | `python reproduce.py --data-root ./SourceData --output-dir ./outputs --dpi 144` |
| All figures | `python reproduce.py --data-root ./SourceData --output-dir ./outputs_figures --target figures` |
| Fig. 5 only | `python reproduce.py --data-root ./SourceData --output-dir ./outputs_fig5 --target figures --only Fig5_RD_quantization --dpi 144` |
| Numerical SI tables only | `python reproduce.py --data-root ./SourceData --output-dir ./outputs_tables --target tables` |

Each run requires a new output directory outside the input tree. Figure PDF and PNG files go to the `figures/` subdirectory. Numerical tables go to `si_tables/`; for example, `Table_S7.csv` contains the rate–distortion operating points. Use `--dpi 144` for a quick raster preview or omit it to use each script's defaults. The repository's earlier `scripts/run_all.py`, `verify_source_data.py` and `reproduce_si_tables.py` entry points also work for existing commands.

## Read the outputs

- **Main figures.** Fig. 1 exports the supplied vector schematic from `assets/Fig1_method.pdf` and rasterizes the PNG with PyMuPDF. An editable redrawing with a different layout is available via `python scripts/Fig1_editable.py --output-dir outputs_editable --dpi 144`. Fig. 2 uses full-scene and ROI products from the archive. Fig. 3 uses synthetic ground truth, external L2B support and a same-data EMIT reference. Figs. 4–6 report scaling and bytes, rate–distortion and quantization, and hardware measurements respectively.
- **SI figures.** Figs. S1–S5 cover synthetic scaling, noise and receive checks, reference diagnostics, the native EMIT scene browser and paired ablations.
- **EMIT scene sets.** Fig. 2 uses the lower-median and lower-quartile R3 PSNR display scenes within the fixed development cohort. Fig. 3c is an agreement diagnostic within that cohort. SD4 separately records the 30 exploratory pushbroom scenes and identifies the 20 with the highest measured PSNR.
- **Rate–distortion.** HySpecNet-11k easy/hard labels follow the dataset's split terminology. Ledger files are used at their archived aggregation level. Paired gains, interval estimates and tail counts use the available paired records.

## Adjust figure layout

Shared type, colours, export resolution and label placement are defined in [`scripts/figure_style.py`](../scripts/figure_style.py). Each figure script controls its own axes, panels and display ranges. The spatial figure scripts read the archived RGB, ROI, abundance and spectral inputs directly. Fig. S4 preserves the thumbnail arrays' archived sampling. To review a layout change, rerender the corresponding figure to a fresh output directory.

## Troubleshooting

- A missing file or checksum mismatch usually means a different archive version or an incorrect `--data-root`. Point at the directory named `SourceData` inside the extracted archive and run `--check-only`.
- Fig. 2 reads two full-scene containers. If memory is limited, run another figure first with `--target figures --only …` and render Fig. 2 separately.
- If an output folder already exists, choose a fresh path for the new run.
