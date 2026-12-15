# Downlinking representations, not pixels

**Analysis-ready onboard compression of hyperspectral Earth observations**

[中文说明](README.zh-CN.md) · [Reproduction guide](docs/reproduction.md) · [Citation](CITATION.cff)

DeepRMVSA-InvFlow provides the IFC1 encoder and decoder, evaluation scripts, a residual codec and runnable examples. The figure and table workflow reads archived outputs. Run the separate codec examples to test encoding and decoding without downloading the archived dataset.

## Start here

Run `python verify_package.py` to verify the checked-out files. For a complete round trip, follow the [codec examples](codec/README.md). They include MATLAB encoding, an independent Python receiver, two CPU optimization runs and an IFR2 residual check. The synthetic examples test the software. They do not reproduce the numerical claims from the observational campaigns.

The [reproduction guide](docs/reproduction.md) explains how to render the original Fig. 1 schematic, regenerate the other ten figures and recompute numerical Tables S2–S13 from Source Data. The full data archive is distributed separately under its own terms. The assigned Zenodo identifier is `10.5281/zenodo.25146490`. Before registration, use the review access supplied by the authors.

## Repository structure

| Path | Contents |
| --- | --- |
| [codec/](codec/README.md) | IFC1, residual coding, synthetic tests and receiver checks |
| [`reproduce.py`](reproduce.py) | Verify the input archive and run the figure and table workflow |
| [`scripts/`](scripts/) | Individual figure scripts, shared styling and the figure runner |
| [`tools/`](tools/) | Source Data verification and SI table calculations |
| [`docs/`](docs/) | Reproduction guide, figure-to-source map and checksums |
| [`examples/`](examples/) | A schematic example and a data-backed figure example |

## Installation

Use Python 3.11 or newer. From the repository root, install the dependencies in your active environment.

```sh
python -m pip install -r requirements.txt
```

## Quick start

Export the supplied vector method schematic with no observational data. The command writes `Fig1_method.pdf` and `Fig1_method.png` to `outputs_demo`.

```sh
python scripts/Fig1_method.py --output-dir outputs_demo --dpi 144
```

## Reproduce the manuscript figures and SI tables

Extract the matching `DeepRMVSA_SourceData.zip` archive. Point `--data-root` at the extracted **`SourceData` directory**. Adjust the path below to match your extraction location.

```sh
python reproduce.py --data-root ./SourceData --output-dir ./outputs --dpi 144
```

The command verifies the 51 archived files in the [input checksum list](docs/SOURCE_DATA_SHA256SUMS.txt), then exports 11 PDF/PNG figure pairs under `outputs/figures/` and 12 CSV tables under `outputs/si_tables/`. Use a fresh output directory on each run. See the [reproduction guide](docs/reproduction.md) for verification-only, individual figure and tables-only commands.

## Data sources and interpretation

The corresponding authors provide the matching archive for review. The [figure-to-source map](docs/figure-sources.csv) identifies the inputs used by each script. The EMIT agreement panel in Fig. 3c uses the fixed 20-scene development cohort formed using prior outcomes. The SD4 ledger records all 30 exploratory pushbroom scenes, with `in_20_scene_group` marking the 20 highest measured PSNRs and ties broken by ascending SAM, then scene ID. The guide describes the different selection rule for Fig. 2's display scenes.

## Citation, access and licensing

Use [`CITATION.cff`](CITATION.cff) to cite the reproduction code. For the research results, cite the accompanying manuscript. The [research code license](LICENSE.txt) permits authorized non-commercial research and review. Commercial use and redistribution require prior written permission. For controlled archive access or additional code permissions, contact the corresponding authors, Jun Li and Xian Sun. The accompanying Source Data has separate terms.
