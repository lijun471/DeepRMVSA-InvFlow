# Examples

Run from the repository root after installing `requirements.txt`.

## Codec checks

See the [codec examples](../codec/README.md) for the MATLAB and Python commands.

## Method schematic

```sh
python scripts/Fig1_method.py --output-dir outputs_demo --dpi 144
```

This example uses the manuscript vector source and exports `Fig1_method.pdf` and `Fig1_method.png`.

## Rate–distortion and quantization figure

```sh
python reproduce.py --data-root ./SourceData --target figures --only Fig5_RD_quantization --output-dir outputs_fig5 --dpi 144
```

With the archive described in the [reproduction guide](../docs/reproduction.md), this exports the Fig. 5 PDF and PNG under `outputs_fig5/figures/`. Use fresh output paths to repeat an example.
