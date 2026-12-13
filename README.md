# Downlinking representations, not pixels: Analysis-ready onboard compression of hyperspectral Earth observations

This directory reproduces the displayed figures and numerical supplementary tables from the archived result files. The original training, codec, and board replay use separate experiment implementations and inputs.

Use Python 3.11 or later. Extract the matching Zenodo archive and substitute the location of its `SourceData` directory below. Run the commands from this code directory. Use a new output folder for each run.

```text
python -m pip install -r requirements.txt
python verify_source_data.py ../SourceData
python scripts/run_all.py --data-root ../SourceData --output-dir ./rendered --dpi 144
python reproduce_si_tables.py --data-root ../SourceData --output-dir ./si_tables
```

The figure command renders six main figures and five supplementary figures. The table command exports numerical Tables S2–S13. Table S1 is the configuration overview in the manuscript.

Fig. 3c reports agreement within a fixed 20-scene development cohort formed using prior experimental outcomes. The separate SD4 ledger records all 30 exploratory pushbroom scenes. Its `in_20_scene_group` column marks the 20 scenes with the highest measured PSNR. Ties use ascending SAM, then scene ID. Fig. 2 uses the lower-median and lower-quartile R3 PSNR ranks within the development cohort for display.

`SOURCE_DATA_SHA256SUMS.txt` identifies the exact data bundle. Historical paths in provenance records describe archived inputs and are not execution dependencies for this workflow.
