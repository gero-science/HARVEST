# Reproducing the manuscript figures and tables

This directory contains the scripts that produce every data figure, table and
Source Data file in

> *HARVEST unlocks dark bioactivity data from pharmaceutical patents using
> agentic AI* (Nature Biotechnology, 2026).

Run all commands from the repository root.

## Setup

```bash
git lfs pull                      # fetches the input data listed below
pip install -r requirements.txt
pip install openpyxl              # only needed for the Source Data export
```

## Input data

| File | What it is |
|---|---|
| `data/HARVEST_202608.parquet` | The HARVEST dataset (about 3 million activity records). |
| `data/full_bdb_chembl_fix.parquet` | The processed BindingDB release (September 2025) used for all comparisons. |
| `curated_data/manual_reference.csv` | The manually curated reference set (Fig. 3f, Supplementary Fig. 1). |
| `curated_data/patent_mapping.csv` | BindingDB patent number to USPTO application number. |
| `curated_data/target_info_chembl.csv.gz` | ChEMBL v35 target classification. |
| `data/agent5_ablation/agent5_resolver_targets.csv` | Agent 5 model ablation (Supplementary Fig. 2): for each model, patent and extracted protein-target name, the number of activity records and the UniProt entries the model resolved it to. |

The archived copies with DOIs are on Zenodo (see the Data and Code availability
statements in the paper). The Git LFS copies here are for convenience.

Every script uses these paths by default. Pass `--help` to any script to see
how to point it to other files.

## Figure and table map

| Paper item | Command | Output |
|---|---|---|
| Fig. 1 | `python manuscript/plot_harvest_stats.py --output manuscript/figs/Fig1.pdf` | `Fig1.pdf` |
| Fig. 2 | `python manuscript/plot_split_stats.py --output manuscript/figs/Fig2.pdf` | `Fig2.pdf` |
| Supplementary Table 1 | written by the Fig. 2 command | `l2_harvest_only_summary.csv` and `.tex`, next to `Fig2.pdf` |
| Fig. 3 | `python manuscript/plot_fidelity.py --output manuscript/figs` | `fig_quality.pdf`, `fig_quality_f_summary.csv`, `manuscript/per_patent_fidelity.csv` |
| Supplementary Fig. 1 | written by the Fig. 3 command | `fig_fidelity_supp.pdf` |
| Supplementary Fig. 2 | `python manuscript/plot_agent5_ablation.py --output manuscript/figs/SuppFig2.pdf` | `SuppFig2.pdf` and `SuppFig2.png` |
| Table 1 | `python manuscript/cross_validation.py --bdb data/full_bdb_chembl_fix.parquet` | printed report and LaTeX table |
| Fig. 4 | none | Hand-drawn schematic of the pipeline; contains no data. |
| Table 2 | none | Comparison with published systems, compiled from the literature. |

<!-- TODO before release: say how Supplementary Table 2 (no-CDX cross-validation)
and Supplementary Tables 3–5 (manual case studies) were produced. -->

Change `.pdf` to `.png` in any `--output` path to get a raster image instead.

### Notes

- **Fig. 1** loads the whole HARVEST table into memory.
- **Fig. 2f** (activity-cliff pairs) is slow on the first run. It caches its
  per-assay scores in `manuscript/cliff_scores_cache.npz` and reuses them while
  the input files are unchanged.
- **Fig. 3a–c** use a fixed random sample of BindingDB (seed 42), so repeated
  runs give identical results.
- **Fig. 3f** values, as reported in the paper (weighted per-patent mean,
  recall / precision): compound 0.74 / 0.87, target 0.94 / 0.89,
  compound + target 0.69 / 0.84, compound + target + value 0.65 / 0.80.
- **Supplementary Fig. 2** scores the saved resolver outputs; no model is
  rerun. It scores the patents as Fig. 3f does: 102 patents for recall (in the
  HARVEST release, with a UniProt target); for precision, the one patent with no
  UniProt target counts as 0 for models that assigned a target.

## Source Data

`export_source_data.py` reruns the figure scripts unchanged and records every
value each panel draws. It writes one Excel file per figure, with one sheet per
panel, so the files always match the figures.

```bash
python manuscript/export_source_data.py --figure 1 --out-dir source_data --scratch /tmp/harvest_figs
python manuscript/export_source_data.py --figure 2 --out-dir source_data --scratch /tmp/harvest_figs
python manuscript/export_source_data.py --figure 3 --out-dir source_data --scratch /tmp/harvest_figs
python manuscript/export_source_data.py --figure S2 --out-dir source_data --scratch /tmp/harvest_figs
```

| Command | Writes |
|---|---|
| `--figure 1` | `Source_Data_Fig1.xlsx` |
| `--figure 2` | `Source_Data_Fig2.xlsx` |
| `--figure 3` | `Source_Data_Fig3.xlsx` and `Supplementary_Data_1.xlsx` (Supplementary Fig. 1) |
| `--figure S2` | `Supplementary_Data_2.xlsx` (Supplementary Fig. 2) |

The figures re-rendered during the export go to the `--scratch` directory, so
nothing in `manuscript/` is overwritten.

## Other scripts

- `annotate_protein_stats.py`: adds ChEMBL and UniProt annotation to the
  per-protein statistics. It queries the UniProt REST API and caches the
  results.
- `plot_compound_l1_distribution.py`: compound counts per ChEMBL L1 class
  (diverging bar chart, BindingDB vs HARVEST).
