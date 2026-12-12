# Lineage-Aware Anomaly Detection on Active Metadata Graphs (TAIMMA 2027, Paper 236)

Code and results for the camera-ready paper by T. K. T. Pham and L. D. Nguyen.

## Contents

| Path | What it is |
|:---|:---|
| `extract_real_profiles.py` | Computes the six profiling features of the eight UCI Online Retail attributes in 500 chronological windows and writes `real_profiles.npy` |
| `real_profiles.npy` | Output of the script above (500 × 8 × 6) |
| `run_experiment_v2.py` | Base benchmark: tuning grid (`tune`), attenuation sweep, first lineage study, first scaling study |
| `run_experiment_v2_camready.py` | Camera-ready stages: `granular`, `stochastic`, `lineage`, `scale`, `all` |
| `results_v2/` | JSON outputs of the base benchmark, including `tune.json` (the hyperparameters used everywhere) |
| `results_camready/` | JSON outputs of the camera-ready stages and `camready_summary_tables.md` |
| `results_camready_extra/` | All eight detectors at α = 0 and α = 0.5 (30 seeds), `summary_all_settings.csv` and `paired_tests_holm.csv` |

## Data

UCI Online Retail, ID 352 (Chen, Sain and Guo, 2012): https://archive.ics.uci.edu/dataset/352/online+retail. Place `Online_Retail.csv` or `Online Retail.xlsx` in this folder before running `extract_real_profiles.py`. The released `real_profiles.npy` lets you skip that step.

## Reproduce

```
pip install numpy pandas scipy scikit-learn autograd openpyxl
python extract_real_profiles.py            # optional, writes real_profiles.npy
python run_experiment_v2.py tune           # optional, results_v2/tune.json is included
python run_experiment_v2_camready.py all   # Tables 2 to 5 (about 12 hours on a 4-core laptop, mostly the scale stage)
```

To regenerate the α = 0 and α = 0.5 rows used in Figure 2, call `run_benchmark_setting(real, cfg, simulator="deterministic", att=a, seeds=30, detailed=True)` from `run_experiment_v2_camready.py` with `a` set to 0.0 and 0.5.

Seeds 0 to 29 are fixed. Within each seed, every detector runs on the same generated realization.

## Mapping to the paper

| Paper item | Source |
|:---|:---|
| Table 2 | `results_camready/granular.json` |
| Table 3 | `results_camready/stochastic.json` |
| Table 4 | `results_camready/lineage.json` |
| Table 5 | `results_camready/scale.json` |
| Figure 2 | `results_camready/granular.json` and `results_camready_extra/det_att_*.json` |
| p-values | `results_camready_extra/paired_tests_holm.csv` |

## Licence

Add a licence of your choice (for example MIT for the code and CC BY 4.0 for the results) before publishing.
