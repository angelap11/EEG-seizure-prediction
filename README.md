# EEG seizure forecasting (CHB-MIT) — project layout

Reorganized 2026-11-01. No scientific logic, data or historical output was changed or moved.

```
main.py                 PyCharm entry point -> src/run_thesis_experiments.py (prepare | models | report | paths)
src/                    pipeline code (flat: the modules import each other by name)
  chbmit_pipeline.py      EDF loading, filtering, 30-s epochs, 14 features x 18 channels, checkpoints
  thesis_pipeline.py      labeling (H05/H15/H30), split units, LOSO folds, leakage checks, metrics
  run_thesis_experiments.py  final runner: prepare / models (LR, RF, TCN; AVG, CW) / report; output paths
  thesis_report.py        metrics, statistics, confusion matrices, figures -> outputs/internal_data/
  final_reports.py        readable report.md per representation/horizon/model + FINAL_COMPARISON.md
  run_first_experiment.py first focused LR experiment (AVG vs CW, one horizon)
  resource_benchmark.py   latency/memory/channel-subset benchmark (historical K-fold run)
  resource_report.py      tables/figures for resource_benchmark.py
tests/                  plain-assert tests: python tests/test_<name>.py
notebooks/              historical notebooks (already executed), grouped by stage; see notebooks/README.md
docs/                   DIPLOMSKA_REPORT.txt (historical), audits, THESIS_MODEL_TRAINING_METHODOLOGY.md
data/raw/               raw CHB-MIT (never modified)
outputs/                results (see below)
WORK_PROGRESS.md, summary.txt, CLAUDE_RESEARCH_LOG.md, research_log_archive/
                        research/progress logs; stay in the root because the Claude hooks read them there
```

## Where results go

| what | where |
|---|---|
| machine-readable results of future runs (cache, predictions, CSV, JSON, figures, run log) | `outputs/internal_data/` |
| readable report per model | `outputs/<AVG\|CHANNEL_WISE>/H<HH>_<H>min/<LR\|RF\|TCN>/report.md` |
| overall comparison (only once real results exist) | `outputs/FINAL_COMPARISON.md` |
| historical, read-only: capped K-fold run | `outputs/final_thesis_experiments/` |
| historical, read-only: preliminary LOSO prepare + smoke run | `outputs/loso_experiments/` |
| historical: corpus checkpoints, notebook-era outputs | `outputs/chbmit_multipatient_v1/`, `outputs/*.parquet/csv`, `outputs/modeling/` |

### Completed LOSO runs (status 2026-11-12, see `outputs/RESULTS_PROVENANCE.md`)

| run | cohort | results (machine-readable / reports) |
|---|---|---|
| 2026-11-01, tag `main` (Run A, legacy) | 13 patients, 55 folds per horizon | `outputs/internal_data/` / `outputs/legacy_run_A_13_cases/` (archived 2026-11-23; the top-level `outputs/AVG`, `outputs/CHANNEL_WISE`, `outputs/FINAL_COMPARISON.md` are now pointers to Run B) |
| **2026-11-07, tag `main` (Run B, FINAL thesis results)** | 18 cases (17 subjects), 81 folds per horizon | `outputs/expanded_cohort_baseline/internal_data/` (+ `final_metrics/`) / `outputs/expanded_cohort_baseline/{AVG,CHANNEL_WISE,FINAL_COMPARISON.md,DETAILED_METRICS_COMPARISON.md}` |

Both runs use identical code, models and settings; the 2026-11-07 run sets `EEG_RESULTS_ROOT=outputs/expanded_cohort_baseline`
and `EEG_TIMELINE_FALLBACK=edf_header`. Since 2026-11-23 the final thesis uses only Run B; all metrics are recomputed from its saved predictions by `python src/final_metrics_runb.py` (no retraining).
Model-training methodology: `docs/THESIS_MODEL_TRAINING_METHODOLOGY.md`.

## Running (from the project root)

```
python main.py                       # prints the resolved output folders, runs nothing
python main.py prepare               # labels + LOSO folds into outputs/internal_data
python main.py models --models LR,RF,TCN --reps AVG,CW
python main.py report                # internal_data tables + the 18 report.md files
python tests/test_thesis_pipeline.py
```
