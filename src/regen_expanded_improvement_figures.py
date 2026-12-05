"""
Improvement figures for the run-B (18-case) cohort, added 2026-11-16. NO training, NO new experiment.

E2 (feature ablation): e2_fig_1/2/3 are drawn with the unchanged plotting code exp_feature_ablation.figures()
  from the saved, verified 18-case ablation tables
  outputs/expanded_cohort_feature_ablation/internal_data/{patient_metrics.csv, statistical_tests_vs_ALL.csv}
  (written by src/exp_feature_ablation_expanded.py on 2026-11-15; Holm over all 84 tests per metric as in run A).
E1 (inner-LOSO threshold selection T1/T2 for the baseline LR and RF): this experiment exists only for run A
  (13 patients, outputs/internal_data/experiments/threshold_selection/). There is no 18-case equivalent, so the
  five e1_* figures are NOT produced; a PENDING note is written instead (outdated 13-patient figures are never
  copied into the 18-case tree).

Output: outputs/expanded_cohort_baseline/results/figures/improvements/
  python src/regen_expanded_improvement_figures.py
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

import exp_feature_ablation as fa

ROOT = Path(__file__).resolve().parents[1]
ABL = ROOT / "outputs" / "expanded_cohort_feature_ablation" / "internal_data"
FIG = ROOT / "outputs" / "expanded_cohort_baseline" / "results" / "figures" / "improvements"
E1_FIGS = ["e1_fig1_sensitivity_vs_false_alarms.png", "e1_fig2_per_patient_change.png", "e1_fig3_confusion_T1.png",
           "e1_fig3_confusion_T2.png", "e1_fig4_selected_thresholds.png"]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    pt = pd.read_csv(ABL / "patient_metrics.csv")
    S = pd.read_csv(ABL / "statistical_tests_vs_ALL.csv")
    assert pt.patient_id.nunique() == 18, pt.patient_id.nunique()
    assert set(pt.group) == set(fa.GROUPS) | {"ALL"}
    assert len(S[S.metric == "roc_auc"]) == len(fa.GROUPS) * 12
    fa.fig_dir = lambda: FIG
    made = fa.figures(pt, S)
    (FIG / "E1_FIGURES_PENDING.md").write_text(
        "# E1 threshold-selection figures: PENDING for the 18-case cohort\n\n"
        "The figures " + ", ".join(f"`{f}`" for f in E1_FIGS) + " belong to experiment E1 (inner-LOSO threshold "
        "selection T1/T2 for the baseline LR and RF, `src/exp_threshold_selection.py`). E1 was run only on the "
        "13-patient run A (`outputs/internal_data/experiments/threshold_selection/`). No 18-case run of E1 exists, so "
        "these figures cannot be regenerated from saved data and are deliberately absent here. The 13-patient "
        "versions remain in `outputs/results/figures/improvements/` and must be labelled as 13-patient results.\n\n"
        "The 18-case improvement study (`outputs/expanded_cohort_improvements/`) contains thresholds only for the "
        "inner-selected random forest, a different model, so it is not a substitute.\n\n"
        "To produce them, E1 would have to be run on run B (LR/RF inner LOSO only, no final model retrained; "
        "about 8 min for 13 patients in run A). That requires explicit approval.\n", encoding="utf-8")
    meta = {"created": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"), "source": str(ABL.relative_to(ROOT)),
            "patients": int(pt.patient_id.nunique()), "figures": made, "e1_pending": E1_FIGS}
    (FIG / "figures_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
