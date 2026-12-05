"""
Independent consistency check of the run-B (18-case) reports and figures, added 2026-11-16. Read-only.

Recomputes from the saved predictions (outputs/expanded_cohort_baseline/internal_data/predictions/main__*.parquet,
feature group ALL) with plain sklearn/numpy, NOT with the reporting code, and compares with the text of every
report.md and with the figure files:
  * 18 report.md exist (AVG|CHANNEL_WISE / H05_5min|H15_15min|H30_30min / LR|RF|TCN);
  * patient list (18 ids) and "folds evaluated: 81" in the configuration section;
  * mean / SD of per-patient ROC-AUC (table line "| ROC-AUC | mean | SD | median |");
  * pooled confusion matrix TP/FP/TN/FN and epoch counts (y_pred == y_prob >= 0.5 asserted);
  * per-patient table rows: patient ids, test epochs, PREICTAL counts, ROC-AUC (3 decimals);
  * no run-A text ("13 patients", "55 per configuration", "165 fold models");
  * figures: 9 main + 3 E2 present, 300 dpi, newer than the newest prediction file; E1 pending note present.
Writes outputs/expanded_cohort_baseline/validation/report_figure_validation_20261116.{csv,json}; exit 1 on failure.
  python src/validate_expanded_outputs.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "outputs" / "expanded_cohort_baseline"
REPDIR = {"AVG": "AVG", "CW": "CHANNEL_WISE"}
HDIR = {5: "H05_5min", 15: "H15_15min", 30: "H30_30min"}
MAIN_FIGS = ["fig01_roc_auc_pr_auc.png", "fig02_precision_recall_f1.png", "fig03_balanced_accuracy_mcc.png",
             "fig04_seizure_sensitivity_vs_false_alarms.png", "fig05_confusion_matrices_AVG.png",
             "fig05_confusion_matrices_CHANNEL_WISE.png", "fig06_per_patient_seizure_sensitivity_fa.png",
             "fig07_per_patient_roc_auc_heatmap.png", "fig08_training_time_per_fold.png"]
E2_FIGS = ["e2_fig_1_delta_roc_auc.png", "e2_fig_2_delta_auc_pr_lift.png", "e2_fig_3_per_patient_delta_roc_auc.png"]
STALE = ["13 patients", "55 per configuration", "165 fold models", "summarised across the 13"]


def num(s):
    return int(s.replace(",", ""))


def main():
    files = sorted((B / "internal_data" / "predictions").glob("main__*.parquet"))
    P = pd.concat([pd.read_parquet(f, columns=["patient_id", "model", "representation", "feature_group", "horizon_min",
                                               "fold", "y_true", "y_prob", "y_pred"]) for f in files], ignore_index=True)
    P = P[P.feature_group == "ALL"]
    assert ((P.y_prob >= 0.5).astype(int) == P.y_pred).all()
    newest_pred = max(f.stat().st_mtime for f in files)
    rows = []

    def chk(cfg, name, ok, detail=""):
        rows.append({"item": cfg, "check": name, "pass": bool(ok), "detail": detail})

    for (m, r, H), g in P.groupby(["model", "representation", "horizon_min"]):
        cfg = f"{REPDIR[r]}/{HDIR[H]}/{m}"
        f = B / REPDIR[r] / HDIR[H] / m / "report.md"
        chk(cfg, "report exists", f.exists())
        if not f.exists():
            continue
        t = f.read_text(encoding="utf-8")
        pats = sorted(g.patient_id.unique())
        mp = re.search(r"patients evaluated \((\d+)\): (.+)", t)
        chk(cfg, "patient list", mp and int(mp.group(1)) == 18 and [s.strip() for s in mp.group(2).split(",")] == pats,
            mp.group(0)[:60] if mp else "missing")
        nf = int(g.groupby("patient_id").fold.nunique().sum())
        mf = re.search(r"folds evaluated: (\d+)", t)
        chk(cfg, "folds = 81", nf == 81 and mf and int(mf.group(1)) == nf, f"data {nf}, report {mf.group(1) if mf else None}")
        auc = g.groupby("patient_id").apply(lambda q: roc_auc_score(q.y_true, q.y_prob))
        ma = re.search(r"^\| ROC-AUC \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", t, re.M)
        chk(cfg, "mean/SD ROC-AUC", ma and abs(float(ma.group(1)) - auc.mean()) < 5e-4 and abs(float(ma.group(2)) - auc.std()) < 5e-4,
            f"data {auc.mean():.4f}/{auc.std():.4f}, report {ma.groups() if ma else None}")
        y, p = g.y_true.to_numpy(), g.y_pred.to_numpy()
        cm = dict(TP=int(((y == 1) & (p == 1)).sum()), FP=int(((y == 0) & (p == 1)).sum()),
                  TN=int(((y == 0) & (p == 0)).sum()), FN=int(((y == 1) & (p == 0)).sum()))
        mc = re.search(r"Pooled confusion matrix: TP ([\d,]+), FP ([\d,]+), TN ([\d,]+), FN ([\d,]+) \(([\d,]+) test epochs, ([\d,]+) PREICTAL\)", t)
        rep = dict(zip(["TP", "FP", "TN", "FN", "n", "pos"], map(num, mc.groups()))) if mc else {}
        chk(cfg, "pooled confusion", mc and all(rep[k] == cm[k] for k in cm) and rep["n"] == len(g) and rep["pos"] == int(y.sum()),
            f"data {cm} n={len(g)} pos={int(y.sum())}")
        tab = re.findall(r"^\| (chb\d+) \| (\d+) \| (\d+) \| ([\d.]+) \|", t, re.M)
        cnt = g.groupby("patient_id").agg(n=("y_true", "size"), pos=("y_true", "sum"))
        ok = [x[0] for x in tab] == pats and all(int(n) == cnt.loc[pid, "n"] and int(pos) == cnt.loc[pid, "pos"]
                                                  and abs(float(a) - auc[pid]) < 5e-4 for pid, n, pos, a in tab)
        chk(cfg, "per-patient table", ok, f"{len(tab)} rows")
        stale = [s for s in STALE if s in t]
        chk(cfg, "no run-A text", not stale, ";".join(stale))
    fc = (B / "FINAL_COMPARISON.md").read_text(encoding="utf-8")
    chk("FINAL_COMPARISON.md", "no run-A text", not [s for s in STALE if s in fc])
    chk("FINAL_COMPARISON.md", "81 folds stated", "81 per configuration" in fc)
    for d, names in ((B / "results" / "figures", MAIN_FIGS), (B / "results" / "figures" / "improvements", E2_FIGS)):
        for n in names:
            f = d / n
            ok = f.exists()
            dpi = Image.open(f).info.get("dpi", (0, 0))[0] if ok else 0
            chk(f"figure {n}", "exists, 300 dpi, newer than predictions",
                ok and round(dpi) == 300 and f.stat().st_mtime > newest_pred, f"dpi {dpi:.0f}" if ok else "missing")
    chk("figure e1_* (5)", "pending note present (no 18-case E1 data)",
        (B / "results" / "figures" / "improvements" / "E1_FIGURES_PENDING.md").exists())
    R = pd.DataFrame(rows)
    out = B / "validation" / "report_figure_validation_20261116"
    R.to_csv(out.with_suffix(".csv"), index=False)
    s = {"checks": len(R), "passed": int(R["pass"].sum()), "failed": R.loc[~R["pass"], ["item", "check", "detail"]].to_dict("records")}
    out.with_suffix(".json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))
    sys.exit(0 if not s["failed"] else 1)


if __name__ == "__main__":
    main()
