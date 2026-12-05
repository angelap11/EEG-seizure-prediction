"""
Model and horizon comparison of the run-B (18-case) baseline for thesis Section 6.4, added 2026-11-15.
Read-only analysis: NO training. Per-case ROC-AUC is recomputed from the saved out-of-fold predictions
(outputs/expanded_cohort_baseline/internal_data/predictions/main__*.parquet, feature group ALL) and
cross-checked against the run-B audit table (audit/patient_metrics.csv).

Multiple-testing families (fixed here, before any p-value is inspected):
  F1 model family  : ROC-AUC, 3 model pairs (LR-RF, LR-TCN, RF-TCN) x 2 representations x 3 horizons = 18 tests, Holm.
  F2 horizon family: ROC-AUC, 3 horizon pairs (5-15, 5-30, 15-30) x 3 models x 2 representations = 18 tests, Holm.
  Each family is corrected separately and again separately in the sensitivity cohort without chb21 (n = 17).
  Secondary (descriptive, own Holm over 18 per family): PR-AUC lift (AP / prevalence) for the horizon family,
  because absolute AP depends on the horizon-specific prevalence.
Test: scipy.stats.wilcoxon (two-sided, zero_method="wilcox", default method), paired by case.

Output (new folder, nothing else written): outputs/expanded_cohort_model_horizon_comparison/
  python src/exp_model_horizon_comparison.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs" / "expanded_cohort_baseline" / "internal_data"
OUT = ROOT / "outputs" / "expanded_cohort_model_horizon_comparison"
MODELS, REPS, HS = ["LR", "RF", "TCN"], ["AVG", "CW"], [5, 15, 30]
DROP = "chb21"


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m:
        idx = np.argsort(p[ok])
        adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
        tmp = np.empty(m)
        tmp[idx] = adj
        out[ok] = tmp
    return out


def sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def per_case() -> pd.DataFrame:
    files = sorted((BASE / "predictions").glob("main__*.parquet"))
    P = pd.concat([pd.read_parquet(f, columns=["patient_id", "model", "representation", "feature_group", "horizon_min",
                                               "recording_id", "epoch_idx", "fold", "y_true", "y_prob"]) for f in files],
                  ignore_index=True)
    P = P[P.feature_group == "ALL"]
    assert not P.duplicated(["patient_id", "model", "representation", "horizon_min", "recording_id", "epoch_idx"]).any()
    rows = []
    for (pid, m, r, H), g in P.groupby(["patient_id", "model", "representation", "horizon_min"]):
        prev = g.y_true.mean()
        ap = average_precision_score(g.y_true, g.y_prob)
        rows.append({"patient_id": pid, "model": m, "representation": r, "horizon_min": H, "n": len(g),
                     "n_pos": int(g.y_true.sum()), "n_folds": g.fold.nunique(),
                     "roc_auc": roc_auc_score(g.y_true, g.y_prob), "auc_pr": ap, "auc_pr_lift": ap / prev})
    return pd.DataFrame(rows), P


def test(a: pd.Series, b: pd.Series) -> dict:
    j = a.dropna().index.intersection(b.dropna().index)
    d = (a[j] - b[j]).to_numpy()
    nz = d[d != 0]
    p = W = rrb = np.nan
    if len(nz):
        res = wilcoxon(a[j], b[j], zero_method="wilcox")
        p, W = float(res.pvalue), float(res.statistic)
        rk = rankdata(np.abs(nz))
        rrb = float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum())
    return {"n": len(j), "mean_A": a[j].mean(), "mean_B": b[j].mean(), "mean_diff_A_minus_B": d.mean(),
            "median_diff": float(np.median(d)), "n_A_better": int((d > 0).sum()), "n_B_better": int((d < 0).sum()),
            "n_ties": int((d == 0).sum()), "wilcoxon_W": W, "p_wilcoxon": p, "rank_biserial": rrb}


def families(pc: pd.DataFrame, cohort: str) -> pd.DataFrame:
    rows = []
    idx = pc.set_index(["model", "representation", "horizon_min", "patient_id"])
    for metric in ["roc_auc", "auc_pr_lift"]:
        for r in REPS:
            for H in HS:
                for a, b in combinations(MODELS, 2):
                    rows.append({"family": "F1_model", "metric": metric, "representation": r, "horizon_min": H,
                                 "model": "", "A": a, "B": b, **test(idx.loc[(a, r, H)][metric], idx.loc[(b, r, H)][metric])})
        for m in MODELS:
            for r in REPS:
                for h1, h2 in combinations(HS, 2):
                    rows.append({"family": "F2_horizon", "metric": metric, "representation": r, "horizon_min": "",
                                 "model": m, "A": f"H{h1}", "B": f"H{h2}",
                                 **test(idx.loc[(m, r, h1)][metric], idx.loc[(m, r, h2)][metric])})
    S = pd.DataFrame(rows)
    S["cohort"] = cohort
    S["p_holm18"] = np.nan
    for _, ix in S.groupby(["family", "metric"]).groups.items():
        S.loc[ix, "p_holm18"] = holm(S.loc[ix, "p_wilcoxon"])
    S["role"] = np.where(S.metric == "roc_auc", "primary", "secondary")
    return S


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pred_files = sorted((BASE / "predictions").glob("main__*.parquet"))
    before = {f.name: sha(f) for f in pred_files}
    pc, P = per_case()
    # cross-check with the run-B audit table
    aud = pd.read_csv(BASE / "audit" / "patient_metrics.csv")
    m = pc.merge(aud, on=["patient_id", "model", "representation", "horizon_min"], suffixes=("", "_audit"))
    chk = {"n_rows": len(pc), "n_matched_audit": len(m),
           "max_abs_diff_roc_auc_vs_audit": float((m.roc_auc - m.roc_auc_audit).abs().max()),
           "max_abs_diff_auc_pr_vs_audit": float((m.auc_pr - m.auc_pr_audit).abs().max())}
    # matched test sets: same epochs and labels for every model/representation within a (case, horizon)
    keys = P.groupby(["patient_id", "horizon_min", "model", "representation"]).apply(
        lambda g: hashlib.sha256(pd.util.hash_pandas_object(g.sort_values(["recording_id", "epoch_idx"])[["recording_id", "epoch_idx", "y_true", "fold"]], index=False).values.tobytes()).hexdigest())
    chk["identical_test_sets_across_models_and_reps"] = bool(keys.groupby(level=[0, 1]).nunique().eq(1).all())
    chk["cases"] = int(pc.patient_id.nunique())
    chk["folds_per_horizon"] = pc[(pc.model == "LR") & (pc.representation == "AVG")].groupby("horizon_min").n_folds.sum().to_dict()
    S = pd.concat([families(pc, "18 cases"), families(pc[pc.patient_id != DROP], "17 subjects (without chb21)")], ignore_index=True)
    summ = pc.groupby(["model", "representation", "horizon_min"]).agg(
        n=("roc_auc", "size"), roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
        roc_auc_median=("roc_auc", "median"), n_below_0_5=("roc_auc", lambda x: int((x < 0.5).sum())),
        auc_pr_lift_mean=("auc_pr_lift", "mean"), auc_pr_lift_sd=("auc_pr_lift", "std"),
        n_pos_total=("n_pos", "sum"), n_total=("n", "sum")).reset_index()
    pc.to_csv(OUT / "per_case_auc.csv", index=False)
    summ.to_csv(OUT / "summary_by_model_rep_horizon.csv", index=False)
    S.to_csv(OUT / "paired_tests.csv", index=False)
    after = {f.name: sha(f) for f in pred_files}
    chk["baseline_prediction_files_unchanged"] = before == after
    chk["created"] = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    (OUT / "meta.json").write_text(json.dumps(chk, indent=1, default=str), encoding="utf-8")
    print(json.dumps(chk, indent=1, default=str))


if __name__ == "__main__":
    main()
