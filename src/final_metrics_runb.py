"""
Final Run B metrics (added 2026-11-23). NO training, NO tuning, NO change to labels, folds, threshold or
alarm protocol: every number is recomputed from the saved out-of-fold predictions of the expanded-cohort
LOSO run ("Run B", 2026-11-07, tag `main`, results root outputs/expanded_cohort_baseline).

    python src/final_metrics_runb.py            # recompute, validate, write tables + report sections
    python src/final_metrics_runb.py --check    # recompute and validate only (writes nothing)

Inputs (read only)
  outputs/expanded_cohort_baseline/internal_data/predictions/main__<case>__<AVG|CW>__ALL__LR-RF-TCN.parquet
  .../internal_data/{experiment_config.json, dataset_summary.csv, seizure_inventory.csv,
                     split_manifest.csv, prediction_coverage_check.csv, cache/<case>_epochs.parquet,
                     audit/patient_metrics.csv, audit/pooled_metrics.csv, audit/statistical_tests_full.csv}
  outputs/expanded_cohort_baseline/inclusion_manifest.csv   (subject identity: chb21 = chb01 = S01)

Outputs
  outputs/expanded_cohort_baseline/internal_data/final_metrics/*.csv, provenance.json, validation.json
  a "Final Run B metrics" section in each of the 18 Run B report.md files (replaced, never duplicated)
  outputs/expanded_cohort_baseline/DETAILED_METRICS_COMPARISON.md

Definitions
  * Case level: metric of one case (CHB-MIT case id) over all of its out-of-fold test epochs.
    Summaries (mean, SD, median, IQR) weigh every case equally and use only cases where the metric is
    defined (n reported). 18 cases = 17 subjects (chb21 is chb01 recorded 1.5 years later); a 17-subject
    sensitivity (chb21 dropped) is reported for the headline metrics.
  * Pooled: counts summed over all test epochs of all cases, then the metric is computed once.
    Pooled ROC-AUC / AP concatenate scores of independently trained case-specific models and are
    SUPPLEMENTARY only (scores of different models are not on a common scale).
  * Undefined metrics are NaN with an explicit reason (column `undefined`); never replaced by 0, with
    ONE documented convention inherited from the thesis pipeline (thesis_pipeline.epoch_metrics):
    F1(PREICTAL) = 0 when a case has PREICTAL epochs but no positive predictions (recall = 0); the
    number of such cases is reported (`f1_zero_by_convention`). MCC is NaN when a confusion-matrix
    marginal is 0.
  * Seizure level: unchanged thesis_pipeline.seizure_metrics (alarm = epoch probability >= 0.5, SPH 0,
    SOP = H; seizure detected if >= 1 of its PREICTAL test epochs raises an alarm; false alarms = alarm
    onsets on INTERICTAL epochs with an H-minute refractory along contiguous recordings, gap <= 60 s,
    same fold; chance = mean over seizures of 1 - (1 - p)^n_preictal_epochs, p = case alarm rate).
  * Early warning: time to onset of a PREICTAL epoch = onset - epoch end (the prediction of an epoch is
    available at its end). Lead time of a detected seizure = time to onset of its EARLIEST alarmed
    PREICTAL epoch (first qualifying alarm under the existing protocol). Bounded by H by construction.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_pipeline as tp  # noqa: E402

ROOT = tp.PROJECT_ROOT / "outputs" / "expanded_cohort_baseline"
OUT = ROOT / "internal_data"
FM = OUT / "final_metrics"
REPORT_DIRS = {"AVG": "AVG", "CW": "CHANNEL_WISE"}
MODELS, REPS, HS = ["LR", "RF", "TCN"], ["AVG", "CW"], list(tp.HORIZONS)
KEYS = ["model", "representation", "horizon_min"]
MARKER = "<!-- final Run B metrics section (src/final_metrics_runb.py) -->"
RUN_ID = "Run B (expanded cohort, LOSO run of 2026-11-07, tag main, results root outputs/expanded_cohort_baseline)"
THR = 0.5

CLF = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "fpr", "f1", "macro_f1", "mcc",
       "roc_auc", "auc_pr", "prevalence", "auc_pr_lift"]
SZ = ["seizure_sensitivity", "seizure_sensitivity_complete", "seizure_sensitivity_incomplete", "chance_sensitivity",
      "sens_minus_chance", "fa_per_hour", "time_in_warning_interictal"]
LAB = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "precision": "Precision (PREICTAL)",
       "recall": "Recall / sensitivity (PREICTAL)", "specificity": "Specificity (INTERICTAL)",
       "fpr": "False positive rate", "f1": "F1 (PREICTAL)", "macro_f1": "Macro-F1", "mcc": "MCC",
       "roc_auc": "ROC-AUC", "auc_pr": "PR-AUC (average precision)", "prevalence": "PR-AUC chance level (PREICTAL prevalence)",
       "auc_pr_lift": "PR-AUC lift (AP / prevalence)", "seizure_sensitivity": "Seizure sensitivity (all eligible)",
       "seizure_sensitivity_complete": "Seizure sensitivity, fully observed preictal window",
       "seizure_sensitivity_incomplete": "Seizure sensitivity, incomplete preictal window",
       "chance_sensitivity": "Chance seizure sensitivity (random alarms, same rate)",
       "sens_minus_chance": "Seizure sensitivity minus chance", "fa_per_hour": "False alarms per INTERICTAL hour",
       "time_in_warning_interictal": "Time in warning (INTERICTAL)"}
BINS = {15: [(0, 5), (5, 15)], 30: [(0, 5), (5, 15), (15, 30)], 5: [(0, 5)]}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def fmt(x, nd=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "n/a" if not np.isfinite(x) else f"{x:.{nd}f}"


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(tp.PROJECT_ROOT.resolve()).as_posix()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def report_path(r, H, m) -> Path:
    return ROOT / REPORT_DIRS[r] / f"H{H:02d}_{H}min" / m / "report.md"


# ---------------------------------------------------------------------------
# loading and coverage
# ---------------------------------------------------------------------------
def load_predictions():
    files = sorted((OUT / "predictions").glob("main__*__ALL__LR-RF-TCN.parquet"))
    P = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return P[P.feature_group == "ALL"].copy(), files


def cohort():
    ds = pd.read_csv(OUT / "dataset_summary.csv")
    inc = pd.read_csv(ROOT / "inclusion_manifest.csv")
    incl = ds[ds.status == "included"].merge(inc[["patient_id", "subject_id"]], on="patient_id", how="left")
    inv = pd.read_csv(OUT / "seizure_inventory.csv")
    inv = inv[inv.patient_id.isin(incl.patient_id)]
    return incl, inv


def coverage(P, incl):
    """Per configuration: cases, folds, epochs; duplicates / missing vs the cached labeled epochs."""
    lab = {}
    for pid in incl.patient_id:
        c = pd.read_parquet(OUT / "cache" / f"{pid}_epochs.parquet",
                            columns=["recording_id", "epoch_idx", "fold"] + [f"label_h{H}" for H in HS])
        c["patient_id"] = pid
        lab[pid] = c
    C = pd.concat(lab.values(), ignore_index=True)
    rows = []
    k = ["patient_id", "recording_id", "epoch_idx"]
    for (m, r, H), g in P.groupby(KEYS):
        exp = C[C[f"label_h{H}"].notna()]
        dup = int(g.duplicated(k).sum())
        mg = exp[k + ["fold", f"label_h{H}"]].merge(g[k + ["fold", "y_true"]], on=k, how="outer", indicator=True,
                                                    suffixes=("_cache", "_pred"))
        both = mg[mg._merge == "both"]
        rows.append({"model": m, "representation": r, "horizon_min": H, "cases": g.patient_id.nunique(),
                     "folds": int(g.groupby("patient_id").fold.nunique().sum()),
                     "folds_expected": int(incl.n_folds.sum()), "test_epochs": len(g),
                     "preictal_epochs": int((g.y_true == 1).sum()), "interictal_epochs": int((g.y_true == 0).sum()),
                     "expected_labeled_epochs": len(exp), "duplicates": dup,
                     "missing": int((mg._merge == "left_only").sum()), "unexpected": int((mg._merge == "right_only").sum()),
                     "fold_mismatch": int((both.fold_cache != both.fold_pred).sum()),
                     "label_mismatch": int(((both[f"label_h{H}"] == "PREICTAL").astype(int) != both.y_true).sum()),
                     "scores_missing": int(g.y_prob.isna().sum()),
                     "y_pred_matches_threshold": bool(((g.y_prob >= THR).astype(int) == g.y_pred).all())})
    T = pd.DataFrame(rows)
    T["ok"] = ((T.cases == len(incl)) & (T.folds == T.folds_expected) & (T.duplicates == 0) & (T.missing == 0)
               & (T.unexpected == 0) & (T.fold_mismatch == 0) & (T.label_mismatch == 0) & (T.scores_missing == 0)
               & T.y_pred_matches_threshold)
    return T


# ---------------------------------------------------------------------------
# metrics (independent implementation: sklearn + explicit confusion counts)
# ---------------------------------------------------------------------------
def clf(y, p) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    yp = (p >= THR).astype(int)
    TP = int(((yp == 1) & (y == 1)).sum()); FP = int(((yp == 1) & (y == 0)).sum())
    TN = int(((yp == 0) & (y == 0)).sum()); FN = int(((yp == 0) & (y == 1)).sum())
    n, P_, N_ = TP + FP + TN + FN, TP + FN, TN + FP
    nan = float("nan")
    und = []
    rec = TP / P_ if P_ else nan
    spec = TN / N_ if N_ else nan
    if not P_:
        und.append("recall/BA/ROC-AUC/AP: no PREICTAL epochs")
    if not N_:
        und.append("specificity/FPR/ROC-AUC/AP: no INTERICTAL epochs")
    prec = TP / (TP + FP) if TP + FP else nan
    if not TP + FP:
        und.append("precision: no positive predictions (TP+FP=0)")
    f1_zero = False
    if P_ and TP + FP and (prec + rec) > 0:
        f1 = 2 * prec * rec / (prec + rec)
    elif P_:
        f1, f1_zero = 0.0, True            # documented convention (recall = 0), counted
    else:
        f1 = nan
    f1n = 2 * TN / (2 * TN + FN + FP) if (2 * TN + FN + FP) else nan
    den = np.sqrt(float(TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    mcc = (TP * TN - FP * FN) / den if den > 0 else nan
    if not den > 0:
        und.append("MCC: a confusion-matrix marginal is 0")
    both = P_ > 0 and N_ > 0
    auc = float(roc_auc_score(y, p)) if both else nan
    ap = float(average_precision_score(y, p)) if both else nan
    prev = P_ / n if n else nan
    return {"n": n, "n_pos": P_, "n_neg": N_, "tp": TP, "fp": FP, "tn": TN, "fn": FN,
            "accuracy": (TP + TN) / n if n else nan, "balanced_accuracy": (rec + spec) / 2 if both else nan,
            "precision": prec, "recall": rec, "specificity": spec, "fpr": FP / N_ if N_ else nan,
            "f1": f1, "f1_interictal": f1n,
            "macro_f1": float(np.mean([f1, f1n])) if np.isfinite(f1) and np.isfinite(f1n) else nan,
            "mcc": mcc, "roc_auc": auc, "auc_pr": ap, "prevalence": prev,
            "auc_pr_lift": ap / prev if (np.isfinite(ap) and prev) else nan,
            "f1_zero_by_convention": f1_zero, "undefined": "; ".join(und)}


def case_table(P, inv):
    complete = {H: tp.complete_seizure_ids(inv, H) for H in HS}
    rows = []
    for (m, r, H, pid), g in P.groupby(KEYS + ["patient_id"]):
        c = clf(g.y_true, g.y_prob)
        s = tp.seizure_metrics(g, H, complete=complete[H])
        if not s["n_seizures_complete"]:
            c["undefined"] = "; ".join(x for x in [c["undefined"], "seizure sensitivity (complete): no fully observed seizure"] if x)
        if not s["n_seizures_incomplete"]:
            c["undefined"] = "; ".join(x for x in [c["undefined"], "seizure sensitivity (incomplete): no incomplete seizure"] if x)
        fm = g.groupby("fold")["fit_sec"].first()
        rows.append({"model": m, "representation": r, "horizon_min": H, "patient_id": pid, "n_folds": g.fold.nunique(),
                     **c, **{k: v for k, v in s.items() if k != "fa_refractory_scope"},
                     "sens_minus_chance": s["seizure_sensitivity"] - s["chance_sensitivity"],
                     "fit_sec_total": float(fm.sum()), "fit_sec_median_per_fold": float(fm.median())})
    return pd.DataFrame(rows)


def pooled_table(P, ct):
    rows = []
    for (m, r, H), g in P.groupby(KEYS):
        c = clf(g.y_true, g.y_prob)
        q = ct[(ct.model == m) & (ct.representation == r) & (ct.horizon_min == H)]
        n_sz = int(q.n_seizures.sum())
        # pooled chance: each seizure keeps its own case alarm rate
        rows.append({"model": m, "representation": r, "horizon_min": H, "n_cases": len(q),
                     **{k: c[k] for k in ["n", "n_pos", "n_neg", "tp", "fp", "tn", "fn"]},
                     **{f"pooled_{k}": c[k] for k in CLF},
                     "n_seizures": n_sz, "n_predicted": int(q.n_predicted.sum()),
                     "n_seizures_complete": int(q.n_seizures_complete.sum()), "n_predicted_complete": int(q.n_predicted_complete.sum()),
                     "n_seizures_incomplete": int(q.n_seizures_incomplete.sum()), "n_predicted_incomplete": int(q.n_predicted_incomplete.sum()),
                     "pooled_chance_sensitivity": float((q.chance_sensitivity * q.n_seizures).sum() / n_sz) if n_sz else np.nan,
                     "n_false_alarms": int(q.n_false_alarms.sum()), "interictal_hours": float(q.interictal_hours.sum()),
                     "evaluated_hours": len(g) * tp.EPOCH_SEC / 3600,
                     "pooled_time_in_warning": float((q.time_in_warning_interictal * q.n_neg).sum() / q.n_neg.sum()),
                     "fold_models": int(g.groupby(["patient_id", "fold"]).ngroups), "fit_sec_total": float(q.fit_sec_total.sum())})
    T = pd.DataFrame(rows)
    for s in ["", "_complete", "_incomplete"]:
        T[f"pooled_seizure_sensitivity{s}"] = T[f"n_predicted{s}"] / T[f"n_seizures{s}"].replace(0, np.nan)
    T["pooled_fa_per_hour"] = T.n_false_alarms / T.interictal_hours
    T["pooled_sens_minus_chance"] = T.pooled_seizure_sensitivity - T.pooled_chance_sensitivity
    # confusion-matrix identity and derived pooled metrics re-derived from the counts
    T["cm_total_ok"] = (T.tp + T.tn + T.fp + T.fn) == T.n
    d = {"accuracy": (T.tp + T.tn) / T.n, "precision": T.tp / (T.tp + T.fp), "recall": T.tp / (T.tp + T.fn),
         "specificity": T.tn / (T.tn + T.fp)}
    d["f1"] = 2 * d["precision"] * d["recall"] / (d["precision"] + d["recall"])
    d["balanced_accuracy"] = (d["recall"] + d["specificity"]) / 2
    T["cm_derived_max_abs_diff"] = np.nanmax(np.column_stack([np.abs(d[k] - T[f"pooled_{k}"]) for k in d]), axis=1)
    return T


def summary_table(ct):
    rows = []
    for (m, r, H), g in ct.groupby(KEYS):
        row = {"model": m, "representation": r, "horizon_min": H, "n_cases": len(g),
               "f1_zero_by_convention": int(g.f1_zero_by_convention.sum())}
        for k in CLF + SZ:
            v = g[k].dropna()
            v17 = g.loc[g.patient_id != "chb21", k].dropna()
            row.update({f"{k}_n": len(v), f"{k}_mean": v.mean(), f"{k}_sd": v.std(ddof=1), f"{k}_median": v.median(),
                        f"{k}_q1": v.quantile(.25), f"{k}_q3": v.quantile(.75), f"{k}_mean_17subj": v17.mean()})
        for k in ["fa_per_hour"]:
            row[f"{k}_max"] = g[k].max()
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# early warning
# ---------------------------------------------------------------------------
def seizure_onsets(inv):
    """Absolute onset (patient timeline, s) per seizure. Recording start = rec_abs_start_sec of the Run B
    cache (the exact timeline used for labeling, incl. the chb24 EDF-header timeline)."""
    starts = []
    for pid in inv.patient_id.unique():
        c = pd.read_parquet(OUT / "cache" / f"{pid}_epochs.parquet", columns=["recording_id", "rec_abs_start_sec"])
        starts.append(c.drop_duplicates("recording_id"))
    S = pd.concat(starts).set_index("recording_id")["rec_abs_start_sec"]
    o = inv[["seizure_id", "recording_id", "onset_sec"]].copy()
    o["abs_onset_sec"] = o.recording_id.map(S) + o.onset_sec
    return o.set_index("seizure_id")["abs_onset_sec"]


def add_time_to_onset(P, onsets):
    pre = P[P.y_true == 1].copy()
    pre["time_to_onset_sec"] = pre.target_seizure_id.map(onsets) - (pre.rec_abs_start_sec + pre.t_start_sec + tp.EPOCH_SEC)
    return pre


def early_warning(P, pre):
    """Per configuration x time-to-onset bin: case-level ROC-AUC of the bin's PREICTAL epochs vs all INTERICTAL
    epochs of the case (same scores), and alarm rates (recall in the bin; FPR on INTERICTAL)."""
    from sklearn.metrics import roc_auc_score
    rows = []
    inter = P[P.y_true == 0]
    for (m, r, H), g in pre.groupby(KEYS):
        gi = inter[(inter.model == m) & (inter.representation == r) & (inter.horizon_min == H)]
        for lo, hi in BINS[H]:
            b = g[(g.time_to_onset_sec >= lo * 60 - 1e-6) & (g.time_to_onset_sec < hi * 60 - 1e-6)]
            aucs, recs = [], []
            for pid, gb in b.groupby("patient_id"):
                ii = gi[gi.patient_id == pid]
                y = np.r_[np.ones(len(gb)), np.zeros(len(ii))]
                aucs.append(roc_auc_score(y, np.r_[gb.y_prob.to_numpy(), ii.y_prob.to_numpy()]))
                recs.append(gb.y_pred.mean())
            a = pd.Series(aucs, dtype=float)
            rows.append({"model": m, "representation": r, "horizon_min": H, "bin": f"{lo}-{hi} min",
                         "bin_lo_min": lo, "bin_hi_min": hi, "n_cases": len(a), "n_preictal_epochs": len(b),
                         "n_seizures": b.target_seizure_id.nunique(),
                         "case_roc_auc_mean": a.mean(), "case_roc_auc_sd": a.std(ddof=1), "case_roc_auc_median": a.median(),
                         "case_roc_auc_q1": a.quantile(.25), "case_roc_auc_q3": a.quantile(.75),
                         "cases_auc_above_0.5": int((a > 0.5).sum()),
                         "case_alarm_rate_mean": float(np.mean(recs)) if recs else np.nan,
                         "pooled_alarm_rate": float(b.y_pred.mean()) if len(b) else np.nan,
                         "pooled_interictal_fpr": float(gi.y_pred.mean())})
    return pd.DataFrame(rows)


def early_warning_case(P, pre):
    """Case-level bin ROC-AUC (long format) for paired tests between bins."""
    from sklearn.metrics import roc_auc_score
    rows = []
    inter = P[P.y_true == 0]
    for (m, r, H, pid), g in pre.groupby(KEYS + ["patient_id"]):
        ii = inter[(inter.model == m) & (inter.representation == r) & (inter.horizon_min == H) & (inter.patient_id == pid)]
        for lo, hi in BINS[H]:
            b = g[(g.time_to_onset_sec >= lo * 60 - 1e-6) & (g.time_to_onset_sec < hi * 60 - 1e-6)]
            if not len(b) or not len(ii):
                continue
            y = np.r_[np.ones(len(b)), np.zeros(len(ii))]
            rows.append({"model": m, "representation": r, "horizon_min": H, "patient_id": pid, "bin": f"{lo}-{hi} min",
                         "roc_auc": roc_auc_score(y, np.r_[b.y_prob.to_numpy(), ii.y_prob.to_numpy()]),
                         "alarm_rate": b.y_pred.mean(), "n_preictal_epochs": len(b)})
    return pd.DataFrame(rows)


def bin_tests(ewc):
    """Paired Wilcoxon (by case) of bin ROC-AUC: later (farther) bins vs the 0-5 min bin, per model x rep; and the
    0-5 min bin across horizons (H15 vs H5, H30 vs H5). Holm within each family over the 6 model x rep tests."""
    from scipy.stats import wilcoxon
    from results_audit import holm
    rows = []
    specs = [("bin_vs_0-5_within_H", H, b) for H, bl in BINS.items() for b in [f"{lo}-{hi} min" for lo, hi in bl[1:]]]
    for fam, H, b in specs:
        for m in MODELS:
            for r in REPS:
                q = ewc[(ewc.model == m) & (ewc.representation == r) & (ewc.horizon_min == H)].pivot(index="patient_id", columns="bin", values="roc_auc")
                if b not in q or "0-5 min" not in q:
                    continue
                q = q[[b, "0-5 min"]].dropna()
                d = q[b] - q["0-5 min"]
                p = float(wilcoxon(q[b], q["0-5 min"]).pvalue) if len(q) >= 5 and (d != 0).any() else np.nan
                rows.append({"family": f"{fam} H{H}: {b} vs 0-5 min", "model": m, "representation": r, "n_cases": len(q),
                             "mean_A": q[b].mean(), "mean_B": q["0-5 min"].mean(), "median_diff_A_minus_B": d.median(),
                             "n_A_better": int((d > 0).sum()), "p_wilcoxon": p})
    for Hb in (15, 30):
        for m in MODELS:
            for r in REPS:
                q = ewc[(ewc.model == m) & (ewc.representation == r) & (ewc.bin == "0-5 min")].pivot(index="patient_id", columns="horizon_min", values="roc_auc")
                q = q[[Hb, 5]].dropna()
                d = q[Hb] - q[5]
                p = float(wilcoxon(q[Hb], q[5]).pvalue) if len(q) >= 5 and (d != 0).any() else np.nan
                rows.append({"family": f"0-5 min bin: H{Hb} model vs H5 model", "model": m, "representation": r, "n_cases": len(q),
                             "mean_A": q[Hb].mean(), "mean_B": q[5].mean(), "median_diff_A_minus_B": d.median(),
                             "n_A_better": int((d > 0).sum()), "p_wilcoxon": p})
    T = pd.DataFrame(rows)
    T["p_holm"] = np.nan
    for _, idx in T.groupby("family").groups.items():
        T.loc[idx, "p_holm"] = holm(T.loc[idx, "p_wilcoxon"])
    T["significant_holm_0.05"] = T.p_holm < 0.05
    return T


def lead_times(pre):
    al = pre[pre.y_pred == 1]
    first = al.groupby(KEYS + ["patient_id", "target_seizure_id"]).time_to_onset_sec.max().rename("lead_time_sec")
    avail = pre.groupby(KEYS + ["patient_id", "target_seizure_id"]).time_to_onset_sec.max().rename("earliest_possible_sec")
    L = pd.concat([avail, first], axis=1).reset_index()
    L["detected"] = L.lead_time_sec.notna()
    return L


def lead_summary(L):
    rows = []
    edges = [0, 1, 5, 10, 15, 30]
    for (m, r, H), g in L.groupby(KEYS):
        v = g.loc[g.detected, "lead_time_sec"] / 60
        hist = np.histogram(v, bins=[e for e in edges if e <= H] if H > 1 else [0, H])[0]
        e = [x for x in edges if x <= H]
        rows.append({"model": m, "representation": r, "horizon_min": H, "n_eligible": len(g), "n_detected": len(v),
                     "lead_min_mean": v.mean(), "lead_min_median": v.median(), "lead_min_q1": v.quantile(.25),
                     "lead_min_q3": v.quantile(.75), "lead_min_min": v.min(), "lead_min_max": v.max(),
                     "detected_with_lead_ge_5min": int((v >= 5).sum()), "detected_with_lead_ge_15min": int((v >= 15).sum()),
                     "distribution": "; ".join(f"[{a},{b}) min: {c}" for a, b, c in zip(e[:-1], e[1:], hist))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# statistics (same tests and Holm families as results_audit.statistics)
# ---------------------------------------------------------------------------
def statistics(ct):
    import results_audit as ra
    S = ra.statistics(ct)
    S17 = ra.statistics(ct[ct.patient_id != "chb21"])
    k = ["family", "model", "representation", "horizon_min", "metric", "A", "B"]
    for d in (S, S17):
        for c in ("model", "representation"):
            d[c] = d[c].fillna("")
        d["horizon_min"] = d["horizon_min"].fillna(-1)
    S = S.merge(S17[k + ["p_holm", "significant_holm_0.05"]].rename(
        columns={"p_holm": "p_holm_17subj", "significant_holm_0.05": "significant_17subj"}), on=k, how="left")
    return S


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def validate(P, cov, incl, inv, ct, pooled, pre, S):
    V = {}
    def chk(name, ok, detail=""):
        V[name] = {"pass": bool(ok), "detail": detail}
    chk("18 configurations", len(cov) == 18 and len(pooled) == 18, f"{len(cov)} coverage rows, {len(pooled)} pooled rows")
    chk("coverage complete for every configuration", cov.ok.all(), f"{int(cov.ok.sum())}/18 ok")
    chk("18 cases", incl.patient_id.nunique() == 18, ",".join(incl.patient_id))
    chk("17 subjects", incl.subject_id.nunique() == 17, f"{incl.subject_id.nunique()} subject ids")
    chk("81 folds per configuration", set(cov.folds) == {81}, str(sorted(set(cov.folds))))
    n_elig = int((inv.n_preictal_h5 > 0).sum())
    chk("99 eligible seizures (>= 1 PREICTAL epoch at H5)", n_elig == 99, str(n_elig))
    chk("eligible seizures in predictions = inventory (every H)",
        all(int(pooled[pooled.horizon_min == H].n_seizures.iloc[0]) == int((inv[f"n_preictal_h{H}"] > 0).sum())
            and pooled[pooled.horizon_min == H].n_seizures.nunique() == 1 for H in HS),
        str({H: sorted(set(pooled[pooled.horizon_min == H].n_seizures)) for H in HS}))
    chk("same test epochs for all models and representations at each H",
        all(P[P.horizon_min == H].groupby(["model", "representation"]).size().nunique() == 1 for H in HS))
    chk("confusion totals = test epochs", pooled.cm_total_ok.all() and (ct.tp + ct.tn + ct.fp + ct.fn == ct.n).all())
    chk("pooled metrics re-derived from confusion counts", (pooled.cm_derived_max_abs_diff < 1e-12).all(),
        f"max |diff| {pooled.cm_derived_max_abs_diff.max():.1e}")
    chk("case counts sum to pooled counts",
        all((ct.groupby(KEYS)[k].sum().values == pooled.set_index(KEYS).loc[ct.groupby(KEYS)[k].sum().index, k].values).all()
            for k in ["tp", "fp", "tn", "fn"]))
    old = pd.read_csv(OUT / "audit" / "patient_metrics.csv")
    mm = old.merge(ct, on=KEYS + ["patient_id"], suffixes=("_old", ""))
    diffs = {k: float(np.nanmax(np.abs(mm[f"{k}_old"] - mm[k]))) for k in
             ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "macro_f1", "mcc", "roc_auc",
              "auc_pr", "seizure_sensitivity", "chance_sensitivity", "fa_per_hour", "time_in_warning_interictal"]}
    nan_agree = all(((mm[f"{k}_old"].isna()) == (mm[k].isna())).all() for k in diffs)
    chk("independent recomputation = existing audit/patient_metrics.csv", len(mm) == 324 and max(diffs.values()) < 1e-9 and nan_agree,
        f"{len(mm)} case rows; max |diff| {max(diffs.values()):.1e}; NaN pattern identical {nan_agree}")
    po = pd.read_csv(OUT / "audit" / "pooled_metrics.csv").merge(pooled, on=KEYS, suffixes=("_old", ""))
    pd_ = max(float(np.nanmax(np.abs(po[f"{k}_old"] - po[k]))) for k in
              ["pooled_accuracy", "pooled_precision", "pooled_recall", "pooled_specificity", "pooled_roc_auc", "pooled_auc_pr",
               "pooled_fa_per_hour", "pooled_time_in_warning", "pooled_seizure_sensitivity"])
    chk("pooled metrics = existing audit/pooled_metrics.csv", len(po) == 18 and pd_ < 1e-9, f"max |diff| {pd_:.1e}")
    so = pd.read_csv(OUT / "seizure_metrics.csv")
    so = so[so.feature_group == "ALL"].merge(ct, on=KEYS + ["patient_id"], suffixes=("_o", ""))
    chk("seizure counts = internal_data/seizure_metrics.csv (thesis_report)",
        len(so) == 324 and (so.n_predicted_o == so.n_predicted).all() and (so.n_false_alarms_o == so.n_false_alarms).all())
    St = pd.read_csv(OUT / "audit" / "statistical_tests_full.csv")
    for c in ("model", "representation"):
        St[c] = St[c].fillna("")
    St["horizon_min"] = St["horizon_min"].fillna(-1)
    sm = St.merge(S, on=["family", "model", "representation", "horizon_min", "metric", "A", "B"], suffixes=("_old", ""))
    dp = float(np.nanmax(np.abs(sm.p_holm_old - sm.p_holm)))
    chk("paired tests = existing audit/statistical_tests_full.csv", len(sm) == len(St) == len(S) and dp < 1e-12,
        f"{len(sm)}/{len(St)} tests; max |diff| Holm p {dp:.1e}")
    bad = pre[~((pre.time_to_onset_sec >= -1e-6) & (pre.time_to_onset_sec < pre.horizon_min * 60 - 1e-6))]
    chk("time to onset of every PREICTAL test epoch in [0, H)", len(bad) == 0 and pre.time_to_onset_sec.notna().all(),
        f"{len(bad)} violations, {int(pre.time_to_onset_sec.isna().sum())} unknown onsets")
    return V


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def ms(s, k, nd=3):
    return (f"{fmt(s[f'{k}_mean'], nd)} | {fmt(s[f'{k}_sd'], nd)} | {fmt(s[f'{k}_median'], nd)} "
            f"[{fmt(s[f'{k}_q1'], nd)}, {fmt(s[f'{k}_q3'], nd)}] | {int(s[f'{k}_n'])}")


def sel(df, m, r, H):
    return df[(df.model == m) & (df.representation == r) & (df.horizon_min == H)]


SRC = ["internal_data/final_metrics/case_metrics.csv", "internal_data/final_metrics/summary_metrics.csv",
       "internal_data/final_metrics/pooled_metrics.csv", "internal_data/final_metrics/early_warning_bins.csv",
       "internal_data/final_metrics/early_warning_case.csv", "internal_data/final_metrics/lead_times.csv",
       "internal_data/final_metrics/lead_time_summary.csv", "internal_data/final_metrics/statistical_tests.csv",
       "internal_data/final_metrics/early_warning_tests.csv", "internal_data/final_metrics/coverage.csv",
       "internal_data/final_metrics/provenance.json", "internal_data/final_metrics/validation.json"]


def interpretation(m, r, H, s, x, ew, lt, ct):
    q = sel(ct, m, r, H)
    above = int((q.roc_auc > 0.5).sum())
    t = [f"- Discrimination: mean case ROC-AUC {fmt(s.roc_auc_mean)} (median {fmt(s.roc_auc_median)}); "
         f"{above}/{len(q)} cases above 0.5.",
         f"- Accuracy ({fmt(s.accuracy_mean)}) mostly reflects specificity ({fmt(s.specificity_mean)}): PREICTAL prevalence is "
         f"only {fmt(x.pooled_prevalence, 4)} (pooled), so a model that never raises an alarm would reach a pooled accuracy of "
         f"{fmt(1 - x.pooled_prevalence)} with zero recall. Balanced accuracy ({fmt(s.balanced_accuracy_mean)}) and MCC "
         f"({fmt(s.mcc_mean)}) are the informative threshold metrics.",
         f"- Precision for PREICTAL: mean {fmt(s.precision_mean)}, pooled {fmt(x.pooled_precision)}, which is "
         f"{'above' if x.pooled_precision > x.pooled_prevalence else 'not above'} the pooled prevalence {fmt(x.pooled_prevalence)}; "
         f"PR-AUC mean {fmt(s.auc_pr_mean)} vs chance {fmt(s.prevalence_mean)} (mean lift {fmt(s.auc_pr_lift_mean, 2)}).",
         f"- Seizure level: {int(x.n_predicted)}/{int(x.n_seizures)} eligible seizures detected (pooled {fmt(x.pooled_seizure_sensitivity)}), "
         f"chance {fmt(x.pooled_chance_sensitivity)} for random alarms at the same rate (difference {fmt(x.pooled_sens_minus_chance)}, "
         f"i.e. {'above' if x.pooled_sens_minus_chance > 0 else 'not above'} chance); "
         f"this comes with {fmt(x.pooled_fa_per_hour, 2)} false alarms per INTERICTAL hour and {fmt(x.pooled_time_in_warning)} of "
         f"INTERICTAL time in warning. High seizure sensitivity is cheap when alarms are frequent; the chance comparison controls for that."]
    if len(lt):
        y = lt.iloc[0]
        t.append(f"- Lead time of detected seizures (first alarm to onset): median {fmt(y.lead_min_median, 1)} min "
                 f"[IQR {fmt(y.lead_min_q1, 1)}-{fmt(y.lead_min_q3, 1)}]; this is bounded by the {H}-min labeling window and is "
                 f"not a guaranteed {H}-min advance warning (a single alarmed epoch anywhere in the window counts).")
    return t


def config_section(m, r, H, cov, s, x, ct, ew, lt, S, prov):
    c = sel(cov, m, r, H).iloc[0]
    q = sel(ct, m, r, H).sort_values("patient_id")
    L = [MARKER, "", "## Final Run B metrics (authoritative, 18 cases / 17 subjects)", "",
         f"Source: {RUN_ID}. Recomputed {prov['created']} by `src/final_metrics_runb.py` from the saved out-of-fold "
         "predictions only; no model was retrained, no threshold, label, fold or alarm rule was changed. "
         "This section supersedes any number elsewhere in this file if they ever differ.", "",
         "### 1. Configuration and provenance", "",
         f"- model {m}; representation {REPORT_DIRS[r]}; horizon {H} min; feature group ALL; threshold {THR}; seed 42",
         f"- predictions: `{prov['predictions_dir']}` ({prov['n_prediction_files']} files, sha256 listed in "
         "`internal_data/final_metrics/provenance.json`); experiment config: `internal_data/experiment_config.json`",
         "", "### 2. Cohort, folds and prediction coverage", "",
         f"- cases {int(c.cases)} ({prov['cases']}); independent subjects {prov['n_subjects']} (chb21 = chb01)",
         f"- outer LOSO folds {int(c.folds)} (expected {int(c.folds_expected)}); test epochs {int(c.test_epochs):,} "
         f"(PREICTAL {int(c.preictal_epochs):,}, INTERICTAL {int(c.interictal_epochs):,})",
         f"- coverage vs cached labeled epochs: duplicates {int(c.duplicates)}, missing {int(c.missing)}, unexpected "
         f"{int(c.unexpected)}, fold mismatches {int(c.fold_mismatch)}, label mismatches {int(c.label_mismatch)} -> "
         f"{'OK' if c.ok else 'NOT OK'}", "",
         "### 3. Epoch-level classification metrics (threshold 0.5)", "",
         "Case level = metric per case over all its test epochs (equal case weighting; n = cases where defined). "
         "Pooled = computed once from counts summed over all test epochs; pooled ROC-AUC / PR-AUC mix scores of "
         "independently trained case models and are supplementary only.", "",
         "| metric | mean | SD | median [IQR] | n | mean, 17 subjects | pooled |", "|---|---|---|---|---|---|---|"]
    for k in CLF:
        L.append(f"| {LAB[k]} | {ms(s, k)} | {fmt(s[f'{k}_mean_17subj'])} | {fmt(x[f'pooled_{k}'])}"
                 f"{' (suppl.)' if k in ('roc_auc', 'auc_pr', 'auc_pr_lift') else ''} |")
    und = q[q.undefined.fillna("") != ""]
    L += ["", f"Undefined values: {len(und)} case(s)" + (": " + "; ".join(f"{a} ({b})" for a, b in zip(und.patient_id, und.undefined)) if len(und) else "")
          + f". F1 set to 0 by the documented convention (PREICTAL present, no positive prediction): {int(s.f1_zero_by_convention)} case(s).", "",
          "### 4. Confusion matrix (pooled over all test epochs)", "",
          "| | predicted INTERICTAL | predicted PREICTAL |", "|---|---|---|",
          f"| true INTERICTAL | TN {int(x.tn):,} | FP {int(x.fp):,} |", f"| true PREICTAL | FN {int(x.fn):,} | TP {int(x.tp):,} |", "",
          f"TP+TN+FP+FN = {int(x.tp + x.tn + x.fp + x.fn):,} = test epochs {int(x.n):,} ({'OK' if x.cm_total_ok else 'MISMATCH'}). "
          f"Derived: accuracy {fmt(x.pooled_accuracy)}, precision {fmt(x.pooled_precision)}, recall {fmt(x.pooled_recall)}, "
          f"specificity {fmt(x.pooled_specificity)}, F1 {fmt(x.pooled_f1)}, balanced accuracy {fmt(x.pooled_balanced_accuracy)} "
          f"(max |difference| to the reported pooled metrics {x.cm_derived_max_abs_diff:.1e}).", "",
          "### 5. Seizure-level forecasting metrics", "",
          f"Protocol (unchanged): alarm = epoch probability >= 0.5; SPH 0; SOP = {H} min; detected if >= 1 PREICTAL test epoch "
          f"of the seizure is alarmed; false alarms = alarm onsets on INTERICTAL epochs with a {H}-min refractory period along "
          "contiguous recordings (gap <= 60 s, same fold). FA/h is NOT directly comparable across horizons: the refractory "
          "period equals H, so one long alarm run counts as up to 6x more false alarms at H5 than at H30.", "",
          "| quantity | pooled | case level: mean | SD | median [IQR] | n |", "|---|---|---|---|---|---|",
          f"| eligible / detected seizures | {int(x.n_seizures)} / {int(x.n_predicted)} | | | | |",
          f"| seizure sensitivity (all eligible) | {fmt(x.pooled_seizure_sensitivity)} | {ms(s, 'seizure_sensitivity')} |",
          f"| fully observed preictal window ({int(x.n_predicted_complete)}/{int(x.n_seizures_complete)}) | {fmt(x.pooled_seizure_sensitivity_complete)} | {ms(s, 'seizure_sensitivity_complete')} |",
          f"| incomplete preictal window ({int(x.n_predicted_incomplete)}/{int(x.n_seizures_incomplete)}) | {fmt(x.pooled_seizure_sensitivity_incomplete)} | {ms(s, 'seizure_sensitivity_incomplete')} |",
          f"| chance seizure sensitivity | {fmt(x.pooled_chance_sensitivity)} | {ms(s, 'chance_sensitivity')} |",
          f"| observed minus chance | {fmt(x.pooled_sens_minus_chance)} | {ms(s, 'sens_minus_chance')} |",
          f"| false alarm events / INTERICTAL hours | {int(x.n_false_alarms)} / {fmt(x.interictal_hours, 1)} h | | | | |",
          f"| false alarms per hour | {fmt(x.pooled_fa_per_hour)} | {ms(s, 'fa_per_hour')} |",
          f"| time in warning (INTERICTAL) | {fmt(x.pooled_time_in_warning)} | {ms(s, 'time_in_warning_interictal')} |", "",
          "### 6. Early-warning analysis", ""]
    e = sel(ew, m, r, H)
    L += ["Discrimination of PREICTAL epochs by time to onset (case-level ROC-AUC of the bin's PREICTAL epochs vs all "
          "INTERICTAL epochs of the case, same scores) and alarm rate in the bin (INTERICTAL FPR for reference).", "",
          "| time to onset | cases | PREICTAL epochs | seizures | ROC-AUC mean | median [IQR] | cases > 0.5 | alarm rate (pooled) | INTERICTAL FPR |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, b in e.iterrows():
        L.append(f"| {b.bin} | {int(b.n_cases)} | {int(b.n_preictal_epochs)} | {int(b.n_seizures)} | {fmt(b.case_roc_auc_mean)} | "
                 f"{fmt(b.case_roc_auc_median)} [{fmt(b.case_roc_auc_q1)}, {fmt(b.case_roc_auc_q3)}] | {int(b['cases_auc_above_0.5'])} | "
                 f"{fmt(b.pooled_alarm_rate)} | {fmt(b.pooled_interictal_fpr)} |")
    y = lt.iloc[0]
    L += ["", f"Lead time (earliest alarmed PREICTAL epoch end -> onset), {int(y.n_detected)} detected of {int(y.n_eligible)} eligible: "
              f"mean {fmt(y.lead_min_mean, 1)} min, median {fmt(y.lead_min_median, 1)} [IQR {fmt(y.lead_min_q1, 1)}-{fmt(y.lead_min_q3, 1)}], "
              f"range {fmt(y.lead_min_min, 1)}-{fmt(y.lead_min_max, 1)} min; >= 5 min: {int(y.detected_with_lead_ge_5min)}, >= 15 min: "
              f"{int(y.detected_with_lead_ge_15min)}. Distribution: {y.distribution}.",
          f"A {H}-min preictal labeling window is not a {H}-min advance warning: the lead time is the position of the first alarm "
          "inside the window, and the protocol does not require the alarm to persist until onset.", "",
          "### 7. Per-case results", "",
          "| case | test ep. | PRE | TP | FP | TN | FN | Acc | BA | Prec | Rec | Spec | F1 | MCC | ROC-AUC | PR-AUC | lift | seizures det/elig | FA/h | TiW |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, z in q.iterrows():
        L.append(f"| {z.patient_id} | {int(z.n)} | {int(z.n_pos)} | {int(z.tp)} | {int(z.fp)} | {int(z.tn)} | {int(z.fn)} | "
                 + " | ".join(fmt(z[k]) for k in ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "mcc", "roc_auc", "auc_pr"])
                 + f" | {fmt(z.auc_pr_lift, 2)} | {int(z.n_predicted)}/{int(z.n_seizures)} | {fmt(z.fa_per_hour, 2)} | {fmt(z.time_in_warning_interictal)} |")
    L += ["", "### 8. Statistical comparisons involving this configuration", "",
          "Wilcoxon signed-rank, paired by case (18), Holm within (comparison family, metric) exactly as in "
          "`src/results_audit.py`; `*` = Holm p < 0.05. Last column: Holm p with chb21 removed (17 independent subjects).", "",
          "| comparison | metric | n | mean A | mean B | median diff | cases A > B | p (Holm) | p (Holm), 17 subj. |", "|---|---|---|---|---|---|---|---|---|"]
    qs = S[(((S.family == "CW_vs_AVG") & (S.model == m) & (S.horizon_min == H)) |
            ((S.family == "model_pair") & (S.representation == r) & (S.horizon_min == H) & ((S.A == m) | (S.B == m))) |
            ((S.family == "horizon_pair") & (S.model == m) & (S.representation == r) & (S.A.eq(f"H{H}") | S.B.eq(f"H{H}"))))
           & S.metric.isin(["roc_auc", "auc_pr", "auc_pr_lift", "balanced_accuracy", "mcc", "seizure_sensitivity", "sens_minus_chance", "fa_per_hour"])]
    for _, z in qs.iterrows():
        L.append(f"| {z.A} vs {z.B} | {z.metric} | {int(z.n_patients)} | {fmt(z.mean_A)} | {fmt(z.mean_B)} | {fmt(z.median_diff_A_minus_B)} | "
                 f"{int(z.n_A_better)}/{int(z.n_patients)} | {fmt(z.p_holm)}{' *' if z['significant_holm_0.05'] else ''} | {fmt(z.p_holm_17subj)} |")
    L += ["", "### 9. Runtime and resources", "",
          f"- measured in the final run (wall clock per outer-fold model, training + prediction{', incl. inner validation' if m == 'TCN' else ''}): "
          f"{int(x.fold_models)} fold models, total {fmt(x.fit_sec_total, 0)} s, median per fold "
          f"{fmt(q.fit_sec_median_per_fold.median(), 2)} s (median over cases)",
          "- inference latency, feature-extraction time and memory were NOT measured in Run B; the historical benchmark values "
          "are in `internal_data/audit/resources.csv` (labelled there as historical).", "",
          "### 10. Interpretation", ""] + interpretation(m, r, H, s, x, e, lt, ct) + [
          "", "### 11. Machine-readable sources (relative to outputs/expanded_cohort_baseline/)", ""] + [f"- `{p}`" for p in SRC] + [""]
    return L


def _replace_section(path: Path, lines):
    t = path.read_text(encoding="utf-8")
    if MARKER in t:
        t = t[:t.index(MARKER)].rstrip() + "\n"
    path.write_text(t.rstrip() + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# consolidated comparison
# ---------------------------------------------------------------------------
TAB = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("specificity", "Specificity"),
       ("fpr", "FPR"), ("f1", "F1"), ("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy"), ("mcc", "MCC"),
       ("roc_auc", "ROC-AUC"), ("auc_pr", "PR-AUC"), ("prevalence", "PR-AUC chance (prevalence)"), ("auc_pr_lift", "PR-AUC lift")]
SZT = [("seizure_sensitivity", "Seizure sensitivity"), ("chance_sensitivity", "Chance seizure sensitivity"),
       ("sens_minus_chance", "Sensitivity minus chance"), ("fa_per_hour", "FA/h"), ("time_in_warning_interictal", "Time in warning")]


def _mean_sd(s, k):
    return f"{fmt(s[f'{k}_mean'])} ± {fmt(s[f'{k}_sd'])}"


def horizon_block(m, r, summ, pooled, lts):
    L = ["| metric (case mean ± SD; pooled in brackets) | H5 | H15 | H30 |", "|---|---|---|---|"]
    for k, lab in TAB + SZT:
        cells = []
        for H in HS:
            s, x = sel(summ, m, r, H).iloc[0], sel(pooled, m, r, H).iloc[0]
            pk = {"fa_per_hour": "pooled_fa_per_hour", "time_in_warning_interictal": "pooled_time_in_warning",
                  "seizure_sensitivity": "pooled_seizure_sensitivity", "chance_sensitivity": "pooled_chance_sensitivity",
                  "sens_minus_chance": "pooled_sens_minus_chance"}.get(k, f"pooled_{k}")
            cells.append(f"{_mean_sd(s, k)} [{fmt(x[pk])}]")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    row = []
    for H in HS:
        x = sel(pooled, m, r, H).iloc[0]
        row.append(f"TP {int(x.tp)}, FP {int(x.fp):,}, TN {int(x.tn):,}, FN {int(x.fn)}")
    L.append("| pooled confusion | " + " | ".join(row) + " |")
    L.append("| detected / eligible seizures | " + " | ".join(
        f"{int(sel(pooled, m, r, H).iloc[0].n_predicted)}/{int(sel(pooled, m, r, H).iloc[0].n_seizures)}" for H in HS) + " |")
    L.append("| lead time, median [IQR] min | " + " | ".join(
        f"{fmt(sel(lts, m, r, H).iloc[0].lead_min_median, 1)} [{fmt(sel(lts, m, r, H).iloc[0].lead_min_q1, 1)}-{fmt(sel(lts, m, r, H).iloc[0].lead_min_q3, 1)}]" for H in HS) + " |")
    return L


def stat_lines(S, cond, metrics=("roc_auc", "auc_pr", "auc_pr_lift", "balanced_accuracy", "mcc", "f1", "seizure_sensitivity", "sens_minus_chance", "fa_per_hour")):
    q = S[cond & S.metric.isin(metrics)]
    L = ["| comparison | H / group | metric | mean A | mean B | median diff | cases A > B | p | p (Holm) | p (Holm), 17 subj. |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, z in q.iterrows():
        grp = f"H{int(z.horizon_min)}" if z.horizon_min != -1 else f"{z.model} {z.representation}".strip()
        L.append(f"| {z.A} vs {z.B} | {grp} | {z.metric} | {fmt(z.mean_A)} | {fmt(z.mean_B)} | {fmt(z.median_diff_A_minus_B)} | "
                 f"{int(z.n_A_better)}/{int(z.n_patients)} | {fmt(z.p_wilcoxon, 4)} | {fmt(z.p_holm, 4)}{' *' if z['significant_holm_0.05'] else ''} | "
                 f"{fmt(z.p_holm_17subj, 4)} |")
    return L


def comparison_md(cov, summ, pooled, ew, lts, S, BT, V, prov):
    n_ok = sum(v["pass"] for v in V.values())
    L = ["<!-- generated by src/final_metrics_runb.py; do not edit by hand -->",
         "# Detailed metrics comparison — final Run B cohort (18 cases, 17 subjects)", "",
         f"Generated {prov['created']} by `src/final_metrics_runb.py` from {RUN_ID}. All numbers are recomputed from the saved "
         "out-of-fold predictions; no model was retrained and no threshold, label, fold or alarm rule was changed. "
         f"Validation: {n_ok}/{len(V)} checks passed (`internal_data/final_metrics/validation.json`).", "",
         "## How to read this report", "",
         f"- Cohort: {prov['cases']} ({prov['n_cases']} cases, {prov['n_subjects']} subjects; chb21 is chb01 recorded later). "
         f"Outer LOSO folds per configuration: {sorted(set(cov.folds))[0]}; eligible seizures (H5): {prov['eligible_seizures_h5']}.",
         "- Values are **case-level means ± SD** (each case weighs equally); **pooled** values (computed once from summed "
         "counts) are in brackets. Pooled ROC-AUC / PR-AUC concatenate scores of independently trained case-specific models and "
         "are supplementary; the case-level mean is the primary summary.",
         f"- **Accuracy is misleading here**: pooled PREICTAL prevalence is {fmt(pooled.pooled_prevalence.min(), 3)} (H5) to "
         f"{fmt(pooled.pooled_prevalence.max(), 3)} (H30) (per case up to {fmt(summ.prevalence_q3.max(), 3)} at the 75th percentile), "
         f"so a model that never alarms would reach a pooled accuracy of {fmt(1 - pooled.pooled_prevalence.max())}-"
         f"{fmt(1 - pooled.pooled_prevalence.min())} with zero recall. Use balanced accuracy, MCC, ROC-AUC and PR-AUC lift.",
         "- **PR-AUC depends on prevalence**: its chance level equals the PREICTAL prevalence, which grows with H (more PREICTAL "
         "epochs, identical INTERICTAL set). Compare PR-AUC across horizons only as lift (AP / prevalence).",
         "- **High seizure sensitivity can coexist with many false alarms**: one alarmed epoch anywhere in the window detects a "
         "seizure, so frequent alarms raise sensitivity. The chance sensitivity (random alarms at the same rate) is the reference.",
         "- **FA/h is not comparable across horizons**: the refractory period equals H (5, 15 or 30 min), so the same alarm "
         "sequence yields up to 6x more counted false alarms at H5 than at H30. Time in warning is horizon-independent and is "
         "the fairer cross-horizon alarm-burden measure. Time in warning on INTERICTAL epochs is, by definition, the same "
         "quantity as the epoch-level FPR (fraction of INTERICTAL epochs with an alarm).",
         "- **Significance**: Wilcoxon signed-rank tests paired by case (n = 18), Holm correction within each (comparison family, "
         "metric), as in `src/results_audit.py`; `*` = Holm p < 0.05. 'Descriptively higher' means a difference in means without "
         "statistical support. A 17-subject sensitivity (chb21 removed) is shown in the last column.", ""]
    sec = 1
    for m in MODELS:
        for r in REPS:
            L += [f"## Section {sec}: {m} — {REPORT_DIRS[r]} (H5 vs H15 vs H30)", ""] + horizon_block(m, r, summ, pooled, lts) + [
                "", "Paired horizon tests:", ""] + stat_lines(S, (S.family == "horizon_pair") & (S.model == m) & (S.representation == r),
                                                             ("roc_auc", "auc_pr_lift", "balanced_accuracy", "mcc", "seizure_sensitivity", "sens_minus_chance", "fa_per_hour")) + [""]
            sec += 1
        L += [f"## Section {sec}: {m} — AVG vs CHANNEL_WISE", "",
              "| metric | " + " | ".join(f"H{H} AVG | H{H} CW" for H in HS) + " |", "|---|" + "---|" * 6]
        for k, lab in TAB + SZT:
            L.append(f"| {lab} | " + " | ".join(f"{fmt(sel(summ, m, 'AVG', H).iloc[0][f'{k}_mean'])} | {fmt(sel(summ, m, 'CW', H).iloc[0][f'{k}_mean'])}" for H in HS) + " |")
        L += ["", "Paired CW vs AVG tests:", ""] + stat_lines(S, (S.family == "CW_vs_AVG") & (S.model == m)) + [""]
        sec += 1
    L += [f"## Section {sec}: Overall model comparison (matched representation and horizon)", "",
          "| rep | H | model | Acc | Prec | Rec | Spec | F1 | BA | MCC | ROC-AUC | PR-AUC | lift | sz sens [pooled] | chance | FA/h [pooled] | TiW [pooled] |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in REPS:
        for H in HS:
            for m in MODELS:
                s, x = sel(summ, m, r, H).iloc[0], sel(pooled, m, r, H).iloc[0]
                L.append(f"| {REPORT_DIRS[r]} | {H} | {m} | " + " | ".join(fmt(s[f"{k}_mean"]) for k in
                         ["accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy", "mcc", "roc_auc", "auc_pr"])
                         + f" | {fmt(s.auc_pr_lift_mean, 2)} | {fmt(s.seizure_sensitivity_mean)} [{fmt(x.pooled_seizure_sensitivity)}] | "
                         f"{fmt(s.chance_sensitivity_mean)} | {fmt(s.fa_per_hour_mean, 2)} [{fmt(x.pooled_fa_per_hour, 2)}] | "
                         f"{fmt(s.time_in_warning_interictal_mean)} [{fmt(x.pooled_time_in_warning)}] |")
    L += ["", "Paired model tests:", ""] + stat_lines(S, S.family == "model_pair") + [""]
    sec += 1
    L += [f"## Section {sec}: Prediction horizon analysis", "",
          "Labels: the INTERICTAL set is identical at every horizon; PREICTAL sets are nested (H5 within H15 within H30). "
          "A longer horizon therefore adds PREICTAL epochs that lie farther from onset.", "",
          "### Discrimination by time to onset (case-level ROC-AUC vs all INTERICTAL epochs of the case)", "",
          "| model | rep | H | time to onset | cases | ROC-AUC mean | median [IQR] | alarm rate (pooled) | INTERICTAL FPR |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, b in ew.sort_values(["model", "representation", "horizon_min", "bin_lo_min"]).iterrows():
        L.append(f"| {b.model} | {REPORT_DIRS[b.representation]} | {b.horizon_min} | {b.bin} | {int(b.n_cases)} | {fmt(b.case_roc_auc_mean)} | "
                 f"{fmt(b.case_roc_auc_median)} [{fmt(b.case_roc_auc_q1)}, {fmt(b.case_roc_auc_q3)}] | {fmt(b.pooled_alarm_rate)} | {fmt(b.pooled_interictal_fpr)} |")
    L += ["", "### Paired tests between time-to-onset bins and across horizons (Holm within each family of 6 model x rep tests)", "",
          "| family | model | rep | n | mean A | mean B | median diff | cases A > B | p | p (Holm) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, z in BT.iterrows():
        L.append(f"| {z.family} | {z.model} | {REPORT_DIRS[z.representation]} | {int(z.n_cases)} | {fmt(z.mean_A)} | {fmt(z.mean_B)} | "
                 f"{fmt(z.median_diff_A_minus_B)} | {int(z.n_A_better)}/{int(z.n_cases)} | {fmt(z.p_wilcoxon, 4)} | {fmt(z.p_holm, 4)}{' *' if z['significant_holm_0.05'] else ''} |")
    L += ["", "### Lead times of detected seizures (first alarmed PREICTAL epoch end -> onset)", "",
          "| model | rep | H | detected/eligible | mean | median [IQR] | min-max | lead >= 5 min | lead >= 15 min | distribution |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, y in lts.sort_values(["model", "representation", "horizon_min"]).iterrows():
        L.append(f"| {y.model} | {REPORT_DIRS[y.representation]} | {y.horizon_min} | {int(y.n_detected)}/{int(y.n_eligible)} | {fmt(y.lead_min_mean, 1)} | "
                 f"{fmt(y.lead_min_median, 1)} [{fmt(y.lead_min_q1, 1)}-{fmt(y.lead_min_q3, 1)}] | {fmt(y.lead_min_min, 1)}-{fmt(y.lead_min_max, 1)} | "
                 f"{int(y.detected_with_lead_ge_5min)} | {int(y.detected_with_lead_ge_15min)} | {y.distribution} |")
    L += ["", "A 30-min labeling window is not a 30-min advance warning: lead times are where the first alarm falls inside the "
              "window, and a detected seizure needs only one alarmed epoch, which need not persist until onset.", ""]
    sec += 1
    L += [f"## Section {sec}: Scientific conclusions (generated from the tables above)", ""] + conclusions(summ, S, BT, ew, lts) + [
        "", "## Validation", "", "| check | result | detail |", "|---|---|---|"] + [
        f"| {k} | {'PASS' if v['pass'] else 'FAIL'} | {v['detail']} |" for k, v in V.items()] + [
        "", "## Sources (relative to outputs/expanded_cohort_baseline/)", ""] + [f"- `{p}`" for p in SRC] + [""]
    return "\n".join(L) + "\n"


def conclusions(summ, S, BT, ew, lts):
    out = []
    sig = S[S["significant_holm_0.05"]]
    def lst(q):
        return "; ".join(f"{' '.join(v for v in (z.model, REPORT_DIRS.get(z.representation, '')) if v)} {('H' + str(int(z.horizon_min))) if z.horizon_min != -1 else ''} {z.metric} "
                         f"({z.A} {'>' if z.median_diff_A_minus_B > 0 or (z.median_diff_A_minus_B == 0 and z.mean_A > z.mean_B) else '<'} {z.B}, Holm p {fmt(z.p_holm, 4)})".replace("  ", " ")
                         for _, z in q.iterrows()) or "none"
    cw = sig[(sig.family == "CW_vs_AVG")]
    out.append(f"1. **Spatial representation (CW vs AVG).** Holm-significant differences: {lst(cw[cw.metric.isin(['roc_auc', 'auc_pr', 'balanced_accuracy', 'mcc'])])}. "
               "All other CW-vs-AVG differences in discrimination are descriptive only. Seizure-level / alarm metrics: "
               f"{lst(cw[cw.metric.isin(['seizure_sensitivity', 'fa_per_hour'])])}.")
    mp = sig[(sig.family == "model_pair")]
    out.append(f"2. **Model complexity (LR vs RF vs TCN).** Holm-significant ROC-AUC / PR-AUC differences: "
               f"{lst(mp[mp.metric.isin(['roc_auc', 'auc_pr'])])}. Threshold / alarm metrics: "
               f"{lst(mp[~mp.metric.isin(['roc_auc', 'auc_pr'])])}. Differences at 0.5 mostly reflect how each model's "
               "scores are calibrated around the fixed threshold (alarm rate), not discrimination.")
    hp = sig[(sig.family == "horizon_pair")]
    out.append(f"3. **Prediction horizon.** Holm-significant horizon differences: ROC-AUC: {lst(hp[hp.metric == 'roc_auc'])}; "
               f"PR-AUC lift: {lst(hp[hp.metric == 'auc_pr_lift'])}; seizure sensitivity minus chance: "
               f"{lst(hp[hp.metric == 'sens_minus_chance'])}. FA/h differences across horizons are expected from the "
               "H-dependent refractory period and are not evidence of a better alarm behaviour.")
    b = BT[BT["significant_holm_0.05"]]
    e30 = ew[ew.horizon_min == 30].groupby("bin").case_roc_auc_mean.mean()
    out.append("4. **Earlier warnings.** Mean (over the 6 model x representation combinations) case ROC-AUC of H30 models by "
               "time to onset: " + ", ".join(f"{k}: {fmt(v)}" for k, v in e30.sort_index(key=lambda s: s.str.split('-').str[0].astype(int)).items())
               + f". Holm-significant bin / cross-horizon tests: {('; '.join(f'{z.family} {z.model} {z.representation} (Holm p {fmt(z.p_holm, 4)})' for _, z in b.iterrows())) or 'none'}. "
               f"Median lead time of detected seizures at H30 across configurations: {fmt(lts[lts.horizon_min == 30].lead_min_median.median(), 1)} min "
               f"(H15: {fmt(lts[lts.horizon_min == 15].lead_min_median.median(), 1)}, H5: {fmt(lts[lts.horizon_min == 5].lead_min_median.median(), 1)}); "
               "longer windows allow earlier first alarms by construction, so lead time must be read together with the bin-wise "
               "discrimination and with the alarm rate on INTERICTAL epochs.")
    x05 = BT[BT.family.str.startswith("0-5 min bin") & BT["significant_holm_0.05"]]
    out.append(f"   Near-onset (0-5 min) discrimination of H15/H30 models vs H5 models: {len(x05)} of "
               f"{int(BT.family.str.startswith('0-5 min bin').sum())} Holm-significant differences.")
    pos = int((summ.sens_minus_chance_mean > 0).sum())
    out.append(f"5. **Overall.** Mean case ROC-AUC ranges {fmt(summ.roc_auc_mean.min())}-{fmt(summ.roc_auc_mean.max())} over the 18 "
               f"configurations ({int((summ.roc_auc_mean > 0.5).sum())}/18 above 0.5), with case SDs of {fmt(summ.roc_auc_sd.min())}-"
               f"{fmt(summ.roc_auc_sd.max())}: discrimination is modest and heterogeneous across cases. Mean PREICTAL precision is "
               f"{fmt(summ.precision_mean.min())}-{fmt(summ.precision_mean.max())} because PREICTAL epochs are rare. Seizure sensitivity "
               f"exceeds the chance level of random alarms at the same rate (case mean) in {pos}/18 configurations, so event-level "
               "sensitivity must always be read against chance and FA/h. No claim of superiority is made where the Holm-corrected "
               "test is not significant.")
    return out


# ---------------------------------------------------------------------------
def main(write: bool = True):
    t0 = time.time()
    P, files = load_predictions()
    incl, inv = cohort()
    cov = coverage(P, incl)
    ct = case_table(P, inv)
    pooled = pooled_table(P, ct)
    summ = summary_table(ct)
    onsets = seizure_onsets(inv)
    pre = add_time_to_onset(P, onsets)
    ew = early_warning(P, pre)
    ewc = early_warning_case(P, pre)
    BT = bin_tests(ewc)
    L = lead_times(pre)
    lts = lead_summary(L)
    S = statistics(ct)
    V = validate(P, cov, incl, inv, ct, pooled, pre, S)
    prov = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "run": RUN_ID, "retraining": False,
            "predictions_dir": rel(OUT / "predictions"), "n_prediction_files": len(files), "prediction_rows_ALL": len(P),
            "prediction_sha256": {f.name: sha256(f) for f in files},
            "inputs_sha256": {rel(p): sha256(p) for p in [OUT / "experiment_config.json", OUT / "dataset_summary.csv",
                              OUT / "seizure_inventory.csv", OUT / "split_manifest.csv", OUT / "prediction_coverage_check.csv",
                              ROOT / "inclusion_manifest.csv"]},
            "cases": ",".join(incl.patient_id), "n_cases": int(incl.patient_id.nunique()),
            "n_subjects": int(incl.subject_id.nunique()), "folds_per_configuration": sorted(set(int(v) for v in cov.folds)),
            "eligible_seizures_h5": int((inv.n_preictal_h5 > 0).sum()),
            "eligible_seizures_by_h": {H: int((inv[f"n_preictal_h{H}"] > 0).sum()) for H in HS},
            "validation_passed": f"{sum(v['pass'] for v in V.values())}/{len(V)}"}
    if not all(v["pass"] for v in V.values()):
        print(json.dumps(V, indent=1))
        raise SystemExit("validation failed: nothing written")
    if write:
        FM.mkdir(parents=True, exist_ok=True)
        cov.to_csv(FM / "coverage.csv", index=False)
        ct.to_csv(FM / "case_metrics.csv", index=False)
        pooled.to_csv(FM / "pooled_metrics.csv", index=False)
        summ.to_csv(FM / "summary_metrics.csv", index=False)
        ew.to_csv(FM / "early_warning_bins.csv", index=False)
        ewc.to_csv(FM / "early_warning_case.csv", index=False)
        BT.to_csv(FM / "early_warning_tests.csv", index=False)
        L.to_csv(FM / "lead_times.csv", index=False)
        lts.to_csv(FM / "lead_time_summary.csv", index=False)
        S.to_csv(FM / "statistical_tests.csv", index=False)
        (FM / "validation.json").write_text(json.dumps(V, indent=1), encoding="utf-8")
        prov["runtime_sec"] = round(time.time() - t0, 1)
        (FM / "provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
        for m in MODELS:
            for r in REPS:
                for H in HS:
                    s, x = sel(summ, m, r, H).iloc[0], sel(pooled, m, r, H).iloc[0]
                    _replace_section(report_path(r, H, m), config_section(m, r, H, cov, s, x, ct, ew, sel(lts, m, r, H), S, prov))
        _replace_section(ROOT / "FINAL_COMPARISON.md", [
            MARKER, "", "## Final Run B metrics (all metrics, all 18 configurations)", "",
            f"Recomputed {prov['created']} by `src/final_metrics_runb.py` from the saved Run B predictions "
            f"(validation {prov['validation_passed']}). Full per-configuration comparison, early-warning analysis and lead "
            "times: [DETAILED_METRICS_COMPARISON.md](DETAILED_METRICS_COMPARISON.md); tables: `internal_data/final_metrics/`.", ""])
        (ROOT / "DETAILED_METRICS_COMPARISON.md").write_text(comparison_md(cov, summ, pooled, ew, lts, S, BT, V, prov), encoding="utf-8")
    print(json.dumps({k: v for k, v in prov.items() if k not in ("prediction_sha256", "inputs_sha256")}, indent=1))
    print("validation:", {k: v["pass"] for k, v in V.items()})
    return dict(P=P, cov=cov, ct=ct, pooled=pooled, summ=summ, ew=ew, ewc=ewc, BT=BT, L=L, lts=lts, S=S, V=V, prov=prov)


if __name__ == "__main__":
    main(write="--check" not in sys.argv)
