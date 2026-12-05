"""
Results and metrics audit of the final LOSO experiments (added 2026-11-01). NO training, NO model
selection: every number is recomputed from the saved out-of-fold predictions
(outputs/internal_data/predictions/main__*.parquet) with the unchanged metric functions of
thesis_pipeline (epoch_metrics, seizure_metrics with the documented protocol).

Writes
  outputs/internal_data/audit/   completeness, per-patient / pooled / summary metric tables,
                                 seizure-level tables, paired statistics, resource table
  outputs/results/figures/       publication figures (PNG, 300 dpi since 2026-11-16)
  report.md (18 folders)         + "Detailed evaluation (results audit)" section
  outputs/FINAL_COMPARISON.md    + comprehensive summary section

  python src/results_audit.py            # regenerates the base reports first, then appends the audit
Definitions
  * Patient level: metrics of one patient computed on all of its out-of-fold test epochs (each
    labeled epoch tested exactly once); summaries (mean, SD, median, IQR) are across the patients of the run (13 in run A, 18 in run B).
  * Pooled: one confusion matrix summed over all test epochs of all patients (counts are summed,
    never averaged); pooled ROC-AUC / AP concatenate scores of different patient models and are
    supplementary only.
  * PR-AUC = average precision (sklearn.average_precision_score): sum_n (R_n - R_{n-1}) P_n over
    score thresholds, no interpolation; its chance level is the PREICTAL prevalence.
  * Threshold 0.5; alarm = positive epoch; SPH 0, SOP = horizon; false alarms with an H-minute
    refractory along contiguous recordings (gap <= 60 s, same fold).
"""
from __future__ import annotations

import json
import time
from itertools import combinations

import numpy as np
import pandas as pd

import run_thesis_experiments as rte
import thesis_pipeline as tp

AUD_MARKER = "<!-- results-audit section (src/results_audit.py) -->"


def out_rel() -> str:
    """rte.OUT relative to the project root, for report text (2026-11-12; was hard-coded 'outputs/internal_data')."""
    try:
        return rte.OUT.resolve().relative_to(tp.PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return rte.OUT.as_posix()
KEYS = ["model", "representation", "horizon_min"]
MODELS, REPS, HS = ["LR", "RF", "TCN"], ["AVG", "CW"], list(tp.HORIZONS)
REP_DIR = rte.FINAL_REP_DIRS
COLORS = {"LR": "#2a78d6", "RF": "#eb6834", "TCN": "#1baf7a"}     # same validated slots as thesis_report
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FIG_DPI = 300   # 2026-11-16: thesis figures at 300 dpi (was 200), saved with a tight bounding box
CLF = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "macro_f1", "mcc",
       "roc_auc", "auc_pr", "prevalence", "auc_pr_lift"]
SZ = ["seizure_sensitivity", "seizure_sensitivity_complete", "seizure_sensitivity_incomplete",
      "chance_sensitivity", "sens_minus_chance", "fa_per_hour", "time_in_warning_interictal"]


def aud():
    d = rte.OUT / "audit"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fig_dir():
    d = rte.results_root() / "results" / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fmt(x, nd=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "n/a" if not np.isfinite(x) else f"{x:.{nd}f}"


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def clf_metrics(y, p, thr=0.5) -> dict:
    """epoch_metrics + accuracy, macro-F1, MCC, AP lift (all from the same confusion matrix)."""
    m = tp.epoch_metrics(y, p, thr)
    TP, FP, TN, FN = m["tp"], m["fp"], m["tn"], m["fn"]
    n = TP + FP + TN + FN
    f1_neg = 2 * TN / (2 * TN + FN + FP) if (2 * TN + FN + FP) else np.nan
    den = np.sqrt(float(TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    m.update(accuracy=(TP + TN) / n if n else np.nan, f1_interictal=f1_neg,
             macro_f1=np.nanmean([m["f1"], f1_neg]) if np.isfinite(m["f1"]) or np.isfinite(f1_neg) else np.nan,
             mcc=(TP * TN - FP * FN) / den if den > 0 else np.nan,
             auc_pr_lift=m["auc_pr"] / m["prevalence"] if m["prevalence"] else np.nan)
    return m


def load():
    files = sorted((rte.OUT / "predictions").glob("main__*.parquet"))
    P = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return P[P["feature_group"] == "ALL"].copy(), files


def completeness(P, files):
    ds = pd.read_csv(rte.OUT / "dataset_summary.csv")
    incl = ds[ds.status == "included"].set_index("patient_id")
    cov = pd.read_csv(rte.OUT / "prediction_coverage_check.csv")
    cov = cov[cov.feature_group == "ALL"]
    ff = rte.OUT / "failed_folds.csv"
    fails = pd.read_csv(ff) if ff.exists() else pd.DataFrame()
    rows = []
    for m in MODELS:
        for r in REPS:
            for H in HS:
                g = P[(P.model == m) & (P.representation == r) & (P.horizon_min == H)]
                folds = g.groupby("patient_id")["fold"].nunique().reindex(incl.index, fill_value=0)
                exp = incl["n_folds"].astype(int)
                c = cov[(cov.model == m) & (cov.representation == r) & (cov.horizon_min == H)]
                rows.append({"model": m, "representation": r, "horizon_min": H,
                             "patients_expected": len(incl), "patients_with_predictions": g.patient_id.nunique(),
                             "folds_expected": int(exp.sum()), "folds_evaluated": int(folds.sum()),
                             "patients_missing_folds": ";".join(folds.index[folds < exp]),
                             "test_epochs": len(g), "coverage_ok_patients": int(c.ok.sum()),
                             "labels_missing": int(g.y_true.isna().sum()), "scores_missing": int(g.y_prob.isna().sum()),
                             "failed_folds": 0 if fails.empty else int(((fails.representation == r) & (fails.horizon_min == H)
                                                                         & fails.models.str.contains(m)).sum())})
    C = pd.DataFrame(rows)
    C["complete"] = ((C.patients_with_predictions == C.patients_expected) & (C.folds_evaluated == C.folds_expected)
                     & (C.coverage_ok_patients == C.patients_expected) & (C.labels_missing == 0)
                     & (C.scores_missing == 0) & (C.failed_folds == 0))
    return C, fails, len(files)


def patient_table(P):
    inv = pd.read_csv(rte.OUT / "seizure_inventory.csv")
    complete = {H: tp.complete_seizure_ids(inv, H) for H in HS}
    rows = []
    for (m, r, H, pid), g in P.groupby(KEYS + ["patient_id"]):
        c = clf_metrics(g.y_true, g.y_prob)
        s = tp.seizure_metrics(g, H, complete=complete[H])
        ip = inv[inv.patient_id == pid]
        rows.append({"model": m, "representation": r, "horizon_min": H, "patient_id": pid,
                     "n_folds": g.fold.nunique(), "eligible_seizures": int((ip[f"n_preictal_h{H}"] > 0).sum()),
                     "evaluated_hours": len(g) * tp.EPOCH_SEC / 3600, **{k: c[k] for k in ["n", "n_pos", "n_neg", "tp", "fp", "tn", "fn"]},
                     **{k: c[k] for k in CLF}, **s,
                     "sens_minus_chance": s["seizure_sensitivity"] - s["chance_sensitivity"],
                     "fit_sec_total": float(g.groupby("fold")["fit_sec"].first().sum())})
    return pd.DataFrame(rows)


def pooled_table(P, pt):
    rows = []
    for (m, r, H), g in P.groupby(KEYS):
        c = clf_metrics(g.y_true, g.y_prob)
        q = pt[(pt.model == m) & (pt.representation == r) & (pt.horizon_min == H)]
        sc = lambda k: int(q[k].sum())
        n_alarm_inter = float((q["time_in_warning_interictal"] * q["n_neg"]).sum())
        rows.append({"model": m, "representation": r, "horizon_min": H, "n_patients": len(q),
                     **{k: c[k] for k in ["n", "n_pos", "n_neg", "tp", "fp", "tn", "fn"]},
                     **{f"pooled_{k}": c[k] for k in CLF},
                     "evaluated_hours": len(g) * tp.EPOCH_SEC / 3600, "interictal_hours": float(q.interictal_hours.sum()),
                     "n_seizures": sc("n_seizures"), "n_predicted": sc("n_predicted"),
                     "n_seizures_complete": sc("n_seizures_complete"), "n_predicted_complete": sc("n_predicted_complete"),
                     "n_seizures_incomplete": sc("n_seizures_incomplete"), "n_predicted_incomplete": sc("n_predicted_incomplete"),
                     "n_false_alarms": sc("n_false_alarms"),
                     "pooled_fa_per_hour": q.n_false_alarms.sum() / q.interictal_hours.sum(),
                     "pooled_time_in_warning": n_alarm_inter / q.n_neg.sum(),
                     "fold_models": int(g.groupby(["patient_id", "fold"]).ngroups),
                     "fit_sec_total": float(q.fit_sec_total.sum())})
    T = pd.DataFrame(rows)
    for a, b in [("", ""), ("_complete", "_complete"), ("_incomplete", "_incomplete")]:
        T[f"pooled_seizure_sensitivity{a}"] = T[f"n_predicted{b}"] / T[f"n_seizures{b}"].replace(0, np.nan)
    return T


def summary_table(pt):
    rows = []
    for (m, r, H), g in pt.groupby(KEYS):
        row = {"model": m, "representation": r, "horizon_min": H, "n_patients": len(g)}
        for k in CLF + SZ:
            v = g[k].dropna()
            row.update({f"{k}_n": len(v), f"{k}_mean": v.mean(), f"{k}_sd": v.std(ddof=1), f"{k}_median": v.median(),
                        f"{k}_q1": v.quantile(0.25), f"{k}_q3": v.quantile(0.75)})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# paired statistics
# ---------------------------------------------------------------------------
def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.sum():
        idx = np.argsort(p[ok]); m = ok.sum()
        adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
        tmp = np.empty(m); tmp[idx] = adj
        out[ok] = tmp
    return out


def paired(pt, family, by, a_sel, b_sel, metric, label_a, label_b):
    from scipy.stats import rankdata, wilcoxon
    rows = []
    for key, g in pt.groupby(by):
        A = g.query(a_sel).set_index("patient_id")[metric]
        B = g.query(b_sel).set_index("patient_id")[metric]
        j = A.dropna().index.intersection(B.dropna().index)
        d = (A[j] - B[j]).to_numpy()
        nz = d[d != 0]
        p = W = r_rb = np.nan
        if len(j) >= 5 and len(nz):
            res = wilcoxon(A[j], B[j], zero_method="wilcox")      # same test as thesis_report
            p, W = float(res.pvalue), float(res.statistic)
            rk = rankdata(np.abs(nz))
            r_rb = float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum())   # matched-pairs rank-biserial
        rows.append({"family": family, **dict(zip(by, key if isinstance(key, tuple) else (key,))), "metric": metric,
                     "A": label_a, "B": label_b, "n_patients": len(j), "n_nonzero": len(nz),
                     "mean_A": float(A[j].mean()) if len(j) else np.nan, "mean_B": float(B[j].mean()) if len(j) else np.nan,
                     "mean_diff_A_minus_B": float(d.mean()) if len(j) else np.nan,
                     "median_diff_A_minus_B": float(np.median(d)) if len(j) else np.nan,
                     "n_A_better": int((d > 0).sum()), "n_B_better": int((d < 0).sum()),
                     "wilcoxon_W": W, "p_wilcoxon": p, "rank_biserial": r_rb})
    return rows


STAT_METRICS = ["roc_auc", "auc_pr", "balanced_accuracy", "f1", "mcc", "seizure_sensitivity", "fa_per_hour"]
H_METRICS = ["roc_auc", "auc_pr_lift", "balanced_accuracy", "mcc", "seizure_sensitivity", "sens_minus_chance", "fa_per_hour"]


def statistics(pt):
    rows = []
    for metric in STAT_METRICS:
        rows += paired(pt, "CW_vs_AVG", ["model", "horizon_min"], "representation=='CW'", "representation=='AVG'", metric, "CW", "AVG")
        for a, b in combinations(MODELS, 2):
            rows += paired(pt, "model_pair", ["representation", "horizon_min"], f"model=='{a}'", f"model=='{b}'", metric, a, b)
    for metric in H_METRICS:
        for a, b in combinations(HS, 2):
            rows += paired(pt, "horizon_pair", ["model", "representation"], f"horizon_min=={a}", f"horizon_min=={b}",
                           metric, f"H{a}", f"H{b}")
    S = pd.DataFrame(rows)
    S["p_holm"] = np.nan
    for _, idx in S.groupby(["family", "metric"]).groups.items():   # Holm family = (comparison family, metric)
        S.loc[idx, "p_holm"] = holm(S.loc[idx, "p_wilcoxon"])
    S["family_size"] = S.groupby(["family", "metric"])["metric"].transform("size")
    S["significant_holm_0.05"] = S["p_holm"] < 0.05
    return S


def verify_existing_tests(S):
    """Compare the recomputed CW-vs-AVG and model-pair tests (ROC-AUC, PR-AUC) with statistical_tests.csv."""
    old = pd.read_csv(rte.OUT / "statistical_tests.csv")
    old = old[old.family.isin(["CW_vs_AVG", "model_pair"]) & old.metric.isin(["roc_auc", "auc_pr"])].copy()
    new = S[S.family.isin(["CW_vs_AVG", "model_pair"]) & S.metric.isin(["roc_auc", "auc_pr"])].copy()
    old["pair"] = old["A"].str.extract(r"=='(\w+)'")[0] + "-" + old["B"].str.extract(r"=='(\w+)'")[0]
    new["pair"] = new["A"] + "-" + new["B"]
    for d in (old, new):
        d["model"] = d["model"].fillna(""); d["representation"] = d["representation"].fillna("")
    k = ["family", "model", "representation", "horizon_min", "metric", "pair"]
    m = old.merge(new, on=k, suffixes=("_old", "_new"))
    m["d_p"] = (m.p_wilcoxon_old - m.p_wilcoxon_new).abs()
    m["d_holm"] = (m.p_holm_old - m.p_holm_new).abs()
    return {"n_compared": len(m), "n_existing": len(old), "max_abs_diff_p": float(m.d_p.max()),
            "max_abs_diff_p_holm": float(m.d_holm.max())}


# ---------------------------------------------------------------------------
# resources
# ---------------------------------------------------------------------------
def resources(P, pt):
    rows = []
    fm = P.groupby(KEYS + ["patient_id", "fold"])["fit_sec"].first().reset_index()
    for (m, r), g in fm.groupby(["model", "representation"]):
        rows.append({"quantity": "training + prediction time per outer-fold model (s)", "model": m, "representation": r,
                     "median": g.fit_sec.median(), "q1": g.fit_sec.quantile(.25), "q3": g.fit_sec.quantile(.75),
                     "max": g.fit_sec.max(), "n": len(g), "total": g.fit_sec.sum(),
                     "source": "MEASURED, final LOSO run (fit_sec, wall clock, multi-threaded; TCN includes inner validation)"})
    R = rte.HISTORICAL_KFOLD_OUT / "resource_and_channel_analysis"
    lat = pd.read_csv(R / "table_inference_latency.csv") if (R / "table_inference_latency.csv").exists() else None
    if lat is not None:
        for _, x in lat[(lat.feature_group == "ALL") & lat.representation.isin(REPS)].iterrows():
            rows.append({"quantity": "inference latency per 30-s epoch (ms, batch 1, single thread)", "model": x.model,
                         "representation": x.representation, "median": x.latency_us_median / 1e3,
                         "q1": np.nan, "q3": x.latency_us_p95 / 1e3, "max": np.nan, "n": x.n_timed_calls_total, "total": np.nan,
                         "source": "MEASURED in the 2026-10-31 resource benchmark on historical K-fold models with the same "
                                   "LR/RF settings and TCN architecture (not re-measured on the final LOSO models); q3 column = p95"})
            rows.append({"quantity": "inference peak working set after imports+model+inference (MB)", "model": x.model,
                         "representation": x.representation, "median": x.peak_working_set_mb_after_inference,
                         "q1": np.nan, "q3": np.nan, "max": np.nan, "n": x.n_models, "total": np.nan,
                         "source": "MEASURED, 2026-10-31 resource benchmark (historical K-fold models)"})
    fe = pd.read_csv(R / "table_feature_extraction.csv") if (R / "table_feature_extraction.csv").exists() else None
    if fe is not None:
        x = fe[(fe.n_channels == 18) & (fe.feature_group == "ALL")].iloc[0]
        for q, v, sd in [("EDF loading per 30-s epoch (ms)", x.edf_load_ms_per_window, np.nan),
                         ("band-pass filtering per 30-s epoch (ms)", x.filter_ms_per_window, x.filter_ms_per_window_sd),
                         ("feature extraction per 30-s epoch, 18 channels x 14 features (ms)", x.feat_ms_median, x.feat_ms_sd_within)]:
            rows.append({"quantity": q, "model": "-", "representation": "AVG and CW (identical: AVG averages the 252 CW features)",
                         "median": v, "q1": np.nan, "q3": x.feat_ms_p95 if "feature" in q else np.nan, "max": np.nan,
                         "n": x.n_timed_calls, "total": np.nan,
                         "source": "MEASURED, 2026-10-31 resource benchmark (10 recordings, single thread); q3 column = p95"})
    rows.append({"quantity": "peak working set of one outer fold, largest patient (chb04, CW, H30; LR+RF+TCN sequentially) (GB)",
                 "model": "LR/RF/TCN", "representation": "CW", "median": 0.88, "q1": np.nan, "q3": np.nan, "max": 0.88, "n": 1,
                 "total": np.nan, "source": "MEASURED, preflight probe 2026-11-01 (psutil peak_wset); not measured per configuration "
                                            "during the final run (unavailable)"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def metric_grid(pt, metrics, labels, fname, title, chance=None, ylim=None):
    """rows = metrics, columns = representation; x = horizon; per model: per-patient points, median + IQR."""
    import matplotlib.pyplot as plt
    rng = np.random.RandomState(0)
    fig, axes = plt.subplots(len(metrics), 2, figsize=(9, 2.7 * len(metrics)), squeeze=False, sharey="row")
    for i, (k, lab) in enumerate(zip(metrics, labels)):
        for j, r in enumerate(REPS):
            ax = axes[i][j]
            for mi, m in enumerate(MODELS):
                for hi, H in enumerate(HS):
                    v = pt[(pt.model == m) & (pt.representation == r) & (pt.horizon_min == H)][k].dropna()
                    x = hi + (mi - 1) * 0.25
                    ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=9, color=COLORS[m], alpha=0.3, lw=0)
                    ax.plot([x, x], [v.quantile(.25), v.quantile(.75)], color=COLORS[m], lw=2)
                    ax.scatter([x], [v.median()], s=36, color=COLORS[m], edgecolor="white", lw=1.2, zorder=3,
                               label=m if (hi == 0 and i == 0 and j == 0) else None)
            if chance is not None and k in chance:
                for hi, H in enumerate(HS):
                    c = pt[(pt.representation == r) & (pt.horizon_min == H)][chance[k]].median()
                    ax.plot([hi - 0.42, hi + 0.42], [c, c], color=INK2, lw=1, ls="--")
            ax.set_xticks(range(len(HS)), [f"H{H:02d} ({H} min)" for H in HS])
            if ylim and k in ylim:
                ax.set_ylim(*ylim[k])
            _style(ax)
            ax.set_title(f"{lab} - {REP_DIR[r]}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(lab, fontsize=8, color=INK2)
    axes[0][0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(title + f"\nDots: {pt.patient_id.nunique()} patients; large dot: median; bar: IQR" + ("; dashed: chance level (median)" if chance else ""),
                 fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(fig_dir() / fname, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return fname


def _lab_pos(model):
    """2026-11-16: RF labels left of the marker, LR/TCN right, so close RF/TCN points do not overprint."""
    return {"xytext": (-4, 3), "ha": "right"} if model == "RF" else {"xytext": (4, 3), "ha": "left"}


def fig_sens_fa(pooled, summ):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    mk = {"AVG": "o", "CW": "s"}
    for _, x in pooled.iterrows():
        axes[0].scatter(x.pooled_fa_per_hour, x.pooled_seizure_sensitivity, s=60, marker=mk[x.representation],
                        color=COLORS[x.model], edgecolor="white", lw=1)
        axes[0].annotate(f"H{x.horizon_min}", (x.pooled_fa_per_hour, x.pooled_seizure_sensitivity), fontsize=7,
                         color=INK2, textcoords="offset points", **_lab_pos(x.model))
    for _, x in summ.iterrows():
        axes[1].scatter(x.fa_per_hour_mean, x.sens_minus_chance_mean, s=60, marker=mk[x.representation],
                        color=COLORS[x.model], edgecolor="white", lw=1)
        axes[1].annotate(f"H{x.horizon_min}", (x.fa_per_hour_mean, x.sens_minus_chance_mean), fontsize=7, color=INK2,
                         textcoords="offset points", **_lab_pos(x.model))
    axes[1].axhline(0, color=INK2, lw=1, ls="--")
    axes[0].set(xlabel="false alarms per hour (pooled)", ylabel="seizure sensitivity, all eligible (pooled)",
                ylim=(0, 1.02))
    axes[1].set(xlabel="false alarms per hour (mean over patients)",
                ylabel="seizure sensitivity minus chance (mean over patients)")
    axes[0].set_title("Seizure sensitivity vs false alarms", fontsize=9)
    axes[1].set_title("Gain over a random predictor with the same alarm rate", fontsize=9)
    for ax in axes:
        _style(ax)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=COLORS[m], label=m) for m in MODELS] + \
        [Line2D([], [], marker=mk[r], ls="", color=INK2, mfc="none", label=REP_DIR[r]) for r in REPS]
    axes[0].legend(handles=h, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir() / "fig04_seizure_sensitivity_vs_false_alarms.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def fig_confusion(pooled):
    import matplotlib.pyplot as plt
    names = []
    for r in REPS:
        fig, axes = plt.subplots(3, 3, figsize=(8.4, 7.6))
        for i, m in enumerate(MODELS):
            for j, H in enumerate(HS):
                x = pooled[(pooled.model == m) & (pooled.representation == r) & (pooled.horizon_min == H)].iloc[0]
                M = np.array([[x.tn, x.fp], [x.fn, x.tp]], float)
                Mn = M / M.sum(axis=1, keepdims=True)
                ax = axes[i][j]
                ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
                for a in range(2):
                    for b in range(2):
                        ax.text(b, a, f"{int(M[a, b]):,}\n({Mn[a, b]:.1%})", ha="center", va="center", fontsize=8,
                                color="white" if Mn[a, b] > 0.6 else INK)
                ax.set_xticks([0, 1], ["INTERICTAL", "PREICTAL"], fontsize=7)
                ax.set_yticks([0, 1], ["INTERICTAL", "PREICTAL"], fontsize=7)
                ax.set_title(f"{m}, H{H:02d}", fontsize=9)
                if j == 0:
                    ax.set_ylabel("true class", fontsize=8)
                if i == 2:
                    ax.set_xlabel("predicted class (threshold 0.5)", fontsize=8)
        fig.suptitle(f"Pooled confusion matrices, {REP_DIR[r]} (counts summed over {int(pooled.n_patients.max())} patients; row-normalised %)", fontsize=9)
        fig.tight_layout()
        n = f"fig05_confusion_matrices_{REP_DIR[r]}.png"
        fig.savefig(fig_dir() / n, dpi=FIG_DPI, bbox_inches="tight")
        plt.close(fig)
        names.append(n)
    return names


def fig_patient_heatmap(pt):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#eb6834", "#f0efec", "#2a78d6"])
    cols = [(r, H, m) for r in REPS for H in HS for m in MODELS]
    pats = sorted(pt.patient_id.unique())
    M = np.array([[pt[(pt.patient_id == p) & (pt.representation == r) & (pt.horizon_min == H) & (pt.model == m)].roc_auc.iloc[0]
                   for (r, H, m) in cols] for p in pats])
    fig, ax = plt.subplots(figsize=(11, max(5.2, 0.32 * len(pats) + 1.6)))
    im = ax.imshow(M, cmap=cmap, vmin=0.2, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(cols)), [f"{REP_DIR[r][:3]} H{H} {m}" for r, H, m in cols], rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(pats)), pats, fontsize=8)
    for i in range(len(pats)):
        for j in range(len(cols)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color=INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("ROC-AUC (0.5 = chance, neutral grey)", fontsize=8)
    ax.set_title(f"Per-patient ROC-AUC for all 18 configurations ({len(pats)} patients; colour clipped to [0.2, 0.8], printed values exact)", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir() / "fig07_per_patient_roc_auc_heatmap.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def fig_time(P):
    import matplotlib.pyplot as plt
    fm = P.groupby(KEYS + ["patient_id", "fold"])["fit_sec"].first().reset_index()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    pos, labs = [], []
    for i, (m, r) in enumerate([(m, r) for m in MODELS for r in REPS]):
        v = fm[(fm.model == m) & (fm.representation == r)].fit_sec
        b = ax.boxplot([v], positions=[i], widths=0.55, patch_artist=True, showfliers=False)
        for patch in b["boxes"]:
            patch.set(facecolor=COLORS[m], alpha=0.35 if r == "AVG" else 0.75, edgecolor=COLORS[m])
        for med in b["medians"]:
            med.set(color=INK)
        pos.append(i); labs.append(f"{m}\n{REP_DIR[r]}")
    ax.set_yscale("log")
    ax.set_xticks(pos, labs, fontsize=7)
    ax.set_ylabel("seconds per outer-fold model (log scale)", fontsize=8)
    per_bar = sorted(set(fm.groupby(["model", "representation"]).size()))
    ax.set_title(f"Measured training + prediction time per outer fold (final LOSO run, "
                 f"{'/'.join(map(str, per_bar))} fold models per bar)", fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(fig_dir() / "fig08_training_time_per_fold.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def figures(P, pt, pooled, summ):
    import matplotlib
    matplotlib.use("Agg")
    f = []
    f.append(metric_grid(pt, ["roc_auc", "auc_pr"], ["ROC-AUC", "PR-AUC (average precision)"], "fig01_roc_auc_pr_auc.png",
                         "Discrimination per patient", chance={"auc_pr": "prevalence"}))
    f.append(metric_grid(pt, ["precision", "recall", "f1"], ["Precision (PREICTAL)", "Recall / sensitivity (PREICTAL)", "F1 (PREICTAL)"],
                         "fig02_precision_recall_f1.png", "Threshold metrics at 0.5 per patient", ylim={"precision": (0, 1), "recall": (0, 1), "f1": (0, 1)}))
    f.append(metric_grid(pt, ["balanced_accuracy", "mcc"], ["Balanced accuracy", "MCC"], "fig03_balanced_accuracy_mcc.png",
                         "Class-balanced threshold metrics per patient"))
    fig_sens_fa(pooled, summ); f.append("fig04_seizure_sensitivity_vs_false_alarms.png")
    f += fig_confusion(pooled)
    f.append(metric_grid(pt, ["seizure_sensitivity", "fa_per_hour"], ["Seizure sensitivity (all eligible)", "False alarms per hour"],
                         "fig06_per_patient_seizure_sensitivity_fa.png", "Event-level metrics per patient",
                         chance={"seizure_sensitivity": "chance_sensitivity"}))
    fig_patient_heatmap(pt); f.append("fig07_per_patient_roc_auc_heatmap.png")
    fig_time(P); f.append("fig08_training_time_per_fold.png")
    return f


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def ms(summ_row, k, nd=3):
    return (f"{fmt(summ_row[f'{k}_mean'], nd)} ± {fmt(summ_row[f'{k}_sd'], nd)} | {fmt(summ_row[f'{k}_median'], nd)} "
            f"[{fmt(summ_row[f'{k}_q1'], nd)}, {fmt(summ_row[f'{k}_q3'], nd)}]")


LAB = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "precision": "Precision (PREICTAL)",
       "recall": "Recall / sensitivity (PREICTAL)", "specificity": "Specificity (INTERICTAL)", "f1": "F1 (PREICTAL)",
       "macro_f1": "Macro-F1 (supplementary)", "mcc": "MCC (supplementary)", "roc_auc": "ROC-AUC",
       "auc_pr": "PR-AUC = average precision", "prevalence": "PR-AUC chance level = PREICTAL prevalence",
       "auc_pr_lift": "PR-AUC / prevalence (lift)"}


def config_section(m, r, H, pooled, summ, pt, S, res, figs):
    x = pooled[(pooled.model == m) & (pooled.representation == r) & (pooled.horizon_min == H)].iloc[0]
    s = summ[(summ.model == m) & (summ.representation == r) & (summ.horizon_min == H)].iloc[0]
    rel = "../../../results/figures/"
    L = [AUD_MARKER, "", "## Detailed evaluation (results audit)", "",
         "Recomputed from the saved out-of-fold predictions only (src/results_audit.py); no model was retrained.", "",
         "### Classification metrics (threshold 0.5)", "",
         f"Patient level = metric per patient over all of its test epochs, summarised across the {pt.patient_id.nunique()} patients. "
         "Pooled = one confusion matrix summed over all test epochs (counts summed, not averaged); pooled ROC-AUC / "
         "PR-AUC mix scores of different patient models and are supplementary.", "",
         "| metric | patient level: mean ± SD \\| median [IQR] | pooled |", "|---|---|---|"]
    for k in CLF:
        L.append(f"| {LAB[k]} | {ms(s, k)} | {fmt(x[f'pooled_{k}'])} |")
    L += ["", f"Pooled confusion matrix: TP {int(x.tp):,}, FP {int(x.fp):,}, TN {int(x.tn):,}, FN {int(x.fn):,} "
              f"({int(x.n):,} test epochs, {int(x.n_pos):,} PREICTAL).", "",
          "### Seizure forecasting metrics", "",
          f"Protocol: alarm = epoch probability >= 0.5; SPH 0, SOP = {H} min; false alarms = alarm onsets on INTERICTAL "
          f"epochs with a {H}-min refractory along contiguous recordings (gap <= 60 s, same fold).", "",
          "| quantity | value |", "|---|---|",
          f"| detected / eligible seizures (all) | {int(x.n_predicted)} / {int(x.n_seizures)} = {fmt(x.pooled_seizure_sensitivity)} |",
          f"| detected / eligible, fully observed preictal | {int(x.n_predicted_complete)} / {int(x.n_seizures_complete)} = {fmt(x.pooled_seizure_sensitivity_complete)} |",
          f"| detected / eligible, incomplete preictal | {int(x.n_predicted_incomplete)} / {int(x.n_seizures_incomplete)} = {fmt(x.pooled_seizure_sensitivity_incomplete)} |",
          f"| seizure sensitivity per patient: mean ± SD \\| median [IQR] | {ms(s, 'seizure_sensitivity')} |",
          f"| chance sensitivity per patient (random alarms at the same rate) | {ms(s, 'chance_sensitivity')} |",
          f"| sensitivity minus chance per patient | {ms(s, 'sens_minus_chance')} |",
          f"| false alarms / INTERICTAL hours (pooled) | {int(x.n_false_alarms)} / {fmt(x.interictal_hours, 1)} h = {fmt(x.pooled_fa_per_hour)} FA/h |",
          f"| FA/h per patient | {ms(s, 'fa_per_hour')} |",
          f"| time in warning, INTERICTAL (pooled) | {fmt(x.pooled_time_in_warning)} |",
          f"| total evaluated recording hours (all labeled test epochs) | {fmt(x.evaluated_hours, 1)} h |", "",
          "### Resources", "",
          f"- training + prediction, final run (measured): {int(x.fold_models)} outer-fold models, total {fmt(x.fit_sec_total, 0)} s",
          f"- inference latency, feature-extraction time and memory: see {out_rel()}/audit/resources.csv "
          "(historical benchmark measurements, labelled; peak memory of the final run per configuration: unavailable)", "",
          "### Paired tests involving this configuration (Wilcoxon, Holm within comparison family and metric)", "",
          "| comparison | metric | n | median diff | rank-biserial | p (Holm) |", "|---|---|---|---|---|---|"]
    q = S[(((S.family == "CW_vs_AVG") & (S.model == m) & (S.horizon_min == H)) |
           ((S.family == "model_pair") & (S.representation == r) & (S.horizon_min == H) & ((S.A == m) | (S.B == m)))) &
          S.metric.isin(["roc_auc", "auc_pr", "balanced_accuracy", "mcc", "seizure_sensitivity"])]
    for _, y in q.iterrows():
        L.append(f"| {y.A} vs {y.B} | {y.metric} | {int(y.n_patients)} | {fmt(y.median_diff_A_minus_B)} | "
                 f"{fmt(y.rank_biserial, 2)} | {fmt(y.p_holm)}{' *' if y['significant_holm_0.05'] else ''} |")
    L += ["", "### Figures", ""] + [f"- [{f}]({rel}{f})" for f in figs] + [
        "", f"Tables: {out_rel()}/audit/ (patient_metrics.csv, pooled_metrics.csv, summary_metrics.csv, "
            "statistical_tests_full.csv, completeness.csv, resources.csv).", ""]
    return L


def comparison_section(C, pooled, summ, S, res, figs, ver, fails):
    rel = "results/figures/"
    L = [AUD_MARKER, "", "## Comprehensive evaluation (results audit)", "",
         "All values recomputed from the saved out-of-fold predictions (src/results_audit.py); no retraining. "
         "Interpretation: [RESULTS_INTERPRETATION.md](RESULTS_INTERPRETATION.md).", "",
         "### Completeness", "",
         f"- configurations complete: {int(C.complete.sum())}/18; outer folds evaluated "
         f"{int(C.folds_evaluated.sum())}/{int(C.folds_expected.sum())} "
         f"({'/'.join(map(str, sorted(set(C.folds_expected))))} per configuration); failed folds: "
         f"{0 if fails.empty else len(fails)} (failed_folds.csv {'absent: none recorded' if fails.empty else 'present'}); "
         f"missing labels / scores: {int(C.labels_missing.sum())} / {int(C.scores_missing.sum())}",
         f"- existing statistical_tests.csv re-verified: {ver['n_compared']}/{ver['n_existing']} tests, max |diff| p = "
         f"{ver['max_abs_diff_p']:.1e}, Holm p = {ver['max_abs_diff_p_holm']:.1e}", "",
         f"### Patient-level means ({int(summ.n_patients.max()) if 'n_patients' in summ else 'all'} patients; "
         f"SD in {out_rel()}/audit/summary_metrics.csv)", "",
         "| rep | H | model | Acc | BA | Prec | Rec | Spec | F1 | MCC | ROC-AUC | PR-AUC | prev. | sz sens | chance | FA/h |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, s in summ.sort_values(["representation", "horizon_min", "model"]).iterrows():
        L.append(f"| {REP_DIR[s.representation]} | {s.horizon_min} | {s.model} | " + " | ".join(
            fmt(s[f"{k}_mean"]) for k in ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "mcc",
                                          "roc_auc", "auc_pr", "prevalence", "seizure_sensitivity", "chance_sensitivity",
                                          "fa_per_hour"]) + " |")
    L += ["", "### Pooled epoch-level confusion and event-level counts", "",
          "| rep | H | model | TP | FP | TN | FN | Acc | Prec | Rec | Spec | F1 | MCC | detected/eligible (all) | complete | incomplete | FA/h | time in warning | eval. h |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in pooled.sort_values(["representation", "horizon_min", "model"]).iterrows():
        L.append(f"| {REP_DIR[x.representation]} | {x.horizon_min} | {x.model} | {int(x.tp):,} | {int(x.fp):,} | {int(x.tn):,} | "
                 f"{int(x.fn):,} | " + " | ".join(fmt(x[f"pooled_{k}"]) for k in ["accuracy", "precision", "recall", "specificity", "f1", "mcc"]) +
                 f" | {int(x.n_predicted)}/{int(x.n_seizures)} | {int(x.n_predicted_complete)}/{int(x.n_seizures_complete)} | "
                 f"{int(x.n_predicted_incomplete)}/{int(x.n_seizures_incomplete)} | {fmt(x.pooled_fa_per_hour)} | "
                 f"{fmt(x.pooled_time_in_warning)} | {fmt(x.evaluated_hours, 0)} |")
    sig = S[S["significant_holm_0.05"]]
    L += ["", "### Statistically supported differences (Wilcoxon signed-rank, paired by patient, Holm within family x metric)", "",
          f"{len(sig)} of {int(S.p_wilcoxon.notna().sum())} tests significant at Holm-adjusted p < 0.05. Families: CW_vs_AVG "
          "(9 per metric), model_pair (18), horizon_pair (18; INTERICTAL sets identical across horizons, PREICTAL nested; "
          "PR-AUC compared as lift because prevalence changes with H).", "",
          "| family | model | rep | H / pair | metric | A vs B | n | mean diff | median diff | rank-biserial | p | p (Holm) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, y in sig.iterrows():
        L.append(f"| {y.family} | {y.model if isinstance(y.model, str) else ''} | {y.representation if isinstance(y.representation, str) else ''} | "
                 f"{'' if pd.isna(y.horizon_min) else int(y.horizon_min)} | {y.metric} | {y.A} vs {y.B} | {int(y.n_patients)} | "
                 f"{fmt(y.mean_diff_A_minus_B)} | {fmt(y.median_diff_A_minus_B)} | {fmt(y.rank_biserial, 2)} | {fmt(y.p_wilcoxon, 4)} | {fmt(y.p_holm, 4)} |")
    L += ["", "### Resources", "", "| quantity | model | representation | median | IQR / p95 | n | source |", "|---|---|---|---|---|---|---|"]
    for _, x in res.iterrows():
        L.append(f"| {x.quantity} | {x.model} | {x.representation} | {fmt(x['median'], 3)} | "
                 f"{fmt(x.q1, 3) + '-' + fmt(x.q3, 3) if np.isfinite(x.q1) else fmt(x.q3, 3)} | {int(x.n)} | {x.source} |")
    L += ["", "Unavailable (not measured, not estimated): per-configuration peak memory of the final run; inference "
              "latency of the final LOSO models themselves (historical models with identical settings were timed).", "",
          "### Figures", ""] + [f"- [{f}]({rel}{f})" for f in figs] + [""]
    return L


def _append(path, lines):
    t = path.read_text(encoding="utf-8")
    if AUD_MARKER in t:                       # replace an earlier audit section, never duplicate it
        t = t[:t.index(AUD_MARKER)].rstrip() + "\n"
    path.write_text(t.rstrip() + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main(regenerate_reports: bool = True):
    rte.guard_historical()
    t0 = time.time()
    if regenerate_reports:
        import final_reports
        final_reports.main()
    P, files = load()
    C, fails, n_files = completeness(P, files)
    pt = patient_table(P)
    pooled = pooled_table(P, pt)
    summ = summary_table(pt)
    S = statistics(pt)
    ver = verify_existing_tests(S)
    res = resources(P, pt)
    # consistency with thesis_report outputs (same functions, same predictions)
    old = pd.read_csv(rte.OUT / "seizure_metrics.csv")
    old = old[old.feature_group == "ALL"].merge(pt, on=KEYS + ["patient_id"], suffixes=("_o", ""))
    consistent = bool(len(old) == len(pt) and (old.n_false_alarms_o == old.n_false_alarms).all()
                      and (old.n_predicted_o == old.n_predicted).all())
    A = aud()
    C.to_csv(A / "completeness.csv", index=False)
    pt.to_csv(A / "patient_metrics.csv", index=False)
    pooled.to_csv(A / "pooled_metrics.csv", index=False)
    summ.to_csv(A / "summary_metrics.csv", index=False)
    S.to_csv(A / "statistical_tests_full.csv", index=False)
    res.to_csv(A / "resources.csv", index=False)
    figs = figures(P, pt, pooled, summ)
    for m in MODELS:
        for r in REPS:
            for H in HS:
                _append(rte.final_dir(r, H, m) / "report.md", config_section(m, r, H, pooled, summ, pt, S, res, figs))
    _append(rte.results_root() / "FINAL_COMPARISON.md", comparison_section(C, pooled, summ, S, res, figs, ver, fails))
    meta = {"created": rte.now(), "prediction_files": n_files, "prediction_rows_ALL": len(P),
            "configurations_complete": int(C.complete.sum()), "folds_evaluated": int(C.folds_evaluated.sum()),
            "failed_folds": 0 if fails.empty else len(fails), "seizure_metrics_consistent_with_thesis_report": consistent,
            "existing_tests_verification": ver, "n_tests": int(S.p_wilcoxon.notna().sum()),
            "n_significant_holm": int(S["significant_holm_0.05"].sum()), "figures": figs, "runtime_sec": round(time.time() - t0, 1),
            "retraining": False}
    (A / "audit_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    rte.log(f"results_audit: {meta['configurations_complete']}/18 complete, {meta['n_tests']} tests, "
            f"{meta['n_significant_holm']} Holm-significant, {len(figs)} figures")
    print(json.dumps(meta, indent=1))
    return meta


if __name__ == "__main__":
    main()
