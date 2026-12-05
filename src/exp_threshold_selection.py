"""
E1 — inner-LOSO threshold selection for LR and RF (IMPROVEMENT_PLAN.md, approved 2026-11-02).

For every patient, representation (AVG, CW), horizon and outer LOSO fold k:
  1. inner LOSO on the outer TRAIN portion only (run_thesis_experiments.inner_splits: each other outer
     fold = one seizure group + its seizure-free units, whole recordings); per inner fold the scaler
     is fit on inner TRAIN (same transform as run_fold) and the unchanged fixed-parameter model
     (make_model, same seed) predicts the held-out inner fold -> inner out-of-fold scores;
  2. thresholds chosen on these inner scores only (outer TEST labels/results never used):
       T1 = max inner balanced accuracy over all unique inner scores + 0.5 (ties -> higher threshold);
       T2 = max inner seizure sensitivity subject to inner FA/h <= 1.0 (tie: lower FA/h, then higher
            threshold; if infeasible: fewest FA/h). Exact over all unique inner scores: sensitivity
            changes only at each seizure's maximum score and the refractory FA count is non-increasing
            in the threshold, so the optimum is a seizure maximum, 0.5 or the top score.
  3. the thresholds are applied to the SAVED outer-test probabilities of the final baseline models
     (outputs/internal_data/predictions/main__*.parquet, read-only). No final model is retrained.
Evaluation uses the unchanged thesis_pipeline functions (seizure_metrics with the documented
protocol and completeness split). Output: outputs/internal_data/experiments/threshold_selection/,
outputs/IMPROVEMENTS/THRESHOLD_SELECTION.md, outputs/results/figures/improvements/.

  python src/exp_threshold_selection.py            # resumable: finished (patient, representation) parts are kept
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

import results_audit as ra
import run_thesis_experiments as rte
import thesis_pipeline as tp

MODELS, REPS, HS = ("LR", "RF"), ("AVG", "CW"), tuple(tp.HORIZONS)
POLICIES = ("0.5", "T1", "T2")
FA_BUDGET = 1.0
MIN_FREE_GB = 1.0   # LR/RF only: measured peak 0.37 GB on the largest fold (preflight probe) -> ~2.7x margin


def exp_dir():
    d = rte.OUT / "experiments" / "threshold_selection"
    (d / "parts").mkdir(parents=True, exist_ok=True)
    return d


def fig_dir():
    d = rte.OUTPUTS / "results" / "figures" / "improvements"
    d.mkdir(parents=True, exist_ok=True)
    return d


def log(msg):
    """Experiment log (the baseline experiment_run_log.md is never touched)."""
    line = f"- [{rte.now()}] {msg}"
    print(line, flush=True)
    with open(exp_dir() / "run_log.md", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def check_ram():
    import psutil
    a = psutil.virtual_memory().available / 2**30
    if a < MIN_FREE_GB:
        raise SystemExit(f"only {a:.2f} GB RAM available (< {MIN_FREE_GB} GB): stopping safely; completed parts are kept")
    return a


def scaled(X, mask):
    """Identical transform to run_fold: StandardScaler on mask rows, nan->0, clip to [-50, 50]."""
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X[mask])
    assert sc.n_samples_seen_ == int(mask.sum())
    return np.clip(np.nan_to_num(sc.transform(X), nan=0.0, posinf=0.0, neginf=0.0), -50, 50)


def inner_oof(ep, X, y, tr, model):
    usable, warns, n_groups = rte.inner_splits(ep, tr, y)
    score = np.full(len(y), np.nan)
    inner_fold = np.full(len(y), -1)
    for j, itr, va in usable:
        Xs = scaled(X, itr)                                       # inner TRAIN only
        clf = rte.make_model(model).fit(Xs[itr], y[itr])
        score[va] = clf.predict_proba(Xs[va])[:, list(clf.classes_).index(1)]
        inner_fold[va] = j
    return score, inner_fold, usable, warns, n_groups


def select_t1(s, y):
    cands = np.unique(np.r_[s, 0.5])
    s1, s0 = np.sort(s[y == 1]), np.sort(s[y == 0])
    P, N = len(s1), len(s0)
    tp_ = P - np.searchsorted(s1, cands, side="left")             # predicted positive: score >= threshold
    fp_ = N - np.searchsorted(s0, cands, side="left")
    ba = 0.5 * (tp_ / P + (N - fp_) / N)
    i = int(np.flatnonzero(ba >= ba.max() - 1e-12).max())         # ties -> higher threshold
    return float(cands[i]), float(ba[i]), len(cands)


def select_t2(frame, H):
    pre = frame[frame.y_true == 1]
    smax = pre.groupby("target_seizure_id")["score"].max().to_numpy()
    cands = np.unique(np.r_[smax, 0.5, frame["score"].max()])
    rows = []
    for c in cands:
        m = tp.seizure_metrics(frame.assign(y_pred=(frame["score"] >= c).astype(int)), H)
        rows.append({"thr": float(c), "sens": m["seizure_sensitivity"], "fah": m["fa_per_hour"]})
    R = pd.DataFrame(rows)
    feas = R[R.fah <= FA_BUDGET + 1e-12]
    if len(feas):
        pick = feas.sort_values(["sens", "fah", "thr"], ascending=[False, True, False]).iloc[0]
    else:
        pick = R.sort_values(["fah", "thr"], ascending=[True, False]).iloc[0]
    return float(pick.thr), float(pick.sens), float(pick.fah), bool(len(feas)), len(R)


def run_part(pid, rep, base):
    """Thresholds and thresholded test predictions for one (patient, representation)."""
    ep = pd.read_parquet(rte.CACHE / f"{pid}_epochs.parquet").sort_values(["rec_order", "epoch_idx"]).reset_index(drop=True)
    X = ep[tp.feature_columns(rep)].to_numpy(np.float64)
    K = int(ep["fold"].max()) + 1
    thr_rows, preds = [], []
    for H in HS:
        lab = f"label_h{H}"
        labeled = ep[lab].notna().to_numpy()
        y = (ep[lab] == "PREICTAL").astype(int).to_numpy()
        for k in range(K):
            tr = labeled & (ep["fold"] != k).to_numpy()
            te = labeled & (ep["fold"] == k).to_numpy()
            for m in MODELS:
                t0 = time.time()
                score, ifold, usable, warns, n_groups = inner_oof(ep, X, y, tr, m)
                assert not (np.isfinite(score) & te).any(), "outer TEST epoch received an inner score"
                ok = np.isfinite(score)
                row = {"patient_id": pid, "representation": rep, "horizon_min": H, "outer_fold": k, "model": m,
                       "n_seizure_groups_outer_train": n_groups, "n_inner_folds_used": len(usable),
                       "n_inner_scored": int(ok.sum()), "n_inner_scored_pre": int(y[ok].sum()), "n_outer_train": int(tr.sum()),
                       "warnings": " | ".join(warns + (["only 2 seizure groups in outer TRAIN: threshold from 2 inner groups"]
                                                       if n_groups == 2 else []))}
                if usable:
                    fr = ep.loc[ok, ["patient_id", "recording_id", "epoch_idx", "t_start_sec", "target_seizure_id",
                                     "rec_abs_start_sec", "rec_duration_sec"]].copy()
                    fr["y_true"], fr["score"], fr["fold"] = y[ok], score[ok], ifold[ok]   # fold = inner model (refractory streams)
                    t1, ba1, n1 = select_t1(score[ok], y[ok])
                    t2, s2, f2, feas, n2 = select_t2(fr, H)
                    row.update(thr_T1=t1, inner_ba_T1=ba1, n_candidates_T1=n1, thr_T2=t2, inner_sens_T2=s2,
                               inner_fah_T2=f2, T2_budget_met=feas, n_candidates_T2=n2, selection="inner_loso")
                else:
                    row.update(thr_T1=0.5, thr_T2=0.5, T2_budget_met=False, selection="fallback_0.5_no_usable_inner_fold")
                row["sec"] = time.time() - t0
                thr_rows.append(row)
                b = base[(base.model == m) & (base.horizon_min == H) & (base.fold == k)].copy()
                assert len(b) == int(te.sum()), (pid, rep, H, k, m)
                b["thr_T1"], b["thr_T2"] = row["thr_T1"], row["thr_T2"]
                b["y_pred_0.5"] = (b.y_prob >= 0.5).astype(int)
                b["y_pred_T1"] = (b.y_prob >= row["thr_T1"]).astype(int)
                b["y_pred_T2"] = (b.y_prob >= row["thr_T2"]).astype(int)
                assert (b["y_pred_0.5"] == b["y_pred"]).all(), "baseline predictions not reproduced at 0.5"
                preds.append(b.drop(columns=["y_pred", "info"]))
    return pd.DataFrame(thr_rows), pd.concat(preds, ignore_index=True)


def run_all():
    E = exp_dir()
    ds = pd.read_csv(rte.OUT / "dataset_summary.csv")
    pats = ds.loc[ds.status == "included", "patient_id"].tolist()
    t_all = time.time()
    for pid in pats:
        for rep in REPS:
            ft, fp = E / "parts" / f"thresholds__{pid}__{rep}.csv", E / "parts" / f"predictions__{pid}__{rep}.parquet"
            if ft.exists() and fp.exists():
                log(f"E1 skip existing {pid} {rep}")
                continue
            check_ram()
            t0 = time.time()
            base = pd.read_parquet(rte.OUT / "predictions" / f"main__{pid}__{rep}__ALL__LR-RF-TCN.parquet")
            base = base[base.model.isin(MODELS)]
            T, Pp = run_part(pid, rep, base)
            for df, f in ((Pp, fp), (T, ft)):                    # atomic writes (resume-safe)
                tmp = f.with_name(f.name + ".partial")
                (df.to_parquet(tmp, index=False) if f.suffix == ".parquet" else df.to_csv(tmp, index=False))
                os.replace(tmp, f)
            log(f"E1 {pid} {rep}: {len(T)} thresholds, {int((T.selection != 'inner_loso').sum())} fallback ({time.time() - t0:.0f}s)")
            del base, T, Pp
    return time.time() - t_all


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def conf_metrics(y, yp) -> dict:
    y, yp = np.asarray(y).astype(int), np.asarray(yp).astype(int)
    TP, FP = int(((yp == 1) & (y == 1)).sum()), int(((yp == 1) & (y == 0)).sum())
    TN, FN = int(((yp == 0) & (y == 0)).sum()), int(((yp == 0) & (y == 1)).sum())
    n, nan = TP + FP + TN + FN, float("nan")
    rec = TP / (TP + FN) if TP + FN else nan
    spec = TN / (TN + FP) if TN + FP else nan
    prec = TP / (TP + FP) if TP + FP else nan
    f1 = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else nan
    f1n = 2 * TN / (2 * TN + FN + FP) if (2 * TN + FN + FP) else nan
    den = np.sqrt(float(TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    return {"n": n, "tp": TP, "fp": FP, "tn": TN, "fn": FN, "accuracy": (TP + TN) / n if n else nan,
            "precision": prec, "recall": rec, "specificity": spec, "f1": f1, "macro_f1": np.nanmean([f1, f1n]),
            "balanced_accuracy": (rec + spec) / 2, "mcc": (TP * TN - FP * FN) / den if den > 0 else nan,
            "alarm_rate": float(yp.mean()) if n else nan}


def evaluate(E):
    P = pd.concat([pd.read_parquet(f) for f in sorted((E / "parts").glob("predictions__*.parquet"))], ignore_index=True)
    T = pd.concat([pd.read_csv(f) for f in sorted((E / "parts").glob("thresholds__*.csv"))], ignore_index=True)
    inv = pd.read_csv(rte.OUT / "seizure_inventory.csv")
    complete = {H: tp.complete_seizure_ids(inv, H) for H in HS}
    rows = []
    for (m, r, H, pid), g in P.groupby(["model", "representation", "horizon_min", "patient_id"]):
        auc = tp.epoch_metrics(g.y_true, g.y_prob)                   # threshold-free, identical for all policies
        for pol in POLICIES:
            gg = g.assign(y_pred=g[f"y_pred_{pol}"])
            s = tp.seizure_metrics(gg, H, complete=complete[H])
            rows.append({"model": m, "representation": r, "horizon_min": H, "patient_id": pid, "policy": pol,
                         **conf_metrics(gg.y_true, gg.y_pred), "roc_auc": auc["roc_auc"], "auc_pr": auc["auc_pr"],
                         **s, "sens_minus_chance": s["seizure_sensitivity"] - s["chance_sensitivity"]})
    pt = pd.DataFrame(rows)
    pooled = []
    for (m, r, H, pol), g in pt.groupby(["model", "representation", "horizon_min", "policy"]):
        c = conf_metrics(np.r_[np.ones(g.tp.sum() + g.fn.sum()), np.zeros(g.fp.sum() + g.tn.sum())],
                         np.r_[np.ones(g.tp.sum()), np.zeros(g.fn.sum()), np.ones(g.fp.sum()), np.zeros(g.tn.sum())])
        pooled.append({"model": m, "representation": r, "horizon_min": H, "policy": pol, **c,
                       "n_seizures": int(g.n_seizures.sum()), "n_predicted": int(g.n_predicted.sum()),
                       "n_seizures_complete": int(g.n_seizures_complete.sum()), "n_predicted_complete": int(g.n_predicted_complete.sum()),
                       "n_seizures_incomplete": int(g.n_seizures_incomplete.sum()), "n_predicted_incomplete": int(g.n_predicted_incomplete.sum()),
                       "n_false_alarms": int(g.n_false_alarms.sum()), "interictal_hours": float(g.interictal_hours.sum()),
                       "pooled_fa_per_hour": g.n_false_alarms.sum() / g.interictal_hours.sum(),
                       "pooled_seizure_sensitivity": g.n_predicted.sum() / g.n_seizures.sum(),
                       "mean_sens_minus_chance": g.sens_minus_chance.mean(), "mean_balanced_accuracy": g.balanced_accuracy.mean(),
                       "mean_mcc": g.mcc.mean(), "mean_f1": g.f1.mean(), "mean_fa_per_hour": g.fa_per_hour.mean(),
                       "mean_seizure_sensitivity": g.seizure_sensitivity.mean(), "mean_chance_sensitivity": g.chance_sensitivity.mean()})
    pooled = pd.DataFrame(pooled)
    st = []
    for metric in ["balanced_accuracy", "mcc", "f1", "recall", "specificity", "seizure_sensitivity", "sens_minus_chance", "fa_per_hour"]:
        for pol in ("T1", "T2"):
            st += ra.paired(pt, f"{pol}_vs_0.5", ["model", "representation", "horizon_min"], f"policy=='{pol}'",
                            "policy=='0.5'", metric, pol, "0.5")
    S = pd.DataFrame(st)
    S["p_holm"] = np.nan
    for _, idx in S.groupby(["family", "metric"]).groups.items():     # 12 tests (model x rep x H) per family x metric
        S.loc[idx, "p_holm"] = ra.holm(S.loc[idx, "p_wilcoxon"])
    S["significant_holm_0.05"] = S.p_holm < 0.05
    return P, T, pt, pooled, S


def figures(T, pt, pooled):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    F = fig_dir()
    out = []
    # 1. seizure sensitivity vs FA/h: arrows 0.5 -> T1 / T2
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    mk = {"AVG": "o", "CW": "s"}
    for ax, pol in zip(axes, ("T1", "T2")):
        for (m, r, H), g in pooled.groupby(["model", "representation", "horizon_min"]):
            a = g[g.policy == "0.5"].iloc[0]; b = g[g.policy == pol].iloc[0]
            ax.annotate("", (b.pooled_fa_per_hour, b.pooled_seizure_sensitivity), (a.pooled_fa_per_hour, a.pooled_seizure_sensitivity),
                        arrowprops=dict(arrowstyle="->", color=ra.COLORS[m], lw=1, alpha=0.7))
            ax.scatter(a.pooled_fa_per_hour, a.pooled_seizure_sensitivity, s=30, marker=mk[r], facecolor="none", edgecolor=ra.COLORS[m])
            ax.scatter(b.pooled_fa_per_hour, b.pooled_seizure_sensitivity, s=45, marker=mk[r], color=ra.COLORS[m], edgecolor="white")
            ax.annotate(f"H{H}", (b.pooled_fa_per_hour, b.pooled_seizure_sensitivity), fontsize=6.5, color=ra.INK2,
                        xytext=(3, 3), textcoords="offset points")
        ax.axvline(FA_BUDGET, color=ra.INK2, ls=":", lw=1)
        ax.set_xlabel("false alarms per hour (pooled)", fontsize=8)
        ax.set_title(f"0.5 (hollow) -> {pol} (filled)", fontsize=9)
        ra._style(ax)
    axes[0].set_ylabel("seizure sensitivity, all eligible (pooled)", fontsize=8)
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([], [], marker="o", ls="", color=ra.COLORS[m], label=m) for m in MODELS] +
                   [Line2D([], [], marker=mk[r], ls="", color=ra.INK2, mfc="none", label=ra.REP_DIR[r]) for r in REPS],
                   frameon=False, fontsize=8)
    fig.suptitle("E1: effect of inner-LOSO thresholds on the event-level operating point (dotted: 1 FA/h budget of T2)", fontsize=9)
    fig.tight_layout(); fig.savefig(F / "e1_fig1_sensitivity_vs_false_alarms.png", dpi=200); plt.close(fig)
    out.append("e1_fig1_sensitivity_vs_false_alarms.png")
    # 2. per-patient paired change vs 0.5
    metrics = [("balanced_accuracy", "balanced accuracy"), ("mcc", "MCC"), ("sens_minus_chance", "seizure sens. minus chance"),
               ("fa_per_hour", "false alarms / h")]
    fig, axes = plt.subplots(len(metrics), 2, figsize=(10, 2.5 * len(metrics)), squeeze=False)
    rng = np.random.RandomState(0)
    for i, (k, lab) in enumerate(metrics):
        for j, pol in enumerate(("T1", "T2")):
            ax = axes[i][j]
            pos, labs = [], []
            for c, (m, r, H) in enumerate([(m, r, H) for m in MODELS for r in REPS for H in HS]):
                a = pt[(pt.model == m) & (pt.representation == r) & (pt.horizon_min == H) & (pt.policy == "0.5")].set_index("patient_id")[k]
                b = pt[(pt.model == m) & (pt.representation == r) & (pt.horizon_min == H) & (pt.policy == pol)].set_index("patient_id")[k]
                d = (b - a).dropna()
                ax.scatter(c + rng.uniform(-.12, .12, len(d)), d, s=7, color=ra.COLORS[m], alpha=.35, lw=0)
                ax.scatter([c], [d.median()], s=26, color=ra.COLORS[m], edgecolor="white", zorder=3)
                pos.append(c); labs.append(f"{m} {r[:3]} {H}")
            ax.axhline(0, color=ra.INK2, lw=.8, ls="--")
            ax.set_xticks(pos, labs, rotation=70, fontsize=6)
            ax.set_title(f"{pol} minus 0.5: {lab}", fontsize=8.5)
            ra._style(ax)
    fig.suptitle("E1: per-patient paired change (dots: 13 patients; large dot: median)", fontsize=9)
    fig.tight_layout(); fig.savefig(F / "e1_fig2_per_patient_change.png", dpi=200); plt.close(fig)
    out.append("e1_fig2_per_patient_change.png")
    # 3. pooled confusion matrices for T1 and T2
    for pol in ("T1", "T2"):
        fig, axes = plt.subplots(4, 3, figsize=(8.4, 10))
        for i, (m, r) in enumerate([(m, r) for m in MODELS for r in REPS]):
            for j, H in enumerate(HS):
                x = pooled[(pooled.model == m) & (pooled.representation == r) & (pooled.horizon_min == H) & (pooled.policy == pol)].iloc[0]
                M = np.array([[x.tn, x.fp], [x.fn, x.tp]], float); Mn = M / M.sum(axis=1, keepdims=True)
                ax = axes[i][j]; ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
                for a_ in range(2):
                    for b_ in range(2):
                        ax.text(b_, a_, f"{int(M[a_, b_]):,}\n({Mn[a_, b_]:.1%})", ha="center", va="center", fontsize=7,
                                color="white" if Mn[a_, b_] > .6 else ra.INK)
                ax.set_xticks([0, 1], ["INTER", "PRE"], fontsize=7); ax.set_yticks([0, 1], ["INTER", "PRE"], fontsize=7)
                ax.set_title(f"{m} {ra.REP_DIR[r]} H{H:02d}", fontsize=8)
        fig.suptitle(f"E1 pooled confusion matrices, threshold {pol} (rows: true class; row-normalised %)", fontsize=9)
        fig.tight_layout(); n = f"e1_fig3_confusion_{pol}.png"; fig.savefig(F / n, dpi=200); plt.close(fig); out.append(n)
    # 4. selected thresholds
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, pol in zip(axes, ("T1", "T2")):
        data, labs, cols = [], [], []
        for m in MODELS:
            for r in REPS:
                data.append(T[(T.model == m) & (T.representation == r)][f"thr_{pol}"]); labs.append(f"{m}\n{ra.REP_DIR[r]}"); cols.append(ra.COLORS[m])
        b = ax.boxplot(data, patch_artist=True, showfliers=True, widths=.55, flierprops=dict(markersize=2))
        for patch, c in zip(b["boxes"], cols):
            patch.set(facecolor=c, alpha=.45, edgecolor=c)
        for med in b["medians"]:
            med.set(color=ra.INK)
        ax.axhline(.5, color=ra.INK2, ls="--", lw=.8)
        ax.set_xticklabels(labs, fontsize=7); ax.set_title(f"selected {pol} thresholds (165 outer folds per box)", fontsize=8.5)
        ra._style(ax)
    axes[0].set_ylabel("threshold on predicted probability", fontsize=8)
    fig.tight_layout(); fig.savefig(F / "e1_fig4_selected_thresholds.png", dpi=200); plt.close(fig)
    out.append("e1_fig4_selected_thresholds.png")
    return out


def write_report(E, T, pt, pooled, S, figs, meta):
    f3 = ra.fmt
    L = ["# E1 — Inner-LOSO threshold selection for LR and RF", "",
         f"*Generated {rte.now()} by src/exp_threshold_selection.py. Baseline outputs unchanged; thresholds chosen on inner "
         "out-of-fold scores of the outer TRAIN portion only and applied to the saved outer-test probabilities of the "
         "baseline models (no final model retrained).*", "",
         "## Procedure", "",
         "- Inner LOSO = `run_thesis_experiments.inner_splits` (every other outer fold = one validation seizure group with "
         "its seizure-free units; whole recordings); scaler fit on inner TRAIN; unchanged LR/RF (`make_model`, seed 42).",
         f"- T1: maximum inner balanced accuracy over all unique inner scores and 0.5 (ties -> higher threshold).",
         f"- T2: maximum inner seizure sensitivity with inner FA/h <= {FA_BUDGET} (documented alarm protocol; inner models "
         "treated as separate refractory streams); exact over all unique inner scores.",
         "- Applied once per outer fold to the saved test probabilities; ROC-AUC and PR-AUC are threshold-free and unchanged.",
         f"- Completeness: {meta['n_threshold_rows']} fold x model thresholds ({meta['n_expected_rows']} expected), "
         f"{meta['n_fallback']} fallbacks to 0.5 (no usable inner fold), outer TEST never scored by an inner model "
         "(asserted), baseline 0.5 predictions reproduced exactly (asserted). Failed folds: 0.",
         f"- T2 budget met on the inner data in {meta['t2_budget_met']}/{meta['n_threshold_rows']} folds. "
         f"Folds with only 2 seizure groups in outer TRAIN: {meta['n_two_groups']} (threshold from 2 inner groups).", "",
         "## Selected thresholds (median [IQR] over 165 outer folds)", "", "| model | rep | T1 | T2 |", "|---|---|---|---|"]
    for m in MODELS:
        for r in REPS:
            q = T[(T.model == m) & (T.representation == r)]
            L.append(f"| {m} | {ra.REP_DIR[r]} | {f3(q.thr_T1.median())} [{f3(q.thr_T1.quantile(.25))}, {f3(q.thr_T1.quantile(.75))}] | "
                     f"{f3(q.thr_T2.median())} [{f3(q.thr_T2.quantile(.25))}, {f3(q.thr_T2.quantile(.75))}] |")
    L += ["", "## Results per configuration (patient means; pooled counts)", "",
          "| model | rep | H | policy | BA | MCC | F1 | recall | spec. | detected/eligible | complete | sens - chance | FA/h (pooled) | TP | FP | TN | FN |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in pooled.sort_values(["model", "representation", "horizon_min", "policy"]).iterrows():
        L.append(f"| {x.model} | {ra.REP_DIR[x.representation]} | {x.horizon_min} | {x.policy} | {f3(x.mean_balanced_accuracy)} | "
                 f"{f3(x.mean_mcc)} | {f3(x.mean_f1)} | {f3(x.recall)} | {f3(x.specificity)} | {x.n_predicted}/{x.n_seizures} | "
                 f"{x.n_predicted_complete}/{x.n_seizures_complete} | {f3(x.mean_sens_minus_chance)} | {f3(x.pooled_fa_per_hour)} | "
                 f"{x.tp:,} | {x.fp:,} | {x.tn:,} | {x.fn:,} |")
    L += ["", "(recall/spec. = pooled; BA, MCC, F1, sens - chance = means over 13 patients.)", "",
          "## Paired tests vs 0.5 (Wilcoxon signed-rank by patient; Holm within each policy x metric family of 12)", "",
          "'higher'/'lower' = direction of the change, not quality (lower FA/h is better; higher is better for all other metrics).", "",
          "| policy | metric | significant (Holm) | of which higher | of which lower | median change range |", "|---|---|---|---|---|---|"]
    for (fam, met), g in S.groupby(["family", "metric"], sort=False):
        L.append(f"| {fam} | {met} | {int(g['significant_holm_0.05'].sum())}/12 | "
                 f"{int((g['significant_holm_0.05'] & (g.median_diff_A_minus_B > 0)).sum())} | "
                 f"{int((g['significant_holm_0.05'] & (g.median_diff_A_minus_B < 0)).sum())} | "
                 f"{f3(g.median_diff_A_minus_B.min())} to {f3(g.median_diff_A_minus_B.max())} |")
    sig = S[S["significant_holm_0.05"]]
    L += ["", "### All Holm-significant comparisons", "", "| policy | model | rep | H | metric | n | median diff | patients higher/lower | r | p (Holm) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, y in sig.iterrows():
        L.append(f"| {y.A} | {y.model} | {ra.REP_DIR[y.representation]} | {int(y.horizon_min)} | {y.metric} | {int(y.n_patients)} | "
                 f"{f3(y.median_diff_A_minus_B)} | {y.n_A_better}/{y.n_B_better} | {f3(y.rank_biserial, 2)} | {f3(y.p_holm, 4)} |")
    L += ["", "## Figures", ""] + [f"- [{f}](../results/figures/improvements/{f})" for f in figs] + [
        "", "## Files", "", "outputs/internal_data/experiments/threshold_selection/: thresholds.csv (per fold), "
        "patient_metrics.csv, pooled_metrics.csv, statistical_tests.csv, parts/ (per patient x representation, resumable).", ""]
    (rte.OUTPUTS / "IMPROVEMENTS").mkdir(exist_ok=True)
    (rte.OUTPUTS / "IMPROVEMENTS" / "THRESHOLD_SELECTION.md").write_text("\n".join(L), encoding="utf-8")


def main():
    rte.guard_historical()
    check_ram()
    E = exp_dir()
    run_sec = run_all()
    P, T, pt, pooled, S = evaluate(E)
    exp_rows = 2 * sum(int(k) for k in pd.read_csv(rte.OUT / "dataset_summary.csv").query("status=='included'").n_folds) * len(HS) * len(REPS)
    meta = {"created": rte.now(), "run_sec_this_session": round(run_sec, 1), "n_threshold_rows": len(T), "n_expected_rows": exp_rows,
            "n_fallback": int((T.selection != "inner_loso").sum()), "t2_budget_met": int(T.T2_budget_met.sum()),
            "n_two_groups": int((T.n_seizure_groups_outer_train == 2).sum()), "inner_fit_sec_total": float(T.sec.sum()),
            "n_tests": int(S.p_wilcoxon.notna().sum()), "n_significant_holm": int(S["significant_holm_0.05"].sum())}
    T.to_csv(E / "thresholds.csv", index=False); pt.to_csv(E / "patient_metrics.csv", index=False)
    pooled.to_csv(E / "pooled_metrics.csv", index=False); S.to_csv(E / "statistical_tests.csv", index=False)
    figs = figures(T, pt, pooled)
    write_report(E, T, pt, pooled, S, figs, meta)
    (E / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"E1 finished: {json.dumps(meta)}")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
