"""
E2 — spectral feature ablation for LR and RF (IMPROVEMENT_PLAN.md, approved 2026-11-02).

Same 13 patients, outer LOSO folds, horizons, preprocessing and labels as the baseline: the
unchanged runner (run_thesis_experiments.run_models -> run_fold: train-only scaling, fixed
hyperparameters, threshold 0.5) is called with the output folder redirected to
outputs/internal_data/experiments/feature_ablation/ and the baseline epoch cache read-only.
Groups (thesis_pipeline.FEATURE_GROUPS): TIME, SPEC, SPEC_REL, NO_DELTA, NO_THETA, NO_ALPHA, NO_BETA;
each is compared with the saved ALL-feature baseline predictions (read-only) on identical epochs.

  python src/exp_feature_ablation.py        # resumable (completed patient x representation x group files are skipped)
"""
from __future__ import annotations

import json
import shutil
import time

import numpy as np
import pandas as pd

import results_audit as ra
import run_thesis_experiments as rte
import thesis_pipeline as tp

GROUPS = ["TIME", "SPEC", "SPEC_REL", "NO_DELTA", "NO_THETA", "NO_ALPHA", "NO_BETA"]
MODELS, REPS, HS = ["LR", "RF"], ["AVG", "CW"], list(tp.HORIZONS)
BASE_OUT = rte.OUT                       # outputs/internal_data (baseline, read-only here)
MIN_FREE_GB = 1.0                        # LR/RF only: measured peak 0.37 GB on the largest fold
PRIMARY = ["roc_auc", "auc_pr_lift"]
SECONDARY = ["balanced_accuracy", "mcc", "seizure_sensitivity", "fa_per_hour"]


def exp_dir():
    d = BASE_OUT / "experiments" / "feature_ablation"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fig_dir():
    d = rte.OUTPUTS / "results" / "figures" / "improvements"
    d.mkdir(parents=True, exist_ok=True)
    return d


def check_ram():
    import psutil
    a = psutil.virtual_memory().available / 2**30
    if a < MIN_FREE_GB:
        raise SystemExit(f"only {a:.2f} GB RAM available (< {MIN_FREE_GB} GB): stopping safely; completed files are kept")
    return a


def run():
    E = exp_dir()
    for f in ("dataset_summary.csv", "seizure_inventory.csv"):        # copies (baseline files untouched)
        if not (E / f).exists():
            shutil.copy2(BASE_OUT / f, E / f)
    rte.OUT, rte.CACHE = E, BASE_OUT / "cache"                        # outputs redirected; cache only read
    ds = pd.read_csv(E / "dataset_summary.csv")
    pats = ds.loc[ds.status == "included", "patient_id"].tolist()
    t0 = time.time()
    for pid in pats:                                                  # RAM checked before every patient
        check_ram()
        rte.run_models([pid], MODELS, REPS, GROUPS, "ablation")
    rte.OUT, rte.CACHE = BASE_OUT, BASE_OUT / "cache"
    return time.time() - t0


def evaluate(E):
    A = pd.concat([pd.read_parquet(f) for f in sorted((E / "predictions").glob("ablation__*.parquet"))], ignore_index=True)
    B = pd.concat([pd.read_parquet(f) for f in sorted((BASE_OUT / "predictions").glob("main__*.parquet"))], ignore_index=True)
    B = B[B.model.isin(MODELS) & (B.feature_group == "ALL")]
    key = ["patient_id", "model", "representation", "horizon_min", "recording_id", "epoch_idx"]
    cov = []
    for g in GROUPS:
        a = A[A.feature_group == g]
        m = a.merge(B, on=key, how="outer", suffixes=("", "_all"), indicator=True)
        both = m._merge == "both"
        cov.append({"group": g, "n_ablation": len(a), "n_baseline_ALL": len(B), "n_matched": int(both.sum()),
                    "same_folds": bool((m.loc[both, "fold"] == m.loc[both, "fold_all"]).all()),
                    "same_labels": bool((m.loc[both, "y_true"] == m.loc[both, "y_true_all"]).all())})
    cov = pd.DataFrame(cov)
    cov["ok"] = (cov.n_matched == cov.n_ablation) & (cov.n_ablation == cov.n_baseline_ALL) & cov.same_folds & cov.same_labels
    inv = pd.read_csv(BASE_OUT / "seizure_inventory.csv")
    complete = {H: tp.complete_seizure_ids(inv, H) for H in HS}
    rows = []
    for (grp, m, r, H, pid), g in pd.concat([A, B]).groupby(["feature_group", "model", "representation", "horizon_min", "patient_id"]):
        c = ra.clf_metrics(g.y_true, g.y_prob)
        s = tp.seizure_metrics(g, H, complete=complete[H])
        rows.append({"group": grp, "model": m, "representation": r, "horizon_min": H, "patient_id": pid,
                     "n_features": len(tp.feature_columns(r, grp)), "n_folds": g.fold.nunique(),
                     **{k: c[k] for k in ["n", "n_pos", "tp", "fp", "tn", "fn"] + ra.CLF}, **s,
                     "sens_minus_chance": s["seizure_sensitivity"] - s["chance_sensitivity"],
                     "fit_sec_total": float(g.groupby("fold").fit_sec.first().sum())})
    pt = pd.DataFrame(rows)
    pooled = []
    for (grp, m, r, H), q in pt.groupby(["group", "model", "representation", "horizon_min"]):
        TP, FP, TN, FN = (int(q[k].sum()) for k in ("tp", "fp", "tn", "fn"))
        pooled.append({"group": grp, "model": m, "representation": r, "horizon_min": H, "tp": TP, "fp": FP, "tn": TN, "fn": FN,
                       "pooled_recall": TP / (TP + FN), "pooled_specificity": TN / (TN + FP),
                       "pooled_precision": TP / (TP + FP) if TP + FP else np.nan,
                       "detected": int(q.n_predicted.sum()), "eligible": int(q.n_seizures.sum()),
                       "pooled_fa_per_hour": q.n_false_alarms.sum() / q.interictal_hours.sum(),
                       **{f"mean_{k}": q[k].mean() for k in PRIMARY + SECONDARY + ["auc_pr", "f1", "sens_minus_chance"]},
                       "fit_sec_total": q.fit_sec_total.sum()})
    pooled = pd.DataFrame(pooled)
    st = []
    for g in GROUPS:
        for metric in PRIMARY + SECONDARY:
            st += ra.paired(pt[pt.group.isin([g, "ALL"])], f"{g}_vs_ALL", ["model", "representation", "horizon_min"],
                            f"group=='{g}'", "group=='ALL'", metric, g, "ALL")
    S = pd.DataFrame(st)
    S["p_holm_all_groups"] = np.nan                     # PRIMARY correction: one family per metric (7 groups x 12 = 84 tests)
    for _, idx in S.groupby("metric").groups.items():
        S.loc[idx, "p_holm_all_groups"] = ra.holm(S.loc[idx, "p_wilcoxon"])
    S["p_holm_within_group"] = np.nan                   # secondary: family = group x metric (12 tests)
    for _, idx in S.groupby(["family", "metric"]).groups.items():
        S.loc[idx, "p_holm_within_group"] = ra.holm(S.loc[idx, "p_wilcoxon"])
    S["significant"] = S.p_holm_all_groups < 0.05
    return A, pt, pooled, S, cov


def figures(pt, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    F = fig_dir()
    cmap = LinearSegmentedColormap.from_list("div", ["#eb6834", "#f0efec", "#2a78d6"])
    cols = [(m, r, H) for m in MODELS for r in REPS for H in HS]
    out = []
    npat = pt.patient_id.nunique()                  # 2026-11-16: counts from the data (were hard-coded "13", "84")
    ntest = int(S[S.metric == "roc_auc"].p_wilcoxon.notna().sum())
    for metric, lab, lim in (("roc_auc", "ROC-AUC", 0.08), ("auc_pr_lift", "PR-AUC lift (AP / prevalence)", 1.5)):
        M = np.full((len(GROUPS), len(cols)), np.nan); mark = np.full(M.shape, "", dtype=object)
        for i, g in enumerate(GROUPS):
            for j, (m, r, H) in enumerate(cols):
                y = S[(S.family == f"{g}_vs_ALL") & (S.metric == metric) & (S.model == m) & (S.representation == r) & (S.horizon_min == H)].iloc[0]
                M[i, j] = y.mean_diff_A_minus_B
                mark[i, j] = "*" if y.p_holm_all_groups < .05 else ("+" if y.p_holm_within_group < .05 else "")
        fig, ax = plt.subplots(figsize=(10, 4))
        im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.3f}{mark[i, j]}", ha="center", va="center", fontsize=6.5, color=ra.INK)
        ax.set_xticks(range(len(cols)), [f"{m} {ra.REP_DIR[r][:3]} H{H}" for m, r, H in cols], rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(GROUPS)), [f"{g} - ALL" for g in GROUPS], fontsize=8)
        cb = fig.colorbar(im, ax=ax, shrink=.85); cb.set_label(f"mean paired difference in {lab}", fontsize=8)
        ax.set_title(f"E2: change in {lab} versus ALL features ({npat} patients; * Holm over all {ntest} tests, + Holm within group, p < 0.05)", fontsize=8.5)
        fig.tight_layout(); n = f"e2_fig_{'1' if metric == 'roc_auc' else '2'}_delta_{metric}.png"; fig.savefig(F / n, dpi=ra.FIG_DPI, bbox_inches="tight"); plt.close(fig); out.append(n)
    # per-patient delta ROC-AUC distributions per group (all 12 configurations)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    rng = np.random.RandomState(0)
    base = pt[pt.group == "ALL"].set_index(["model", "representation", "horizon_min", "patient_id"]).roc_auc
    for i, g in enumerate(GROUPS):
        for mi, m in enumerate(MODELS):
            q = pt[(pt.group == g) & (pt.model == m)].set_index(["model", "representation", "horizon_min", "patient_id"]).roc_auc
            d = (q - base.reindex(q.index)).dropna()
            x = i + (mi - .5) * .3
            ax.scatter(x + rng.uniform(-.07, .07, len(d)), d, s=5, color=ra.COLORS[m], alpha=.3, lw=0)
            ax.plot([x, x], [d.quantile(.25), d.quantile(.75)], color=ra.COLORS[m], lw=2)
            ax.scatter([x], [d.median()], s=30, color=ra.COLORS[m], edgecolor="white", zorder=3, label=m if i == 0 else None)
    ax.axhline(0, color=ra.INK2, ls="--", lw=.8)
    ax.set_xticks(range(len(GROUPS)), GROUPS, fontsize=8); ax.set_ylabel("ROC-AUC(group) - ROC-AUC(ALL)", fontsize=8)
    ax.set_title(f"E2: per-patient ROC-AUC change ({npat} patients x 2 representations x 3 horizons per model; median, IQR)", fontsize=8.5)
    ax.legend(frameon=False, fontsize=8); ra._style(ax)
    fig.tight_layout(); fig.savefig(F / "e2_fig_3_per_patient_delta_roc_auc.png", dpi=ra.FIG_DPI, bbox_inches="tight"); plt.close(fig)
    out.append("e2_fig_3_per_patient_delta_roc_auc.png")
    return out


DEFS = {
    "ALL": "all 14: std, var, rms, delta, theta, alpha, beta, rel_delta, rel_theta, rel_alpha, rel_beta, theta_alpha_ratio, delta_beta_ratio, entropy",
    "TIME": "std, var, rms (amplitude; var = std^2, rms ~ std after band-pass)",
    "SPEC": "11 spectral: 4 absolute band powers, 4 relative powers, 2 ratios, spectral entropy (no amplitude statistics)",
    "SPEC_REL": "rel_delta, rel_theta, rel_alpha, rel_beta, theta_alpha_ratio, delta_beta_ratio (amplitude-invariant spectral shape)",
    "NO_DELTA": "ALL minus {delta, rel_delta, delta_beta_ratio}",
    "NO_THETA": "ALL minus {theta, rel_theta, theta_alpha_ratio}",
    "NO_ALPHA": "ALL minus {alpha, rel_alpha, theta_alpha_ratio}",
    "NO_BETA": "ALL minus {beta, rel_beta, delta_beta_ratio}"}


def write_report(pt, pooled, S, cov, figs, meta):
    f3 = ra.fmt
    L = ["# E2 — Spectral feature ablation for LR and RF", "",
         f"*Generated {rte.now()} by src/exp_feature_ablation.py. Baseline (ALL) predictions reused read-only; every group "
         "evaluated on identical patients, outer LOSO folds, horizons, epochs, labels and fixed hyperparameters (threshold 0.5).*", "",
         "## Feature definitions (per channel; Welch PSD, 2-s segments, 0.5-40 Hz band-pass)", "",
         "Bands: delta 0.5-4, theta 4-8, alpha 8-13, beta 13-30 Hz; relative power = band / (delta+theta+alpha+beta); "
         "entropy over 1-40 Hz. CHANNEL_WISE = the group's features for each of the 18 bipolar channels (18 x n); AVG = the "
         "same feature names computed on channel-averaged quantities (band powers and entropy averaged over channels, relative "
         "powers and ratios from the averaged band powers, std/var/rms over the flattened all-channel epoch) - the group "
         "selection is applied to the same feature names in both representations.", "",
         "| group | features | AVG columns | CW columns |", "|---|---|---|---|"]
    for g in ["ALL"] + GROUPS:
        L.append(f"| {g} | {DEFS[g]} | {len(tp.feature_columns('AVG', g))} | {len(tp.feature_columns('CW', g))} |")
    L += ["", "**Exclusion caveat (NO_<band>).** These groups remove the band's *explicit* features only. Its information is "
              "partly retained: the remaining relative powers equal 1 - rel_<band> in sum (so rel_<band> is linearly recoverable), "
              "std/var/rms measure total power including the band, and entropy spans 1-40 Hz. A null effect therefore means "
              "'the explicit band features are dispensable given the rest', not 'the band carries no information'.", "",
          "## Completeness", "",
          f"- runs: {meta['n_prediction_files']} prediction files (expected {meta['n_expected_files']}); failed folds: {meta['failed_folds']}; "
          f"runtime {meta['run_sec']:.0f} s this session.",
          "- coverage vs ALL baseline (same epochs, folds and labels): " +
          ", ".join(f"{r.group} {'OK' if r.ok else 'MISMATCH'}" for r in cov.itertuples()), "",
          "## Primary metrics: paired change versus ALL (mean over 13 patients)", "",
          "Wilcoxon signed-rank paired by patient. **Primary Holm family = one metric across all 84 group x model x "
          "representation x horizon comparisons** (*); secondary Holm within each group's 12 comparisons (+).", "",
          "| group | model | rep | H | ROC-AUC ALL -> group | diff | patients higher/lower | PR-AUC lift ALL -> group | diff | patients higher/lower |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for g in GROUPS:
        for m in MODELS:
            for r in REPS:
                for H in HS:
                    a = S[(S.family == f"{g}_vs_ALL") & (S.model == m) & (S.representation == r) & (S.horizon_min == H)].set_index("metric")
                    def cell(k):
                        y = a.loc[k]
                        mk = "*" if y.p_holm_all_groups < .05 else ("+" if y.p_holm_within_group < .05 else "")
                        return f"{f3(y.mean_B)} -> {f3(y.mean_A)} | {y.mean_diff_A_minus_B:+.3f}{mk} | {y.n_A_better}/{y.n_B_better}"
                    L.append(f"| {g} | {m} | {ra.REP_DIR[r]} | {H} | {cell('roc_auc')} | {cell('auc_pr_lift')} |")
    L += ["", "## Summary of statistical results", "", "| group | metric | significant, primary Holm (of 12) | of which higher | significant, within-group Holm | mean diff range |",
          "|---|---|---|---|---|---|"]
    for (fam, met), q in S.groupby(["family", "metric"], sort=False):
        L.append(f"| {fam.replace('_vs_ALL', '')} | {met} | {int(q.significant.sum())} | {int((q.significant & (q.mean_diff_A_minus_B > 0)).sum())} | "
                 f"{int((q.p_holm_within_group < .05).sum())} | {q.mean_diff_A_minus_B.min():+.3f} to {q.mean_diff_A_minus_B.max():+.3f} |")
    L += ["", "## Pooled confusion matrices and event-level metrics (threshold 0.5)", "",
          "| group | model | rep | H | TP | FP | TN | FN | recall | spec. | detected/eligible | FA/h | sens - chance (mean) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in pooled.sort_values(["model", "representation", "horizon_min", "group"]).iterrows():
        L.append(f"| {x.group} | {x.model} | {ra.REP_DIR[x.representation]} | {x.horizon_min} | {x.tp:,} | {x.fp:,} | {x.tn:,} | {x.fn:,} | "
                 f"{f3(x.pooled_recall)} | {f3(x.pooled_specificity)} | {x.detected}/{x.eligible} | {f3(x.pooled_fa_per_hour)} | {f3(x.mean_sens_minus_chance)} |")
    L += ["", "## Figures", ""] + [f"- [{f}](../results/figures/improvements/{f})" for f in figs] + [
        "", "## Files", "", "outputs/internal_data/experiments/feature_ablation/: predictions/ablation__*.parquet, patient_metrics.csv, "
        "pooled_metrics.csv, statistical_tests.csv, coverage_vs_ALL.csv, experiment_run_log.md, meta.json.", ""]
    (rte.OUTPUTS / "IMPROVEMENTS").mkdir(exist_ok=True)
    (rte.OUTPUTS / "IMPROVEMENTS" / "FEATURE_ABLATION.md").write_text("\n".join(L), encoding="utf-8")


def main():
    rte.guard_historical()
    check_ram()
    E = exp_dir()
    run_sec = run()
    A, pt, pooled, S, cov = evaluate(E)
    ff = E / "failed_folds.csv"
    n_inc = int((pd.read_csv(E / "dataset_summary.csv").status == "included").sum())
    meta = {"created": rte.now(), "run_sec": round(run_sec, 1),
            "n_prediction_files": len(list((E / "predictions").glob("ablation__*.parquet"))),
            "n_expected_files": n_inc * len(REPS) * len(GROUPS),
            "failed_folds": len(pd.read_csv(ff)) if ff.exists() else 0, "coverage_ok": bool(cov.ok.all()),
            "n_tests": int(S.p_wilcoxon.notna().sum()), "n_significant_primary": int(S.significant.sum()),
            "n_significant_within_group": int((S.p_holm_within_group < .05).sum())}
    pt.to_csv(E / "patient_metrics.csv", index=False); pooled.to_csv(E / "pooled_metrics.csv", index=False)
    S.to_csv(E / "statistical_tests.csv", index=False); cov.to_csv(E / "coverage_vs_ALL.csv", index=False)
    figs = figures(pt, S)
    write_report(pt, pooled, S, cov, figs, meta)
    (E / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
