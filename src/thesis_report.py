"""
Phase 5: metrics, statistics, tables and figures for the current output folder
run_thesis_experiments.OUT (outputs/internal_data/ since the 2026-11-01 reorganization;
the readable per-model report.md files are written afterwards by final_reports.py).
Reads predictions/main__*.parquet (out-of-fold predictions; every labeled epoch of an
included patient is tested exactly once per model/representation/group/horizon).
"""
from __future__ import annotations

import glob
import json
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import thesis_pipeline as tp
from run_thesis_experiments import OUT, log

# Validated default categorical palette (dataviz skill, slots 1-3 in fixed order)
MODEL_COLORS = {"LR": "#2a78d6", "RF": "#eb6834", "TCN": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
KEYS = ["patient_id", "model", "representation", "feature_group", "horizon_min"]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def load_predictions(tag="main"):
    files = sorted(glob.glob(str(OUT / "predictions" / f"{tag}__*.parquet")))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
    tmp = np.empty(m); tmp[idx] = adj
    out[ok] = tmp
    return out


def wilcoxon_rows(pm, family, a_sel, b_sel, by, metric):
    from scipy.stats import wilcoxon
    rows = []
    for key, g in pm.groupby(by):
        A = g.query(a_sel).set_index("patient_id")[metric]
        B = g.query(b_sel).set_index("patient_id")[metric]
        j = A.dropna().index.intersection(B.dropna().index)
        d = (A[j] - B[j]).to_numpy()
        p = np.nan
        if len(j) >= 5 and np.any(d != 0):
            p = float(wilcoxon(A[j], B[j], zero_method="wilcox").pvalue)
        rows.append({"family": family, **dict(zip(by, key if isinstance(key, tuple) else (key,))),
                     "metric": metric, "A": a_sel, "B": b_sel, "n_patients": len(j),
                     "median_A": float(A[j].median()) if len(j) else np.nan,
                     "median_B": float(B[j].median()) if len(j) else np.nan,
                     "median_diff_A_minus_B": float(np.median(d)) if len(j) else np.nan,
                     "n_A_better": int((d > 0).sum()), "p_wilcoxon": p})
    return rows


def main(tag="main"):
    P = load_predictions(tag)
    if P.empty:
        log("report: no predictions found"); return
    (OUT / "figures").mkdir(exist_ok=True)
    (OUT / "confusion_matrices").mkdir(exist_ok=True)
    log(f"report[{tag}]: {len(P)} prediction rows, patients={P['patient_id'].nunique()}")

    # ---------- coverage: every labeled epoch tested exactly once, same epochs for every model ----------
    from run_thesis_experiments import CACHE
    cov = []
    for pid, gp in P.groupby("patient_id"):
        ep = pd.read_parquet(CACHE / f"{pid}_epochs.parquet", columns=["recording_id", "epoch_idx", "fold"] +
                             [f"label_h{H}" for H in tp.HORIZONS])
        for key, g in gp.groupby(KEYS[1:]):
            H = key[-1]
            want = ep[ep[f"label_h{H}"].notna()]
            dup = int(g.duplicated(["recording_id", "epoch_idx"]).sum())
            got = set(zip(g.recording_id, g.epoch_idx))
            exp = set(zip(want.recording_id, want.epoch_idx))
            fold_ok = bool((g.merge(want, on=["recording_id", "epoch_idx"], suffixes=("", "_c"))
                            .eval("fold == fold_c")).all())
            cov.append({"patient_id": pid, **dict(zip(KEYS[1:], key)), "n_pred": len(g), "n_labeled": len(exp),
                        "duplicates": dup, "missing": len(exp - got), "unexpected": len(got - exp),
                        "fold_matches_manifest": fold_ok})
    cov = pd.DataFrame(cov)
    cov["ok"] = (cov.duplicates == 0) & (cov.missing == 0) & (cov.unexpected == 0) & cov.fold_matches_manifest
    cov.to_csv(OUT / "prediction_coverage_check.csv", index=False)
    log(f"report: prediction coverage check {int(cov.ok.sum())}/{len(cov)} configurations OK")

    # ---------- per-seizure preictal completeness (seizure_inventory.csv from prepare) ----------
    inv_p = OUT / "seizure_inventory.csv"
    inv = pd.read_csv(inv_p) if inv_p.exists() else None
    complete = {H: (tp.complete_seizure_ids(inv, H) if inv is not None and f"incomplete_observation_h{H}" in inv
                    else None) for H in tp.HORIZONS}
    if any(v is None for v in complete.values()):
        log("report: seizure_inventory.csv without completeness flags -> complete/incomplete split reported as NaN")

    # ---------- epoch metrics per patient (pooled out-of-fold) and per fold ----------
    rows, frows, srows, erows = [], [], [], []
    for key, g in P.groupby(KEYS):
        m = tp.epoch_metrics(g["y_true"], g["y_prob"])
        rows.append({**dict(zip(KEYS, key)), "n_folds": g["fold"].nunique(), **m})
        s = tp.seizure_metrics(g, key[-1], complete=complete[key[-1]])
        srows.append({**dict(zip(KEYS, key)), **s})
        erows.append(tp.seizure_events(g, complete[key[-1]]).assign(**dict(zip(KEYS, key))))
        for k, gf in g.groupby("fold"):
            mf = tp.epoch_metrics(gf["y_true"], gf["y_prob"])
            frows.append({**dict(zip(KEYS, key)), "fold": k, **mf,
                          "flag": "" if mf["both_classes"] else "test fold lacks a class: AUC/AUC-PR/BA undefined"})
    pm = pd.DataFrame(rows)
    pm["auc_pr_chance"] = pm["prevalence"]
    pm["auc_pr_lift"] = pm["auc_pr"] / pm["prevalence"]
    pm.to_csv(OUT / "model_metrics.csv", index=False)
    pd.DataFrame(frows).to_csv(OUT / "fold_metrics.csv", index=False)
    sm = pd.DataFrame(srows)
    sm.to_csv(OUT / "seizure_metrics.csv", index=False)
    ev = pd.concat(erows, ignore_index=True) if erows else pd.DataFrame()
    if inv is not None and len(ev):     # per-seizure availability next to each detection result
        av = inv[["seizure_id"] + [c for c in inv.columns if c.startswith(("available_preictal_min_h", "missing_reasons_h"))]]
        ev = ev.merge(av, on="seizure_id", how="left")
    ev.to_csv(OUT / "seizure_events.csv", index=False)

    # ---------- across-patient summary (macro: each patient weighs equally) ----------
    agg = {}
    for c in ["roc_auc", "auc_pr", "auc_pr_chance", "balanced_accuracy", "recall", "specificity", "precision", "f1"]:
        agg[f"{c}_mean"] = (c, "mean"); agg[f"{c}_sd"] = (c, "std"); agg[f"{c}_median"] = (c, "median")
    summ = pm.groupby(KEYS[1:]).agg(n_patients=("patient_id", "nunique"), **agg).reset_index()
    ssum = sm.groupby(KEYS[1:]).agg(n_seizures=("n_seizures", "sum"), n_predicted=("n_predicted", "sum"),
                                    seizure_sensitivity_mean=("seizure_sensitivity", "mean"),
                                    n_seizures_complete=("n_seizures_complete", "sum"),
                                    n_predicted_complete=("n_predicted_complete", "sum"),
                                    n_seizures_incomplete=("n_seizures_incomplete", "sum"),
                                    n_predicted_incomplete=("n_predicted_incomplete", "sum"),
                                    chance_sensitivity_mean=("chance_sensitivity", "mean"),
                                    fa_per_hour_mean=("fa_per_hour", "mean"), fa_per_hour_median=("fa_per_hour", "median"),
                                    time_in_warning_mean=("time_in_warning_interictal", "mean")).reset_index()
    summ = summ.merge(ssum, on=KEYS[1:], how="left")
    summ.to_csv(OUT / "model_summary.csv", index=False)

    # ---------- confusion matrices (summed over patients) ----------
    cm = pm.groupby(KEYS[1:])[["tp", "fp", "tn", "fn"]].sum().reset_index()
    cm.to_csv(OUT / "confusion_matrices" / "confusion_matrices_summed_over_patients.csv", index=False)
    pm[KEYS + ["tp", "fp", "tn", "fn"]].to_csv(OUT / "confusion_matrices" / "confusion_matrices_per_patient.csv", index=False)
    main_cm = cm[cm["feature_group"] == "ALL"]
    models = [m for m in ["LR", "RF", "TCN"] if m in set(main_cm["model"])]
    for rep in ["AVG", "CW"]:
        fig, axes = plt.subplots(len(models), 3, figsize=(8, 2.6 * len(models)), squeeze=False)
        for i, m in enumerate(models):
            for j, H in enumerate(tp.HORIZONS):
                ax = axes[i][j]
                r = main_cm[(main_cm.model == m) & (main_cm.representation == rep) & (main_cm.horizon_min == H)]
                if r.empty:
                    ax.axis("off"); continue
                r = r.iloc[0]
                M = np.array([[r.tn, r.fp], [r.fn, r.tp]], float)
                Mn = M / M.sum(axis=1, keepdims=True)
                ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
                for a in range(2):
                    for b in range(2):
                        ax.text(b, a, f"{int(M[a, b])}\n({Mn[a, b]:.2f})", ha="center", va="center", fontsize=8,
                                color="white" if Mn[a, b] > 0.6 else INK)
                ax.set_xticks([0, 1], ["INTER", "PRE"], fontsize=7); ax.set_yticks([0, 1], ["INTER", "PRE"], fontsize=7)
                ax.set_title(f"{m} {rep} H={H}", fontsize=9, color=INK)
                if j == 0: ax.set_ylabel("true", fontsize=8)
                if i == len(models) - 1: ax.set_xlabel("predicted (thr 0.5)", fontsize=8)
        fig.suptitle(f"Confusion matrices, summed over patients ({rep}, ALL features); row-normalized in brackets", fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / "confusion_matrices" / f"confusion_{rep}_ALL.png", dpi=150)
        plt.close(fig)

    # ---------- statistics ----------
    st = []
    allf = pm[pm.feature_group == "ALL"]
    for metric in ["roc_auc", "auc_pr"]:
        st += wilcoxon_rows(allf, "CW_vs_AVG", "representation=='CW'", "representation=='AVG'", ["model", "horizon_min"], metric)
        for a, b in combinations(models, 2):
            st += wilcoxon_rows(allf, "model_pair", f"model=='{a}'", f"model=='{b}'", ["representation", "horizon_min"], metric)
        grp = pm[pm.model.isin(["LR", "RF"])]
        if grp.feature_group.nunique() > 1:
            for a, b in [("SPEC", "TIME"), ("ALL", "SPEC"), ("ALL", "TIME")]:
                st += wilcoxon_rows(grp, "feature_group", f"feature_group=='{a}'", f"feature_group=='{b}'",
                                    ["model", "representation", "horizon_min"], metric)
    st = pd.DataFrame(st)
    if not st.empty:
        st["p_holm"] = np.nan
        for (fam, met), idx in st.groupby(["family", "metric"]).groups.items():
            st.loc[idx, "p_holm"] = holm(st.loc[idx, "p_wilcoxon"])
    st.to_csv(OUT / "statistical_tests.csv", index=False)

    figures(pm, sm, models)
    write_config(P)
    log(f"report[{tag}]: wrote model_metrics, fold_metrics, seizure_metrics, model_summary, statistical_tests, figures")


def write_config(P):
    import sklearn, torch, scipy
    import run_thesis_experiments as R
    import chbmit_pipeline as cp
    lr, rf = R.make_model("LR"), R.make_model("RF")
    cfg = {
        "created": R.now(), "dataset": "CHB-MIT Scalp EEG v1.0.0 (PhysioNet)",
        "preprocessing": {"filter_hz": [cp.FILTER_LOW_HZ, cp.FILTER_HIGH_HZ], "epoch_sec": cp.EPOCH_SEC,
                          "overlap": cp.EPOCH_OVERLAP, "channels_18_bipolar": tp.CHANNELS, "features_14": tp.FEATURES,
                          "source": "outputs/chbmit_multipatient_v1/checkpoints (chbmit_pipeline.py)"},
        "labels": {"horizons_min": list(tp.HORIZONS), "postictal_and_interictal_distance_min": tp.EXCLUSION_MIN,
                   "observed_context_guard_min": tp.GUARD_MIN,
                   "contiguity_gap_tolerance_sec": cp.CONTIGUITY_GAP_TOLERANCE_SEC,
                   "distances": "patient timeline (summary clock times, all annotated seizures); "
                                "within-recording only when no clock time exists"},
        "splitting": {"unit": "recording, or connected block of recordings sharing a 30-min peri-ictal interval (P1)",
                      "scheme": tp.SPLIT_SCHEME,
                      "min_seizure_units": tp.MIN_SEIZURE_UNITS, "min_interictal_hours": cp.MIN_INTERICTAL_HOURS,
                      "test_balancing": "none (natural distribution)", "same_folds_for_all_horizons_models_features": True},
        "scaling": "StandardScaler fit on TRAIN labeled epochs of the fold only; z clipped to [-50, 50]",
        "threshold": 0.5, "hyperparameter_tuning": "none (fixed a priori)",
        "models": {"LR": lr.get_params(), "RF": {k: v for k, v in rf.get_params().items()},
                   "TCN": {"architecture": "TinyTCNBinary (3 causal dilated conv blocks 1/2/4, same as EEG_TCN_loso_binary.ipynb)",
                           "seq_len": R.TCN_SEQ_LEN, "hidden": R.TCN_HIDDEN, "kernel": R.TCN_KERNEL,
                           "max_epochs": R.TCN_MAX_EPOCHS, "patience": R.TCN_PATIENCE, "lr": R.TCN_LR,
                           "batch": R.TCN_BATCH, "min_delta": R.TCN_MIN_DELTA,
                           "epoch_selection": "inner Leave-One-Seizure-Group-Out on outer TRAIN only (each other outer "
                                              "fold = one validation group; scaler and pos_weight fit on inner TRAIN); "
                                              "inner models trained in lockstep, early stopping on the mean inner "
                                              "validation loss, selected epoch = its argmin (no minimum imposed)",
                           "final_model": "fresh TCN trained from scratch on ALL outer TRAIN for the selected number "
                                          "of epochs; scaler and pos_weight from full outer TRAIN; no hold-out",
                           "fallback_epochs_if_no_inner_fold": R.TCN_FALLBACK_EPOCHS,
                           "loss": "BCEWithLogits, pos_weight = n_neg/n_pos on the data the model is trained on",
                           "history": "same recording only; first epochs left-padded by repeating the first epoch"}},
        "feature_groups": tp.FEATURE_GROUPS, "seed": R.SEED,
        "software": {"sklearn": sklearn.__version__, "torch": torch.__version__, "scipy": scipy.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "runs_in_predictions": sorted({f"{m}|{r}|{g}" for m, r, g in
                                       P[["model", "representation", "feature_group"]].drop_duplicates().itertuples(index=False)}),
        "patients_in_predictions": sorted(P["patient_id"].unique().tolist()),
    }
    (OUT / "experiment_config.json").write_text(json.dumps(cfg, indent=1, default=str))


def figures(pm, sm, models):
    F = OUT / "figures"
    allf = pm[pm.feature_group == "ALL"]
    reps = ["AVG", "CW"]
    # 1. ROC-AUC and AUC-PR by model x representation x horizon (mean +- sd over patients)
    for metric, label in [("roc_auc", "ROC-AUC"), ("auc_pr", "AUC-PR")]:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
        for j, H in enumerate(tp.HORIZONS):
            ax = axes[j]; style(ax)
            d = allf[allf.horizon_min == H]
            x = 0
            ticks, tl = [], []
            for m in models:
                for rep in reps:
                    v = d[(d.model == m) & (d.representation == rep)][metric].dropna()
                    ax.bar(x, v.mean(), 0.8, color=MODEL_COLORS[m], hatch="///" if rep == "AVG" else None,
                           edgecolor="white", linewidth=0)
                    ax.errorbar(x, v.mean(), v.std(), color=INK2, capsize=2, lw=1)
                    ax.scatter(np.full(len(v), x) + np.random.RandomState(0).uniform(-.2, .2, len(v)), v, s=8,
                               color=INK, alpha=.5, zorder=3)
                    ticks.append(x); tl.append(f"{m}\n{rep}"); x += 1
                x += 0.5
            if metric == "roc_auc":
                ax.axhline(0.5, color=INK2, ls="--", lw=1)
                ax.text(x - 0.6, 0.51, "chance", fontsize=7, color=INK2, ha="right")
            else:
                ch = d["prevalence"].groupby(d["patient_id"]).first().mean()
                ax.axhline(ch, color=INK2, ls="--", lw=1)
                ax.text(x - 0.6, ch + 0.01, f"chance (mean prevalence {ch:.3f})", fontsize=7, color=INK2, ha="right")
            ax.set_xticks(ticks, tl, fontsize=7)
            ax.set_title(f"H = {H} min", fontsize=9, color=INK)
        axes[0].set_ylabel(f"{label} (per patient; bar = mean, line = SD)", fontsize=8)
        fig.suptitle(f"{label}: models x representation (hatched = AVG 14, solid = CW 252); dots = patients", fontsize=9)
        fig.tight_layout(); fig.savefig(F / f"fig_{metric}_by_model_horizon.png", dpi=150); plt.close(fig)

    # 2. paired AVG vs CW per patient
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.3), squeeze=False)
    for i, m in enumerate(models):
        ax = axes[0][i]; style(ax)
        for H, mk in zip(tp.HORIZONS, ["o", "s", "^"]):
            d = allf[(allf.model == m) & (allf.horizon_min == H)].pivot(index="patient_id", columns="representation", values="roc_auc")
            if {"AVG", "CW"} <= set(d.columns):
                ax.scatter(d["AVG"], d["CW"], s=22, marker=mk, color=MODEL_COLORS[m], edgecolor="white", linewidth=0.8, label=f"H={H}")
        ax.plot([0.2, 1], [0.2, 1], color=INK2, lw=1, ls="--")
        ax.set_xlim(0.2, 1); ax.set_ylim(0.2, 1)
        ax.set_xlabel("ROC-AUC, AVG (14)", fontsize=8); ax.set_ylabel("ROC-AUC, CW (252)", fontsize=8)
        ax.set_title(f"{m}: above diagonal = CW better", fontsize=9); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(F / "fig_avg_vs_cw_per_patient.png", dpi=150); plt.close(fig)

    # 3. per-patient heatmap (ROC-AUC), columns model/rep, one panel per horizon
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.35 * allf.patient_id.nunique() + 1.6), sharey=True)
    for j, H in enumerate(tp.HORIZONS):
        d = allf[allf.horizon_min == H].assign(col=lambda x: x.model + " " + x.representation)
        M = d.pivot(index="patient_id", columns="col", values="roc_auc")
        ax = axes[j]
        im = ax.imshow(M.to_numpy(), cmap="Blues", vmin=0.3, vmax=1.0, aspect="auto")
        ax.set_xticks(range(M.shape[1]), M.columns, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(M.shape[0]), M.index, fontsize=7)
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                v = M.iat[a, b]
                if np.isfinite(v):
                    ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v > 0.75 else INK)
        ax.set_title(f"ROC-AUC per patient, H={H}", fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.6, label="ROC-AUC")
    fig.savefig(F / "fig_per_patient_roc_auc_heatmap.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # 4. feature groups (LR, RF)
    g = pm[pm.model.isin(["LR", "RF"])]
    if g.feature_group.nunique() > 1:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
        for j, H in enumerate(tp.HORIZONS):
            ax = axes[j]; style(ax); x = 0; ticks, tl = [], []
            for m in ["LR", "RF"]:
                for rep in reps:
                    for fg, alpha in [("TIME", 0.45), ("SPEC", 0.75), ("ALL", 1.0)]:
                        v = g[(g.model == m) & (g.representation == rep) & (g.feature_group == fg) & (g.horizon_min == H)]["roc_auc"].dropna()
                        if v.empty:
                            continue
                        ax.bar(x, v.mean(), 0.8, color=MODEL_COLORS[m], alpha=alpha, hatch="///" if rep == "AVG" else None, edgecolor="white", linewidth=0)
                        ax.errorbar(x, v.mean(), v.std(), color=INK2, capsize=2, lw=1)
                        ticks.append(x); tl.append(f"{fg}"); x += 1
                    x += 0.4
                x += 0.4
            ax.axhline(0.5, color=INK2, ls="--", lw=1)
            ax.set_xticks(ticks, tl, rotation=90, fontsize=6); ax.set_title(f"H = {H} min", fontsize=9)
        axes[0].set_ylabel("ROC-AUC (mean ± SD over patients)", fontsize=8)
        fig.suptitle("Feature groups: TIME (3) / SPEC (11) / ALL (14) per channel; order LR-AVG, LR-CW, RF-AVG, RF-CW", fontsize=9)
        fig.tight_layout(); fig.savefig(F / "fig_feature_groups_roc_auc.png", dpi=150); plt.close(fig)

    # 5. seizure-level: sensitivity vs chance and FA/h
    s = sm[sm.feature_group == "ALL"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, (col, lab) in zip(axes, [("seizure_sensitivity", "Seizure sensitivity"), ("fa_per_hour", "False alarms / hour")]):
        style(ax); x = 0; ticks, tl = [], []
        for H in tp.HORIZONS:
            for m in models:
                for rep in reps:
                    d = s[(s.model == m) & (s.representation == rep) & (s.horizon_min == H)]
                    v = d[col].dropna()
                    ax.bar(x, v.mean(), 0.8, color=MODEL_COLORS[m], hatch="///" if rep == "AVG" else None, edgecolor="white", linewidth=0)
                    if col == "seizure_sensitivity":
                        ax.plot([x - .4, x + .4], [d["chance_sensitivity"].mean()] * 2, color=INK, lw=1.5)
                    ticks.append(x); tl.append(f"{m} {rep}"); x += 1
            ax.text(x - 3.5, ax.get_ylim()[1] * 0.97 if col != "seizure_sensitivity" else 1.02, f"H={H}", fontsize=8, ha="center")
            x += 0.8
        ax.set_xticks(ticks, tl, rotation=90, fontsize=6); ax.set_ylabel(lab + " (mean over patients)", fontsize=8)
    axes[0].set_title("black tick = random predictor with same alarm rate", fontsize=8)
    fig.tight_layout(); fig.savefig(F / "fig_seizure_level.png", dpi=150); plt.close(fig)

    # 6. dataset: labeled epochs per patient and exclusion reasons (H=5)
    q = pd.read_csv(OUT / "labeling_qc.csv")
    q5 = q[q.horizon_min == 5].set_index("patient_id")
    cats = ["PREICTAL", "INTERICTAL"] + tp.LABEL_REASONS
    colors = ["#e34948", "#2a78d6"] + list(plt.cm.Greys(np.linspace(0.25, 0.8, len(tp.LABEL_REASONS))))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [2, 1]}); style(ax); style(ax2)
    pre = q.pivot(index="patient_id", columns="horizon_min", values="PREICTAL") * tp.EPOCH_SEC / 60
    for j, (H, col) in enumerate(zip(tp.HORIZONS, ["#86b6ef", "#3987e5", "#184f95"])):
        ax2.bar(np.arange(len(pre)) + (j - 1) * 0.27, pre[H], 0.27, color=col, label=f"H={H}")
    ax2.set_xticks(range(len(pre)), pre.index, rotation=90, fontsize=7)
    ax2.set_ylabel("PREICTAL minutes", fontsize=8); ax2.legend(fontsize=7, frameon=False)
    ax2.set_title("PREICTAL epochs per horizon (minutes)", fontsize=9)
    bottom = np.zeros(len(q5))
    for c, col in zip(cats, colors):
        v = q5[c].to_numpy() * tp.EPOCH_SEC / 3600
        ax.bar(range(len(q5)), v, 0.8, bottom=bottom, color=col, label=c, edgecolor="white", linewidth=0.5)
        bottom += v
    ax.set_xticks(range(len(q5)), q5.index, rotation=90, fontsize=7)
    ax.set_ylabel("hours of EEG", fontsize=8)
    ax.set_title("Epoch labels at H = 5 min per patient (PREICTAL, INTERICTAL, exclusion reasons)", fontsize=9)
    ax.legend(fontsize=6, ncol=2, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(F / "fig_dataset_labels_h5.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
