"""
Tables, figures and report for outputs/final_thesis_experiments/resource_and_channel_analysis/
(produced by resource_benchmark.py). Existing outputs of thesis_report.py are only read.
"""
from __future__ import annotations

import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import thesis_pipeline as tp
from resource_benchmark import CHANNEL_SUBSETS, OUT2, hardware_software, log
from run_thesis_experiments import CACHE, OUT
from thesis_report import INK, INK2, MODEL_COLORS, holm, style, wilcoxon_rows

FIG = OUT2 / "figures"
KEYS = ["patient_id", "model", "representation", "feature_group", "horizon_min"]
REP_MARKER = {"AVG": "o", "CW": "s"}


def plain_log_ticks(ax, ticks):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def q(x, p):
    return float(np.percentile(x, p))


# ---------------------------------------------------------------------------
def feature_table():
    f = pd.read_csv(OUT2 / "feature_extraction_raw.csv")
    g = f.groupby(["n_channels", "feature_group"])
    t = g.agg(n_recordings=("recording_id", "nunique"), n_timed_calls=("n_timed_calls", "sum"),
              n_features_cw=("n_features_cw", "first"), n_features_avg=("n_features_avg", "first"),
              feat_ms_median=("feat_ms_median", "median"), feat_ms_mean=("feat_ms_mean", "mean"),
              feat_ms_sd_within=("feat_ms_sd", "mean"), feat_ms_sd_between_recordings=("feat_ms_mean", "std"),
              feat_ms_p95=("feat_ms_p95", "median"), feat_tracemalloc_peak_kb=("feat_tracemalloc_peak_kb", "median"),
              edf_load_ms_per_window=("edf_load_ms_per_window", "median"),
              filter_ms_per_window=("filter_ms_per_window", "median"),
              filter_ms_per_window_sd=("filter_ms_per_window", "std"),
              filter_tracemalloc_peak_mb=("filter_tracemalloc_peak_mb", "median"),
              validation_max_rel_err=("validation_max_rel_err", "max")).reset_index()
    t.to_csv(OUT2 / "table_feature_extraction.csv", index=False)
    return t


def inference_table():
    r = pd.read_csv(OUT2 / "inference_latency_raw.csv").drop_duplicates("name", keep="last")
    tm = pd.concat([pd.read_csv(p) for p in (OUT2 / "trained_models.csv", OUT2 / "trained_models_channel_subsets.csv")
                    if p.exists()], ignore_index=True)
    tm = tm[tm.status == "ok"]
    r = r.merge(tm[["patient_id", "representation", "feature_group", "horizon_min", "model", "model_bytes",
                    "train_sec", "n_train"] + [c for c in ("n_params", "n_nodes_total", "max_depth") if c in tm]],
                on=["patient_id", "representation", "feature_group", "horizon_min", "model"], how="left")
    g = r.groupby(["model", "representation", "feature_group"])
    t = g.agg(n_models=("name", "size"), n_patients=("patient_id", "nunique"), horizons=("horizon_min", lambda s: ",".join(map(str, sorted(set(s))))),
              n_features=("n_features", "first"), n_timed_calls_total=("n_timed_calls", "sum"),
              latency_us_median=("latency_us_median", "median"), latency_us_mean=("latency_us_mean", "mean"),
              latency_us_sd_within=("latency_us_sd", "mean"), latency_us_sd_between_models=("latency_us_median", "std"),
              latency_us_p95=("latency_us_p95", "median"), latency_us_sd_between_repeats=("latency_us_sd_between_repeats", "mean"),
              batch_us_per_window_median=("batch_us_per_window_median", "median"),
              model_load_ms_median=("load_ms", "median"), library_import_ms_median=("import_ms", "median"),
              tracemalloc_peak_kb_one_call=("tracemalloc_peak_kb_one_call", "median"),
              process_rss_mb_after_imports=("rss_mb_after_imports_data", "median"),
              model_load_rss_delta_mb=("model_load_rss_delta_mb", "median"),
              peak_working_set_mb_after_inference=("peak_ws_mb_after_inference", "median"),
              inference_peak_increase_mb=("inference_peak_increase_mb", "median"),
              model_kb_median=("model_bytes", lambda s: s.median() / 1024), model_kb_max=("model_bytes", lambda s: s.max() / 1024),
              train_sec_median=("train_sec", "median")).reset_index()
    t.to_csv(OUT2 / "table_inference_latency.csv", index=False)
    r.to_csv(OUT2 / "inference_latency_with_model_info.csv", index=False)
    return t, r


# ---------------------------------------------------------------------------
def ablation_tables():
    files = sorted(glob.glob(str(OUT2 / "predictions_channel_ablation" / "ablation__*.parquet")))
    if not files:
        return None
    P = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    P["n_channels"] = P["representation"].str[2:].astype(int)
    # coverage: same labeled test epochs as the main experiment, every epoch once
    main = pd.concat([pd.read_parquet(f) for f in glob.glob(str(OUT / "predictions" / "main__*__CW__ALL__*.parquet"))],
                     ignore_index=True)
    cov = []
    for (pid, m, k, H), g in P.groupby(["patient_id", "model", "n_channels", "horizon_min"]):
        ref = main[(main.patient_id == pid) & (main.model == m) & (main.horizon_min == H)]
        a, b = set(zip(g.recording_id, g.epoch_idx)), set(zip(ref.recording_id, ref.epoch_idx))
        j = g.merge(ref, on=["recording_id", "epoch_idx"], suffixes=("", "_main"))
        cov.append({"patient_id": pid, "model": m, "n_channels": k, "horizon_min": H, "n_pred": len(g),
                    "duplicates": int(g.duplicated(["recording_id", "epoch_idx"]).sum()),
                    "same_test_epochs_as_main": a == b, "same_folds_as_main": bool((j.fold == j.fold_main).all()),
                    "same_labels_as_main": bool((j.y_true == j.y_true_main).all()),
                    "max_abs_prob_diff_vs_main_CW": float(np.abs(j.y_prob - j.y_prob_main).max()) if k == 18 else np.nan})
    cov = pd.DataFrame(cov)
    cov.to_csv(OUT2 / "channel_ablation_coverage_check.csv", index=False)
    rows, srows = [], []
    for key, g in P.groupby(["patient_id", "model", "n_channels", "horizon_min"]):
        rows.append({**dict(zip(["patient_id", "model", "n_channels", "horizon_min"], key)),
                     "n_folds": g.fold.nunique(), **tp.epoch_metrics(g.y_true, g.y_prob)})
        srows.append({**dict(zip(["patient_id", "model", "n_channels", "horizon_min"], key)), **tp.seizure_metrics(g, key[-1])})
    pm = pd.DataFrame(rows).merge(pd.DataFrame(srows), on=["patient_id", "model", "n_channels", "horizon_min"])
    pm["channels"] = pm.n_channels.map(lambda k: " ".join(CHANNEL_SUBSETS[k]))
    # AVG18 reference (14 features averaged over the 18 channels) from the existing main results
    mm = pd.read_csv(OUT / "model_metrics.csv")
    avg = mm[(mm.representation == "AVG") & (mm.feature_group == "ALL") & mm.model.isin(pm.model.unique())]
    pm.to_csv(OUT2 / "channel_ablation_metrics.csv", index=False)
    agg = {}
    for c in ["roc_auc", "auc_pr", "prevalence", "balanced_accuracy", "recall", "specificity", "seizure_sensitivity",
              "chance_sensitivity", "fa_per_hour"]:
        agg[f"{c}_mean"] = (c, "mean"); agg[f"{c}_sd"] = (c, "std"); agg[f"{c}_median"] = (c, "median")
    summ = pm.groupby(["model", "n_channels", "horizon_min"]).agg(n_patients=("patient_id", "nunique"), **agg).reset_index()
    asum = avg.groupby(["model", "horizon_min"]).agg(n_patients=("patient_id", "nunique"),
                                                      roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
                                                      roc_auc_median=("roc_auc", "median"), auc_pr_mean=("auc_pr", "mean"),
                                                      auc_pr_sd=("auc_pr", "std"), auc_pr_median=("auc_pr", "median")).reset_index()
    asum["n_channels"], asum["config"] = 18, "AVG18 (14 features averaged over 18 channels)"
    summ["config"] = summ.n_channels.map(lambda k: f"CW{k} ({14 * k} features, {k} channel{'s' if k > 1 else ''})")
    pd.concat([summ, asum], ignore_index=True).to_csv(OUT2 / "channel_ablation_summary.csv", index=False)
    # paired Wilcoxon across patients: every subset vs CW18, and CW1 vs AVG18; Holm per model x metric family
    long = pd.concat([pm.assign(cfg="CW" + pm.n_channels.astype(str))[["patient_id", "model", "horizon_min", "cfg", "roc_auc", "auc_pr"]],
                      avg.assign(cfg="AVG18")[["patient_id", "model", "horizon_min", "cfg", "roc_auc", "auc_pr"]]])
    tests = []
    for metric in ("roc_auc", "auc_pr"):
        fam = []
        for k in (12, 6, 3, 1):
            fam += wilcoxon_rows(long, "subset_vs_CW18", f"cfg == 'CW{k}'", "cfg == 'CW18'", ["model", "horizon_min"], metric)
        fam += wilcoxon_rows(long, "single_channel_vs_AVG18", "cfg == 'CW1'", "cfg == 'AVG18'", ["model", "horizon_min"], metric)
        fam += wilcoxon_rows(long, "AVG18_vs_CW18", "cfg == 'AVG18'", "cfg == 'CW18'", ["model", "horizon_min"], metric)
        fam = pd.DataFrame(fam)
        fam["p_holm"] = np.nan
        for m, g in fam.groupby("model"):
            fam.loc[g.index, "p_holm"] = holm(g.p_wilcoxon.to_numpy())
        tests.append(fam)
    tests = pd.concat(tests, ignore_index=True)
    tests.to_csv(OUT2 / "channel_ablation_statistical_tests.csv", index=False)
    return {"cov": cov, "pm": pm, "summ": summ, "asum": asum, "tests": tests}


# ---------------------------------------------------------------------------
def cost_accuracy_table(ft, it, abl):
    """Per-window processing cost (after a trained model is loaded) joined with accuracy."""
    pre = ft[(ft.feature_group == "ALL")].set_index("n_channels")["filter_ms_per_window"]
    feat = ft.set_index(["n_channels", "feature_group"])["feat_ms_median"]
    ms = pd.read_csv(OUT / "model_summary.csv")
    rows = []
    for _, r in it.iterrows():
        k = 18 if r.representation in ("AVG", "CW") else int(r.representation[2:])
        fe = feat.get((k, r.feature_group), np.nan)
        inf_ms = r.latency_us_median / 1e3
        if r.representation in ("AVG", "CW"):
            acc = ms[(ms.model == r.model) & (ms.representation == r.representation) & (ms.feature_group == r.feature_group)]
            acc = acc.set_index("horizon_min")
        else:
            acc = abl["summ"][(abl["summ"].model == r.model) & (abl["summ"].n_channels == k)].set_index("horizon_min") if abl else None
        row = {"model": r.model, "representation": r.representation, "feature_group": r.feature_group, "n_channels": k,
               "n_features": r.n_features, "filter_ms_per_window": pre.get(k, np.nan), "feature_ms_per_window": fe,
               "inference_ms_per_window": inf_ms, "total_ms_per_window": pre.get(k, np.nan) + fe + inf_ms,
               "realtime_factor_vs_30s": 30000.0 / (pre.get(k, np.nan) + fe + inf_ms),
               "model_kb_median": r.model_kb_median, "process_rss_mb_after_imports": r.process_rss_mb_after_imports,
               "peak_working_set_mb_after_inference": r.peak_working_set_mb_after_inference}
        for H in tp.HORIZONS:
            if acc is not None and H in acc.index:
                row[f"roc_auc_mean_h{H}"] = acc.loc[H, "roc_auc_mean"]
                row[f"auc_pr_mean_h{H}"] = acc.loc[H, "auc_pr_mean"]
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT2 / "table_accuracy_vs_cost.csv", index=False)
    return t


# ---------------------------------------------------------------------------
GROUP_COLORS = {"ALL": "#2a78d6", "SPEC": "#eb6834", "TIME": "#1baf7a"}   # same validated slots, fixed order


def figures(ft, it, abl, ca):
    FIG.mkdir(parents=True, exist_ok=True)
    # 1. feature extraction time vs number of channels
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for gname in ("ALL", "SPEC", "TIME"):
        d = ft[ft.feature_group == gname].sort_values("n_channels")
        ax.plot(d.n_channels, d.feat_ms_median, "-o", color=GROUP_COLORS[gname], lw=2, ms=6, label=f"features {gname}")
    d = ft[ft.feature_group == "ALL"].sort_values("n_channels")
    ax.plot(d.n_channels, d.filter_ms_per_window, "--", color=INK2, lw=1.5, label="band-pass filter (per window, amortised)")
    ax.set_xticks(sorted(CHANNEL_SUBSETS))
    ax.set_xlabel("number of bipolar channels", color=INK2, fontsize=9)
    ax.set_ylabel("ms per 30-s window (median)", color=INK2, fontsize=9)
    ax.set_title("Feature extraction time per window (single thread)", color=INK, fontsize=10, loc="left")
    style(ax); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_feature_extraction_time_vs_channels.png", dpi=200); plt.close(fig)

    # 2. inference latency per model x representation (ALL features), across patients
    r = pd.read_csv(OUT2 / "inference_latency_with_model_info.csv")
    r = r[(r.feature_group == "ALL") & r.representation.isin(["AVG", "CW"])]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    labels, ypos = [], 0
    for m in ("LR", "RF", "TCN"):
        for rep in ("AVG", "CW"):
            d = r[(r.model == m) & (r.representation == rep)].latency_us_median / 1e3
            if d.empty:
                continue
            ax.plot([d.min(), d.max()], [ypos, ypos], color=MODEL_COLORS[m], lw=2, alpha=0.5)
            ax.plot(d.median(), ypos, REP_MARKER[rep], color=MODEL_COLORS[m], ms=8, mec="white", mew=2)
            ax.text(d.max() * 1.08, ypos, f"{d.median():.2f} ms", va="center", fontsize=8, color=INK2)
            labels.append(f"{m} {rep}{'14' if rep == 'AVG' else '252'}"); ypos += 1
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xscale("log"); ax.invert_yaxis()
    plain_log_ticks(ax, [0.1, 0.2, 0.5, 1, 2, 5, 10]); ax.set_xlim(0.1, 20)
    ax.set_xlabel("inference latency per window, ms (log scale; dot = median over patients, line = range)", color=INK2, fontsize=8)
    ax.set_title("Inference latency per window, batch = 1, single thread", color=INK, fontsize=10, loc="left")
    style(ax); ax.xaxis.grid(True, color="#e4e3df", lw=0.8); ax.yaxis.grid(False)
    fig.tight_layout(); fig.savefig(FIG / "fig_inference_latency.png", dpi=200); plt.close(fig)

    # 3. channel ablation: ROC-AUC vs channels per model, one panel per horizon, AVG18 reference
    if abl:
        s, a = abl["summ"], abl["asum"]
        fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.4), sharey=True)
        for ax, H in zip(axs, tp.HORIZONS):
            for m in sorted(s.model.unique(), key=["LR", "RF", "TCN"].index):
                d = s[(s.model == m) & (s.horizon_min == H)].sort_values("n_channels")
                ax.plot(d.n_channels, d.roc_auc_mean, "-o", color=MODEL_COLORS[m], lw=2, ms=6, label=f"{m} channel-wise")
                av = a[(a.model == m) & (a.horizon_min == H)].roc_auc_mean
                if len(av):
                    ax.axhline(float(av.iloc[0]), color=MODEL_COLORS[m], lw=1, ls=":", label=f"{m} AVG18")
            ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
            ax.set_xscale("log"); ax.set_xticks(sorted(CHANNEL_SUBSETS)); ax.set_xticklabels(sorted(CHANNEL_SUBSETS))
            ax.minorticks_off()
            ax.set_title(f"H = {H} min", color=INK, fontsize=9, loc="left"); style(ax)
            ax.set_xlabel("channels", color=INK2, fontsize=8)
        axs[0].set_ylabel("ROC-AUC, mean over patients", color=INK2, fontsize=8)
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=6)
        fig.suptitle("Channel-count ablation (nested a-priori subsets; identical folds and test epochs)", color=INK,
                     fontsize=10, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FIG / "fig_channel_ablation_auc.png", dpi=200); plt.close(fig)

    # 4. accuracy vs per-window processing cost
    if "roc_auc_mean_h15" in ca:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        d = ca[ca.feature_group == "ALL"].dropna(subset=["roc_auc_mean_h15"])
        for m in ("LR", "RF", "TCN"):
            dm = d[d.model == m]
            if dm.empty:
                continue
            ax.scatter(dm.total_ms_per_window, dm.roc_auc_mean_h15, s=40, color=MODEL_COLORS[m], edgecolor="white",
                       linewidth=1.5, label=m, zorder=3)
            for _, rr in dm.iterrows():
                lab = rr.representation if rr.representation in ("AVG", "CW") else f"CW{rr.n_channels}"
                lab = {"AVG": "AVG14", "CW": "CW252"}.get(lab, lab)
                ax.annotate(lab, (rr.total_ms_per_window, rr.roc_auc_mean_h15), xytext=(4, 3),
                            textcoords="offset points", fontsize=7, color=INK2)
        ax.set_xscale("log"); plain_log_ticks(ax, [1, 2, 5, 10, 20, 50]); ax.set_xlim(1, 40)
        ax.set_xlabel("per-window processing time, ms (filter + features + inference; log scale)", color=INK2, fontsize=8)
        ax.set_ylabel("ROC-AUC, mean over patients (H = 15 min)", color=INK2, fontsize=8)
        ax.set_title("Predictive performance vs processing cost", color=INK, fontsize=10, loc="left")
        style(ax); ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / "fig_accuracy_vs_cost_h15.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------------------
def md_table(df, cols, fmt=None):
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.get(c, "{}").format(r[c]) if pd.notna(r[c]) else "–" for c in cols) + " |")
    return "\n".join(out)


def main():
    hw = hardware_software()
    (OUT2 / "hardware_software.json").write_text(json.dumps(hw, indent=1), encoding="utf-8")
    ft = feature_table()
    it, raw = inference_table()
    abl = ablation_tables()
    ca = cost_accuracy_table(ft, it, abl)
    figures(ft, it, abl, ca)
    rep_ok = pd.read_csv(OUT2 / "reproduction_check.csv")
    rep_sub = OUT2 / "reproduction_check_channel_subsets.csv"
    rep_ok = pd.concat([rep_ok] + ([pd.read_csv(rep_sub)] if rep_sub.exists() else []))
    L = ["# Computational resources and channel-count ablation", "",
         f"Generated by `resource_report.py` ({pd.Timestamp.now():%Y-%m-%d %H:%M}). All numbers below were measured; "
         "nothing is estimated or copied from literature.", "",
         "## Hardware and software", "", "```json", json.dumps(hw, indent=1), "```", "",
         "## What was measured, and how", "",
         "- **Models measured are the thesis models.** The trained models of the main run were not saved, so fold 0 of every "
         "included patient was refitted with the unchanged `run_thesis_experiments.run_fold`. The refitted models reproduce "
         f"the stored predictions: **{int(rep_ok.same_predictions.sum())}/{len(rep_ok)}** models identical "
         f"(max |Δp| = {rep_ok.max_abs_prob_diff.max():.1e}). See `reproduction_check*.csv`.",
         "- **Stages are separated:** (1) EDF loading, (2) band-pass filtering 0.5–40 Hz, (3) feature extraction for one "
         "30-s window, (4) library import, (5) model loading (deserialisation), (6) inference = standardisation of the new "
         "feature vector + model prediction. Training and loading are never inside inference latency.",
         "- **Single thread for every timing** (OMP/MKL/OpenBLAS = 1, `torch.set_num_threads(1)`, RF `n_jobs=1`), each "
         "model in its own fresh Python process, so all models get the same compute budget and no state leaks between runs.",
         "- **Repeats:** inference = 10 warm-up calls, then 10 repeats × 100 consecutive windows (1,000 timed calls per "
         "model); features = 10 warm-up calls, then 3 repeats × 60 windows per recording × 10 recordings (one per patient, "
         "the first loaded recording; chosen without using labels or results). Mean, median, SD, p95 and SD between "
         "repeats are reported. Timer: `time.perf_counter(_ns)`.",
         "- **Feature extraction is validated:** the timed code reproduces the stored checkpoint features exactly "
         f"(max relative error {ft.validation_max_rel_err.max():.1e}). TIME/SPEC-only functions are asserted equal to the "
         "corresponding columns of `chbmit_pipeline.compute_features`.",
         "- **AVG vs CW feature cost:** both come from ONE call of `compute_features` (AVG needs the per-channel PSDs too), "
         "so they share the same extraction time; they differ in model input size (14 vs 252) and therefore in inference cost.",
         "- **TCN input:** the TCN does **not** consume raw EEG. It consumes a sequence of the last 10 feature vectors "
         "(10 × 30 s = 5 min). Its feature-extraction cost per new window is therefore identical to LR/RF; its inference "
         "step = standardise the new vector, append it to a 10-window buffer, one forward pass. It needs 9 previous windows "
         "(4.5 min) of history.",
         "- **Memory, three explicit scopes:** (a) `tracemalloc` peak of one call (Python/NumPy allocations; PyTorch "
         "tensor memory is not traced); (b) process resident memory (RSS) after imports and data, and the increase caused "
         "by loading the model; (c) Windows peak working set of the process after inference, and how much inference raised "
         "it above the post-loading peak. Model size = serialized file size.",
         "- **Inference horizon:** latency was measured on the H = 15 min models (all patients; the architecture and input "
         "size do not depend on H; RF tree sizes for all horizons are in `trained_models.csv`). A chb08 H = 5 validation run is kept in "
         "`inference_latency_validation_chb08_H5.csv`.", "",
         "## Feature extraction per 30-s window", "",
         md_table(ft, ["n_channels", "feature_group", "n_features_cw", "feat_ms_median", "feat_ms_mean", "feat_ms_sd_within",
                       "feat_ms_p95", "feat_tracemalloc_peak_kb", "filter_ms_per_window", "edf_load_ms_per_window"],
                  {"feat_ms_median": "{:.3f}", "feat_ms_mean": "{:.3f}", "feat_ms_sd_within": "{:.3f}", "feat_ms_p95": "{:.3f}",
                   "feat_tracemalloc_peak_kb": "{:.0f}", "filter_ms_per_window": "{:.2f}", "edf_load_ms_per_window": "{:.2f}"}), "",
         "Filtering and EDF loading are done once per 1-h recording (zero-phase FIR, as in the pipeline) and are reported "
         "amortised per window; EDF loading was timed from a local-disk copy and depends on the storage device. "
         "The worker runs one untimed warm-up filter first: without it the first filter call of a process carried "
         "~14–30 ms/window of one-time setup (first run kept as `feature_extraction_raw_run1_no_filter_warmup.csv`).", "",
         "**Observation:** TIME-feature time rises steeply between 12 and 18 channels (and ALL with it). The step was "
         "reproduced on synthetic data in shuffled order (16 ch ≈ 0.9 ms, 18 ch ≈ 4.2–4.6 ms), so it is a property of "
         "this CPU, not a measurement error. A likely (unverified) cause is that one window array (18 × 7680 × 8 B ≈ 1.1 MB) "
         "plus NumPy temporaries exceeds the 1.25 MB per-core L2 cache of the i5-11400H.", "",
         "## Inference per window (batch = 1)", "",
         md_table(it, ["model", "representation", "feature_group", "n_features", "n_patients", "latency_us_median",
                       "latency_us_mean", "latency_us_sd_within", "latency_us_p95", "batch_us_per_window_median",
                       "model_load_ms_median", "model_kb_median", "model_load_rss_delta_mb", "process_rss_mb_after_imports",
                       "inference_peak_increase_mb", "train_sec_median"],
                  {c: "{:.1f}" for c in ["latency_us_median", "latency_us_mean", "latency_us_sd_within", "latency_us_p95",
                                         "batch_us_per_window_median", "model_load_ms_median", "model_kb_median",
                                         "model_load_rss_delta_mb", "process_rss_mb_after_imports",
                                         "inference_peak_increase_mb", "train_sec_median"]}), "",
         "`train_sec_median` (secondary) is the wall-clock fit time of fold 0 under the main-run settings "
         "(RF `n_jobs=-1`, TCN multi-threaded with early stopping), not single-threaded.", "",
         "`process_rss_mb_after_imports` is the whole benchmark process (Python, NumPy, pandas, scikit-learn and, for TCN, "
         "PyTorch, plus the benchmark's feature table) and is NOT the model's memory; the model's own footprint is "
         "`model_load_rss_delta_mb` and the file size `model_kb_median`. PyTorch alone adds ≈ 150 MB to the process. "
         "Inference latency of the channel subsets (CW12/6/3/1) was measured for LR and RF; TCN latency was measured "
         "for AVG14 and CW252 only.", ""]
    if abl:
        s = pd.read_csv(OUT2 / "channel_ablation_summary.csv")
        cov = abl["cov"]
        L += ["## Channel-count ablation", "",
              "- **23 channels: not feasible.** The EDF montage lists 23 derivations, but T8-P8 appears twice (bitwise "
              "identical), P7-T7 is the sign-inverted T7-P7, and the 3 FT9/FT10 derivations are missing in 28 recordings "
              "(chb13, 15, 16, 17, 18, 19). Only 18 derivations are unique and present in every used recording, and the "
              "checkpoints contain exactly these 18.",
              "- **Subsets are nested and fixed a priori from the montage** (no data or results used): 1 = CZ-PZ (midline, "
              "hemisphere-neutral); 3 = + T7-P7, T8-P8; 6 = + FZ-CZ, F7-T7, F8-T8; 12 = + C3-P3, C4-P4, P7-O1, P8-O2, F3-C3, "
              "F4-C4; 18 = all. Every level beyond 1 adds left/right homologous pairs.",
              "- **Representation:** channel-wise features of the subset (14 × k). Per-channel features depend only on that "
              "channel, so CW<k> is an exact column subset of the stored CW features. `CW1` (14 features of one channel) is "
              "different from `AVG18` (the same 14 features averaged over 18 channels); both are reported.",
              f"- **Identical evaluation:** same folds, labels, horizons and test epochs as the main experiment "
              f"({int(cov.same_test_epochs_as_main.sum())}/{len(cov)} configurations identical; CW18 reproduces the main "
              f"CW predictions, max |Δp| = {cov.max_abs_prob_diff_vs_main_CW.max():.1e}). Models: LR and RF.", "",
              md_table(s.sort_values(["model", "horizon_min", "n_channels"]),
                       ["model", "horizon_min", "config", "n_patients", "roc_auc_mean", "roc_auc_sd", "auc_pr_mean",
                        "seizure_sensitivity_mean", "fa_per_hour_mean"],
                       {"roc_auc_mean": "{:.3f}", "roc_auc_sd": "{:.3f}", "auc_pr_mean": "{:.3f}",
                        "seizure_sensitivity_mean": "{:.2f}", "fa_per_hour_mean": "{:.2f}"}), "",
              "Paired Wilcoxon tests across patients with Holm correction: `channel_ablation_statistical_tests.csv`.", ""]
        t = abl["tests"]
        sig = t[t.p_holm < 0.05]
        L += [f"Tests with Holm-adjusted p < 0.05: {len(sig)} of {int(t.p_wilcoxon.notna().sum())} testable.", ""]
        if len(sig):
            L += [md_table(sig, ["family", "model", "horizon_min", "metric", "A", "B", "median_diff_A_minus_B", "n_A_better",
                                 "n_patients", "p_holm"], {"median_diff_A_minus_B": "{:.3f}", "p_holm": "{:.3g}"}), ""]
    L += ["## Accuracy versus per-window cost", "",
          md_table(ca[ca.feature_group == "ALL"].sort_values(["model", "n_channels", "representation"]),
                   ["model", "representation", "n_channels", "n_features", "filter_ms_per_window", "feature_ms_per_window",
                    "inference_ms_per_window", "total_ms_per_window", "realtime_factor_vs_30s", "roc_auc_mean_h5",
                    "roc_auc_mean_h15", "roc_auc_mean_h30"],
                   {c: "{:.3f}" for c in ["filter_ms_per_window", "feature_ms_per_window", "inference_ms_per_window",
                                          "total_ms_per_window", "roc_auc_mean_h5", "roc_auc_mean_h15", "roc_auc_mean_h30"]}
                   | {"realtime_factor_vs_30s": "{:.0f}"}), "",
          "## Limitations", "",
          "- One laptop CPU, Windows, single thread; absolute times are hardware-specific, ratios between configurations "
          "are the transferable result. Background OS activity is included in the SD and p95.",
          "- Batch-1 latency of LR is dominated by scikit-learn input validation (scaler + predict), not arithmetic; RF "
          "latency by per-tree Python overhead (100 trees). Batch throughput is reported separately.",
          "- Filtering in the pipeline is offline zero-phase FIR over a whole recording; a real-time system would need a "
          "causal filter, whose cost per window is not measured here.",
          "- tracemalloc does not see PyTorch tensor memory; the process-level RSS / peak working set covers it.",
          "- 10 patients (processing of the corpus stopped at 449/683 recordings); chb24 excluded (0 h verifiable interictal).",
          "- Channel subsets were fixed a priori; a different a-priori choice (e.g. a temporal single channel) could rank "
          "differently for patients with lateralised foci.", ""]
    (OUT2 / "resource_report.md").write_text("\n".join(L), encoding="utf-8")
    log("report: wrote tables, figures and resource_report.md")


if __name__ == "__main__":
    main()
