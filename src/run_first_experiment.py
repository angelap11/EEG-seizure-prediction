"""
First focused training experiment: AVG (14) vs Channel-wise (18 x 14 = 252),
one model, one preictal horizon, identical patients / folds / test epochs.

Added 2026-11-01. It changes NO existing code or output. It reuses unchanged:
  - run_thesis_experiments.prepare()   (loading, labeling, split units, folds, leakage checks)
  - run_thesis_experiments.run_fold()  (train-only scaling, fixed-parameter model, prediction)
  - thesis_pipeline.epoch_metrics / seizure_metrics
Everything is written to a NEW directory (refuses to run if it already exists).

  python src/run_first_experiment.py --horizon 15 --model LR
  python src/run_first_experiment.py --horizon 15 --model LR --patients chb01,chb02   # subset

Adds what the main runner does not store: accuracy, confusion matrices per
patient, per-epoch inference latency of the trained fold models, model size and
memory, a reproduction check against the earlier 'main' predictions, and a
reproducible config file.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # single-thread, so latency numbers are comparable

import argparse
import json
import pickle
import platform
import subprocess
import time
import tracemalloc
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import run_thesis_experiments as rte
import thesis_pipeline as tp

BASE = rte.OUT                       # LOSO results folder (outputs/loso_experiments)
HIST = rte.HISTORICAL_KFOLD_OUT       # historical K-fold run, read-only (reproduction check)
REPS = ("AVG", "CW")
N_LAT_CALLS, N_WARMUP = 200, 20


def git_info():
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tp.PROJECT_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "*.py"],
                                             cwd=tp.PROJECT_ROOT, text=True).strip())
        return {"commit": h, "python_files_modified_since_commit": dirty}
    except Exception as ex:  # git not available on PATH
        return {"commit": None, "error": str(ex)}


def data_qc(ep: pd.DataFrame, H: int) -> dict:
    lab = f"label_h{H}"
    m = ep[lab].notna()
    row = {"patient_id": ep["patient_id"].iloc[0], "n_epochs_total": len(ep),
           "n_preictal": int((ep[lab] == "PREICTAL").sum()), "n_interictal": int((ep[lab] == "INTERICTAL").sum()),
           "n_excluded": int((~m).sum()), "n_recordings": ep["recording_id"].nunique(),
           "n_seizures_with_preictal": int(ep.loc[ep[lab] == "PREICTAL", "target_seizure_id"].nunique()),
           "n_folds": int(ep["fold"].max()) + 1}
    for rep in REPS:
        cols = tp.feature_columns(rep)
        X = ep.loc[m, cols].to_numpy(np.float64)
        row[f"n_features_{rep}"] = len(cols)
        row[f"n_nonfinite_{rep}"] = int((~np.isfinite(X)).sum())
    # 30-s epochs, no overlap: consecutive epochs of a recording start exactly 30 s apart
    d = ep.sort_values(["recording_id", "epoch_idx"]).groupby("recording_id")["t_start_sec"].diff().dropna()
    row["epoch_step_sec_min"], row["epoch_step_sec_max"] = float(d.min()), float(d.max())
    return row


def ext_metrics(y, p, thr=0.5) -> dict:
    r = tp.epoch_metrics(y, p, thr)
    r["accuracy"] = (r["tp"] + r["tn"]) / r["n"] if r["n"] else np.nan
    r["auc_pr_chance"] = r["prevalence"]
    return r


def latency_and_memory(ep, k, H, cols, model_name, clf):
    """Re-create the fold's train-only scaler (deterministic, identical to run_fold) and
    time the full per-epoch inference path: scale -> clip -> predict_proba, batch size 1."""
    from sklearn.preprocessing import StandardScaler
    lab = f"label_h{H}"
    labeled = ep[lab].notna().to_numpy()
    tr = labeled & (ep["fold"] != k).to_numpy()
    te = labeled & (ep["fold"] == k).to_numpy()
    X = ep[cols].to_numpy(np.float64)
    sc = StandardScaler().fit(X[tr])
    Xte = X[te]
    rng = np.random.RandomState(0)
    idx = rng.choice(len(Xte), size=min(N_LAT_CALLS + N_WARMUP, len(Xte)), replace=len(Xte) < N_LAT_CALLS + N_WARMUP)

    def infer(x):
        z = np.clip(np.nan_to_num(sc.transform(x), nan=0.0, posinf=0.0, neginf=0.0), -50, 50)
        return clf.predict_proba(z)[:, 1]

    for i in idx[:N_WARMUP]:
        infer(Xte[i:i + 1])
    ts = []
    for i in idx[N_WARMUP:]:
        t0 = time.perf_counter_ns(); infer(Xte[i:i + 1]); ts.append(time.perf_counter_ns() - t0)
    tracemalloc.start()
    infer(Xte[idx[0]:idx[0] + 1])
    _, peak_one = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    t0 = time.perf_counter_ns(); infer(Xte); t_batch = time.perf_counter_ns() - t0
    return {"latency_us_median": np.median(ts) / 1e3, "latency_us_p95": np.percentile(ts, 95) / 1e3,
            "n_timed_calls": len(ts), "batch_us_per_epoch": t_batch / 1e3 / len(Xte),
            "tracemalloc_peak_kb_one_inference": peak_one / 1024,
            "model_kb": len(pickle.dumps(clf)) / 1024, "scaler_kb": len(pickle.dumps(sc)) / 1024}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=15, choices=list(tp.HORIZONS))
    ap.add_argument("--model", default="LR", choices=["LR", "RF"])
    ap.add_argument("--patients", default=None, help="default: every patient whose processing is complete")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    H, M = a.horizon, a.model
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out = Path(a.out) if a.out else BASE / f"first_experiment_{M}_H{H}_{stamp}"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite earlier results")
    out.mkdir(parents=True)
    # Redirect the unchanged runner to the new directory (its OUT/CACHE are module globals).
    rte.OUT, rte.CACHE = out, out / "cache"
    t_start = time.time()
    proc = None
    try:
        import psutil
        proc = psutil.Process()
    except ImportError:
        pass

    # ---- 1. prepare (labels, units, folds, leakage assertions) -------------------------
    rte.prepare(a.patients.split(",") if a.patients else None)
    ds = pd.read_csv(out / "dataset_summary.csv")
    incl = ds.loc[ds["status"] == "included", "patient_id"].tolist()
    rte.log(f"first_experiment: model={M} H={H} reps={REPS} included={','.join(incl)}")

    # capture fitted models from the unchanged run_fold (same trick as resource_benchmark.py)
    captured = []
    _orig = rte.make_model

    def _capture(name):
        m = _orig(name)
        captured.append(m)
        return m
    rte.make_model = _capture

    qc_rows, pred_parts, res_rows, fold_rows = [], [], [], []
    for pid in incl:
        ep = pd.read_parquet(rte.CACHE / f"{pid}_epochs.parquet").sort_values(["rec_order", "epoch_idx"]).reset_index(drop=True)
        qc_rows.append(data_qc(ep, H))
        K = int(ep["fold"].max()) + 1
        for rep in REPS:
            cols = tp.feature_columns(rep)
            for k in range(K):
                captured.clear()
                if proc is not None:
                    rss0 = proc.memory_info().rss
                tracemalloc.start()
                t0 = time.perf_counter()
                res, why = rte.run_fold(ep, k, H, rep, "ALL", [M], cols)
                fit_s = time.perf_counter() - t0
                _, peak_fit = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                if why:
                    rte.log(f"  FOLD NOT EVALUATED {pid} {rep} k={k}: {why}")
                    fold_rows.append({"patient_id": pid, "representation": rep, "fold": k, "evaluated": False, "reason": why})
                    continue
                p = res[0]
                pred_parts.append(p)
                fm = ext_metrics(p["y_true"], p["y_prob"])
                tr_mask = ep[f"label_h{H}"].notna() & (ep["fold"] != k)
                fold_rows.append({"patient_id": pid, "representation": rep, "fold": k, "evaluated": True,
                                  "n_train": int(tr_mask.sum()),
                                  "n_train_pre": int((ep.loc[tr_mask, f"label_h{H}"] == "PREICTAL").sum()),
                                  "n_test": fm["n"], "n_test_pre": fm["n_pos"], **fm})
                lm = latency_and_memory(ep, k, H, cols, M, captured[0])
                res_rows.append({"patient_id": pid, "representation": rep, "fold": k, "n_features": len(cols),
                                 "train_plus_predict_sec": fit_s,
                                 "tracemalloc_peak_mb_train_fold": peak_fit / 2**20,
                                 "process_rss_mb": (proc.memory_info().rss / 2**20) if proc else np.nan, **lm})
            rte.log(f"  {pid} {rep}: {K} folds done")
    rte.make_model = _orig

    pred = pd.concat(pred_parts, ignore_index=True)
    folds = pd.DataFrame(fold_rows)
    qc = pd.DataFrame(qc_rows)
    resdf = pd.DataFrame(res_rows)

    # ---- 2. coverage: every labeled epoch predicted exactly once per representation -----
    cov = []
    for rep in REPS:
        pr = pred[pred["representation"] == rep]
        dup = int(pr.duplicated(["patient_id", "recording_id", "epoch_idx"]).sum())
        cov.append({"representation": rep, "n_predictions": len(pr), "n_labeled_epochs": int(qc["n_preictal"].sum() + qc["n_interictal"].sum()),
                    "duplicates": dup})
    cov = pd.DataFrame(cov)
    a_ = pred[pred.representation == "AVG"].set_index(["patient_id", "recording_id", "epoch_idx"]).sort_index()
    c_ = pred[pred.representation == "CW"].set_index(["patient_id", "recording_id", "epoch_idx"]).sort_index()
    same_test_set = a_.index.equals(c_.index) and (a_["y_true"].to_numpy() == c_["y_true"].to_numpy()).all()

    # ---- 3. metrics ------------------------------------------------------------------
    pat_rows = []
    for (pid, rep), g in pred.groupby(["patient_id", "representation"]):
        r = {"patient_id": pid, "representation": rep, "n_features": len(tp.feature_columns(rep)),
             **ext_metrics(g["y_true"], g["y_prob"]), **tp.seizure_metrics(g, H)}
        pat_rows.append(r)
    pat = pd.DataFrame(pat_rows)
    keys = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "auc_pr",
            "auc_pr_chance", "seizure_sensitivity", "fa_per_hour"]
    summ = []
    for rep in REPS:
        g = pat[pat.representation == rep]
        r = {"representation": rep, "model": M, "horizon_min": H, "n_features": len(tp.feature_columns(rep)),
             "n_patients": len(g), "n_test_epochs": int(g["n"].sum()), "n_preictal": int(g["n_pos"].sum()),
             "n_interictal": int(g["n_neg"].sum())}
        for kk in keys:
            r[f"{kk}_mean"], r[f"{kk}_sd"], r[f"{kk}_median"] = g[kk].mean(), g[kk].std(ddof=1), g[kk].median()
        pooled = ext_metrics(pred.loc[pred.representation == rep, "y_true"], pred.loc[pred.representation == rep, "y_prob"])
        for kk in ("tp", "fp", "tn", "fn", "accuracy", "precision", "recall", "specificity", "f1"):
            r[f"pooled_{kk}"] = pooled[kk]
        rr = resdf[resdf.representation == rep]
        r["inference_latency_us_median"] = rr["latency_us_median"].median()
        r["inference_latency_us_p95_median"] = rr["latency_us_p95"].median()
        r["batch_us_per_epoch_median"] = rr["batch_us_per_epoch"].median()
        r["model_kb_median"] = rr["model_kb"].median()
        r["scaler_kb_median"] = rr["scaler_kb"].median()
        r["tracemalloc_peak_kb_one_inference_median"] = rr["tracemalloc_peak_kb_one_inference"].median()
        r["tracemalloc_peak_mb_train_fold_median"] = rr["tracemalloc_peak_mb_train_fold"].median()
        r["process_rss_mb_max"] = rr["process_rss_mb"].max()
        summ.append(r)
    summ = pd.DataFrame(summ)

    # paired AVG vs CW per patient (patients are the independent units)
    from scipy.stats import wilcoxon
    pt = []
    for kk in ("roc_auc", "auc_pr", "balanced_accuracy", "f1", "recall", "specificity"):
        w = pat.pivot(index="patient_id", columns="representation", values=kk).dropna()
        d = w["CW"] - w["AVG"]
        try:
            pval = float(wilcoxon(w["CW"], w["AVG"]).pvalue) if (d != 0).any() else np.nan
        except ValueError:
            pval = np.nan
        pt.append({"metric": kk, "n_patients": len(w), "mean_AVG": w["AVG"].mean(), "mean_CW": w["CW"].mean(),
                   "mean_diff_CW_minus_AVG": d.mean(), "n_CW_better": int((d > 0).sum()),
                   "wilcoxon_p_two_sided": pval})
    pt = pd.DataFrame(pt)

    # ---- 4. reproduction check vs the earlier 'main' run (same code, same seed) ---------
    rep_rows = []
    for pid in incl:
        for rep in REPS:
            fs = list((HIST / "predictions").glob(f"main__{pid}__{rep}__ALL__*.parquet"))
            if not fs:
                rep_rows.append({"patient_id": pid, "representation": rep, "status": "no earlier prediction (new patient)"})
                continue
            old = pd.read_parquet(fs[0])
            old = old[(old["model"] == M) & (old["horizon_min"] == H)]
            new = pred[(pred.patient_id == pid) & (pred.representation == rep)]
            mg = new.merge(old, on=["recording_id", "epoch_idx"], suffixes=("", "_old"), how="outer", indicator=True)
            both = mg["_merge"] == "both"
            rep_rows.append({"patient_id": pid, "representation": rep, "status": "compared",
                             "n_new": len(new), "n_old": len(old), "n_matched": int(both.sum()),
                             "same_folds": bool((mg.loc[both, "fold"] == mg.loc[both, "fold_old"]).all()),
                             "same_labels": bool((mg.loc[both, "y_true"] == mg.loc[both, "y_true_old"]).all()),
                             "max_abs_dprob": float((mg.loc[both, "y_prob"] - mg.loc[both, "y_prob_old"]).abs().max())})
    repro = pd.DataFrame(rep_rows)

    # ---- 5. write -------------------------------------------------------------------
    tag = f"{M}_H{H}"
    for rep in REPS:
        pr = pred[pred.representation == rep].drop(columns=["info"])
        pr.to_parquet(out / f"predictions_{tag}_{rep}.parquet", index=False)
        pr.to_csv(out / f"predictions_{tag}_{rep}.csv", index=False)
    qc.to_csv(out / "data_qc.csv", index=False)
    cov.to_csv(out / "prediction_coverage.csv", index=False)
    folds.to_csv(out / f"metrics_per_fold_{tag}.csv", index=False)
    pat.to_csv(out / f"metrics_per_patient_{tag}.csv", index=False)
    pat[["patient_id", "representation", "tp", "fp", "tn", "fn"]].to_csv(out / f"confusion_matrices_{tag}.csv", index=False)
    summ.to_csv(out / f"metrics_summary_{tag}.csv", index=False)
    pt.to_csv(out / f"paired_test_AVG_vs_CW_{tag}.csv", index=False)
    resdf.to_csv(out / f"resources_per_fold_{tag}.csv", index=False)
    repro.to_csv(out / "reproduction_check_vs_main.csv", index=False)

    import sklearn
    import scipy
    cfg = {"created": rte.now(), "script": "src/run_first_experiment.py", "git": git_info(),
           "command": f"python src/run_first_experiment.py --horizon {H} --model {M}" + (f" --patients {a.patients}" if a.patients else ""),
           "model": M, "model_params": rte.make_model(M).get_params(), "horizon_min": H, "representations": list(REPS),
           "n_features": {r: len(tp.feature_columns(r)) for r in REPS}, "feature_names_14": tp.FEATURES,
           "channels_18": tp.CHANNELS, "seed": rte.SEED, "threshold": 0.5,
           "patients_included": incl, "patients_excluded": ds.loc[ds.status != "included", ["patient_id", "reason"]].to_dict("records"),
           "labeling": {"exclusion_min": tp.EXCLUSION_MIN, "guard_min": tp.GUARD_MIN, "epoch_sec": tp.EPOCH_SEC, "overlap": 0},
           "split": tp.SPLIT_SCHEME + "; identical folds for AVG and CW",
           "scaling": "StandardScaler fit on TRAIN labeled epochs of each fold only; z clipped to [-50, 50]",
           "class_imbalance": "class_weight='balanced' computed on the training fold; test set keeps its natural distribution",
           "timing_threads": "OMP/MKL/OpenBLAS = 1 (set before numpy import)",
           "same_test_epochs_AVG_CW": bool(same_test_set),
           "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "sklearn": sklearn.__version__, "scipy": scipy.__version__},
           "platform": platform.platform(), "runtime_sec": round(time.time() - t_start, 1)}
    (out / "experiment_config.json").write_text(json.dumps(cfg, indent=1, default=str), encoding="utf-8")
    rte.log(f"first_experiment finished in {time.time() - t_start:.0f}s -> {out}")
    print(summ.T.to_string())
    print(pt.to_string())
    print(repro.to_string())
    print(cov.to_string(), "same_test_set:", same_test_set)


if __name__ == "__main__":
    main()
