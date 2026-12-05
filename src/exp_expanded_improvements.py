"""
Controlled model-improvement experiments on the EXPANDED cohort (added 2026-11-07).
Pre-registered in outputs/expanded_cohort_improvements/PREREGISTRATION.md (written before any run).

Fixed for every experiment: the expanded-cohort cache (labels, units, outer LOSO folds) in
outputs/expanded_cohort_baseline/internal_data/cache, train-only scaling (same transform as run_fold),
class weighting, seed 42, metrics (thesis_pipeline.epoch_metrics / seizure_metrics). The outer TEST fold is
never used for any selection: every choice is made by inner Leave-One-Seizure-Group-Out on the outer TRAIN
portion (run_thesis_experiments.inner_splits), criterion = MEAN inner-validation ROC-AUC over usable inner folds.

  A  LR : factors C in {1.0 (baseline), 0.1, 0.01} selected by inner LOSO  x  features {raw, log10 power}
          variants C1_raw (= baseline, reproduced and asserted), Csel_raw, C1_log, Csel_log
  B  RF : min_samples_leaf in {2 (baseline), 10, 50} selected by inner LOSO (n_estimators 100, max_features
          sqrt, class_weight balanced unchanged); thresholds 0.5 and inner-selected T1 / T2 (E1 rules)
  C  TCN: ONE alternative: Adam learning rate 1e-4 instead of 1e-3; everything else (architecture, inner LOSO
          epoch selection on mean inner validation loss, patience 6, max 40 epochs, retraining on full outer
          TRAIN, seeds) unchanged.

  python src/exp_expanded_improvements.py lr|rf|tcn [--patients chb01,...]   # resumable per (patient, rep)
  python src/exp_expanded_improvements.py eval lr|rf|tcn                      # tables, tests, report
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
PROJECT = SRC.parent
os.environ.setdefault("EEG_RESULTS_ROOT", str(PROJECT / "outputs" / "expanded_cohort_baseline"))
import run_thesis_experiments as rte  # noqa: E402
import thesis_pipeline as tp          # noqa: E402

assert rte.RESULTS_ROOT.name == "expanded_cohort_baseline", rte.RESULTS_ROOT
ROOT = PROJECT / "outputs" / "expanded_cohort_improvements"
REPS, HS = ("AVG", "CW"), tuple(tp.HORIZONS)
LR_C_GRID = (1.0, 0.1, 0.01)              # baseline first (tie-break: closest to the baseline)
RF_LEAF_GRID = (2, 10, 50)                # baseline first
TCN_ALT_LR = 1e-4
# log10 only for strictly positive POWER features (V^2): total power (var) and absolute band powers.
# std/rms (amplitude), relative powers, ratios and spectral entropy are left unchanged.
LOG_FEATURES = ("var", "delta", "theta", "alpha", "beta")
SUBJECT_DUP = "chb21"                     # same subject as chb01 (PhysioNet); excluded in the subject-level analysis
N_JOBS = max(1, (os.cpu_count() or 2) - 1)


def exp_dir(name):
    d = ROOT / name
    (d / "parts").mkdir(parents=True, exist_ok=True)
    return d


def log(name, msg):
    line = f"- [{rte.now()}] {msg}"
    print(line, flush=True)
    with open(exp_dir(name) / "run_log.md", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def feat_name(col):
    return col[len("avg__"):] if col.startswith("avg__") else col.split("__")[0]


def transform(X, cols, use_log):
    """Stateless per-value transform (no fitting, no leakage). log10 on LOG_FEATURES columns only."""
    if not use_log:
        return X
    X = X.copy()
    idx = [i for i, c in enumerate(cols) if feat_name(c) in LOG_FEATURES]
    sub = X[:, idx]
    if not (sub > 0).all():
        raise ValueError(f"non-positive power value ({int((sub <= 0).sum())}) -- log not applied blindly")
    X[:, idx] = np.log10(sub)
    return X


def scaled(X, mask):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X[mask])
    assert sc.n_samples_seen_ == int(mask.sum())
    return np.clip(np.nan_to_num(sc.transform(X), nan=0.0, posinf=0.0, neginf=0.0), -50, 50)


def make_lr(C):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(class_weight="balanced", solver="lbfgs", max_iter=2000, random_state=rte.SEED, C=C)


def make_rf(leaf):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=100, class_weight="balanced", min_samples_leaf=leaf,
                                  n_jobs=-1, random_state=rte.SEED)


def _fit_score(make, cand, X, itr, va, y):
    Xs = scaled(X, itr)                     # inner TRAIN only
    clf = make(cand).fit(Xs[itr], y[itr])
    return clf.predict_proba(Xs[va])[:, list(clf.classes_).index(1)]


def inner_select(ep, X, y, tr, make, grid, parallel):
    """Inner LOSO over outer TRAIN. Returns (selected, table rows, oof scores per candidate, usable, n_groups)."""
    from sklearn.metrics import roc_auc_score
    usable, warns, n_groups = rte.inner_splits(ep, tr, y)
    jobs = [(c, j, itr, va) for c in grid for (j, itr, va) in usable]
    if parallel and len(jobs) > 1:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=N_JOBS)(delayed(_fit_score)(make, c, X, itr, va, y) for c, j, itr, va in jobs)
    else:
        res = [_fit_score(make, c, X, itr, va, y) for c, j, itr, va in jobs]
    oof = {c: np.full(len(y), np.nan) for c in grid}
    ifold = np.full(len(y), -1)
    aucs = {c: [] for c in grid}
    for (c, j, itr, va), s in zip(jobs, res):
        oof[c][va] = s
        ifold[va] = j
        aucs[c].append(float(roc_auc_score(y[va], s)))
    rows = [{"candidate": c, "mean_inner_auc": float(np.mean(aucs[c])) if aucs[c] else np.nan,
             "inner_aucs": ";".join(f"{a:.4f}" for a in aucs[c])} for c in grid]
    if usable:
        best = max(rows, key=lambda r: r["mean_inner_auc"])["mean_inner_auc"]
        sel = next(r["candidate"] for r in rows if r["mean_inner_auc"] >= best - 1e-12)   # baseline-first order
        how = "inner_loso_mean_auc"
    else:
        sel, how = grid[0], "fallback_baseline_no_usable_inner_fold"
    return sel, rows, oof, ifold, usable, warns, n_groups, how


def load_ep(pid):
    return pd.read_parquet(rte.CACHE / f"{pid}_epochs.parquet").sort_values(["rec_order", "epoch_idx"]).reset_index(drop=True)


def base_frame(ep, te, k, H, rep):
    timing = [c for c in ("rec_abs_start_sec", "rec_duration_sec") if c in ep.columns]
    b = ep.loc[te, ["patient_id", "recording_id", "epoch_idx", "t_start_sec", "target_seizure_id", "unit_id"] + timing].copy()
    b["fold"], b["horizon_min"], b["representation"] = k, H, rep
    return b


def baseline_preds(pid, rep):
    p = pd.read_parquet(rte.OUT / "predictions" / f"main__{pid}__{rep}__ALL__LR-RF-TCN.parquet")
    return p


# ---------------------------------------------------------------------------
# A: logistic regression
# ---------------------------------------------------------------------------
def run_lr_part(pid, rep):
    ep = load_ep(pid)
    cols = tp.feature_columns(rep)
    Xraw = ep[cols].to_numpy(np.float64)
    Xs_by = {"raw": Xraw, "log": transform(Xraw, cols, True)}
    K = int(ep["fold"].max()) + 1
    base = baseline_preds(pid, rep)
    preds, sel_rows = [], []
    for H in HS:
        lab = f"label_h{H}"
        labeled = ep[lab].notna().to_numpy()
        y = (ep[lab] == "PREICTAL").astype(int).to_numpy()
        for k in range(K):
            tr = labeled & (ep["fold"] != k).to_numpy()
            te = labeled & (ep["fold"] == k).to_numpy()
            fb = base_frame(ep, te, k, H, rep)
            for feat in ("raw", "log"):
                X = Xs_by[feat]
                t0 = time.time()
                sel, rows, _, _, usable, warns, ng, how = inner_select(ep, X, y, tr, make_lr, LR_C_GRID, parallel=True)
                Xs = scaled(X, tr)
                finals = {}
                for C in sorted({1.0, sel}):
                    clf = make_lr(C).fit(Xs[tr], y[tr])
                    finals[C] = clf.predict_proba(Xs[te])[:, list(clf.classes_).index(1)]
                for name, C in ((f"C1_{feat}", 1.0), (f"Csel_{feat}", sel)):
                    p = fb.copy()
                    p["variant"], p["param"], p["y_true"], p["y_prob"] = name, C, y[te], finals[C]
                    p["y_pred"] = (p["y_prob"] >= 0.5).astype(int)
                    preds.append(p)
                for r in rows:
                    sel_rows.append({"patient_id": pid, "representation": rep, "horizon_min": H, "outer_fold": k,
                                     "features": feat, **r, "selected": sel, "selection": how,
                                     "n_inner_folds": len(usable), "n_seizure_groups_outer_train": ng,
                                     "warnings": " | ".join(warns), "sec": time.time() - t0})
    P = pd.concat(preds, ignore_index=True)
    # reproduction check: C1_raw must equal the saved expanded-baseline LR predictions
    b = base[base.model == "LR"][["horizon_min", "fold", "recording_id", "epoch_idx", "y_prob"]]
    m = P[P.variant == "C1_raw"].merge(b, on=["horizon_min", "fold", "recording_id", "epoch_idx"], suffixes=("", "_base"))
    assert len(m) == (P.variant == "C1_raw").sum() == len(b), "baseline LR rows not matched"
    diff = float((m.y_prob - m.y_prob_base).abs().max())
    assert diff <= 1e-9, f"C1_raw does not reproduce the baseline LR (max |dp| {diff})"
    return P, pd.DataFrame(sel_rows), diff


# ---------------------------------------------------------------------------
# B: random forest
# ---------------------------------------------------------------------------
def run_rf_part(pid, rep):
    import exp_threshold_selection as e1     # T1 / T2 rules of E1 (unchanged)
    ep = load_ep(pid)
    cols = tp.feature_columns(rep)
    X = ep[cols].to_numpy(np.float64)
    K = int(ep["fold"].max()) + 1
    base = baseline_preds(pid, rep)
    preds, sel_rows = [], []
    for H in HS:
        lab = f"label_h{H}"
        labeled = ep[lab].notna().to_numpy()
        y = (ep[lab] == "PREICTAL").astype(int).to_numpy()
        for k in range(K):
            tr = labeled & (ep["fold"] != k).to_numpy()
            te = labeled & (ep["fold"] == k).to_numpy()
            t0 = time.time()
            sel, rows, oof, ifold, usable, warns, ng, how = inner_select(ep, X, y, tr, make_rf, RF_LEAF_GRID, parallel=False)
            assert not any((np.isfinite(o) & te).any() for o in oof.values()), "outer TEST scored by an inner model"
            thr = {"0.5": 0.5}
            if usable:
                s, ok = oof[sel], np.isfinite(oof[sel])
                fr = ep.loc[ok, ["patient_id", "recording_id", "epoch_idx", "t_start_sec", "target_seizure_id",
                                 "rec_abs_start_sec", "rec_duration_sec"]].copy()
                fr["y_true"], fr["score"], fr["fold"] = y[ok], s[ok], ifold[ok]
                thr["T1"] = e1.select_t1(s[ok], y[ok])[0]
                thr["T2"] = e1.select_t2(fr, H)[0]
            else:
                thr["T1"] = thr["T2"] = 0.5
            Xs = scaled(X, tr)
            finals = {}
            for leaf in sorted({RF_LEAF_GRID[0], sel}):
                clf = make_rf(leaf).fit(Xs[tr], y[tr])
                finals[leaf] = clf.predict_proba(Xs[te])[:, list(clf.classes_).index(1)]
            fb = base_frame(ep, te, k, H, rep)
            for name, leaf, pol in (("leaf2_0.5", 2, "0.5"), ("sel_0.5", sel, "0.5"), ("sel_T1", sel, "T1"), ("sel_T2", sel, "T2")):
                p = fb.copy()
                p["variant"], p["param"], p["threshold"] = name, leaf, thr[pol]
                p["y_true"], p["y_prob"] = y[te], finals[leaf]
                p["y_pred"] = (p["y_prob"] >= thr[pol]).astype(int)
                preds.append(p)
            for r in rows:
                sel_rows.append({"patient_id": pid, "representation": rep, "horizon_min": H, "outer_fold": k, **r,
                                 "selected": sel, "selection": how, "thr_T1": thr["T1"], "thr_T2": thr["T2"],
                                 "n_inner_folds": len(usable), "n_seizure_groups_outer_train": ng,
                                 "warnings": " | ".join(warns), "sec": time.time() - t0})
    P = pd.concat(preds, ignore_index=True)
    b = base[base.model == "RF"][["horizon_min", "fold", "recording_id", "epoch_idx", "y_prob"]]
    m = P[P.variant == "leaf2_0.5"].merge(b, on=["horizon_min", "fold", "recording_id", "epoch_idx"], suffixes=("", "_base"))
    assert len(m) == len(b), "baseline RF rows not matched"
    diff = float((m.y_prob - m.y_prob_base).abs().max())
    assert diff <= 1e-9, f"leaf2 does not reproduce the baseline RF (max |dp| {diff})"
    return P, pd.DataFrame(sel_rows), diff


# ---------------------------------------------------------------------------
# C: TCN, one alternative (learning rate 1e-4), unchanged nested protocol
# ---------------------------------------------------------------------------
def run_tcn_part(pid, rep):
    ep = load_ep(pid)
    cols = tp.feature_columns(rep)
    K = int(ep["fold"].max()) + 1
    saved_lr = rte.TCN_LR
    rte.TCN_LR = TCN_ALT_LR
    rte.TCN_LOG.clear()
    parts = []
    try:
        for H in HS:
            for k in range(K):
                res, why = rte.run_fold(ep, k, H, rep, "ALL", ["TCN"], cols)
                if why:
                    raise RuntimeError(f"fold not evaluated {pid} {rep} H{H} k{k}: {why}")
                parts += res
    finally:
        rte.TCN_LR = saved_lr
    P = pd.concat(parts, ignore_index=True).rename(columns={"model": "variant"})
    P["variant"] = "lr1e-4"
    recs = [dict(r, learning_rate=TCN_ALT_LR) for r in rte.TCN_LOG]
    return P, recs


def run(name, patients=None):
    ds = pd.read_csv(rte.OUT / "dataset_summary.csv")
    pats = [p for p in (patients or ds.loc[ds.status == "included", "patient_id"].tolist())
            if p in set(ds.loc[ds.status == "included", "patient_id"])]
    d = exp_dir(name)
    log(name, f"start {name}: patients {','.join(pats)}; n_jobs {N_JOBS}")
    t_all = time.time()
    for pid in pats:
        for rep in REPS:
            fp = d / "parts" / f"predictions__{pid}__{rep}.parquet"
            if fp.exists():
                log(name, f"skip existing {fp.name}")
                continue
            t0 = time.time()
            if name == "lr":
                P, S, diff = run_lr_part(pid, rep)
                extra = f"baseline reproduced (max |dp| {diff:.1e})"
            elif name == "rf":
                P, S, diff = run_rf_part(pid, rep)
                extra = f"baseline reproduced (max |dp| {diff:.1e})"
            else:
                P, recs = run_tcn_part(pid, rep)
                S = None
                (d / "parts" / f"tcn_training__{pid}__{rep}.json").write_text(
                    json.dumps(recs, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
                sel = [r["best_epoch"] for r in recs]
                extra = f"selected epochs {sel}"
            if S is not None:
                S.to_csv(d / "parts" / f"selection__{pid}__{rep}.csv", index=False)
            tmp = fp.with_name(fp.name + ".partial")
            P.to_parquet(tmp, index=False)
            os.replace(tmp, fp)
            log(name, f"{pid} {rep}: {len(P)} rows ({time.time() - t0:.0f}s) {extra}")
    log(name, f"done {name} in {time.time() - t_all:.0f}s")


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
METRICS = ["roc_auc", "auc_pr", "auc_pr_lift", "balanced_accuracy", "recall", "specificity", "precision", "f1",
           "seizure_sensitivity", "chance_sensitivity", "sens_minus_chance", "fa_per_hour"]


def evaluate_frame(P, keys):
    inv = pd.read_csv(rte.OUT / "seizure_inventory.csv")
    complete = {H: tp.complete_seizure_ids(inv, H) for H in HS}
    rows, frows = [], []
    for key, g in P.groupby(keys):
        H = int(dict(zip(keys, key))["horizon_min"])
        m = tp.epoch_metrics(g["y_true"], g["y_prob"])          # threshold-free AUCs (+ counts at 0.5, replaced below)
        y, yp = g["y_true"].to_numpy(int), g["y_pred"].to_numpy(int)
        TP, FP = int(((yp == 1) & (y == 1)).sum()), int(((yp == 1) & (y == 0)).sum())
        TN, FN = int(((yp == 0) & (y == 0)).sum()), int(((yp == 0) & (y == 1)).sum())
        rec, spec = TP / max(TP + FN, 1), TN / max(TN + FP, 1)
        prec = TP / (TP + FP) if TP + FP else np.nan
        m.update(tp=TP, fp=FP, tn=TN, fn=FN, recall=rec, specificity=spec, precision=prec,
                 f1=2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else np.nan, balanced_accuracy=(rec + spec) / 2)
        s = tp.seizure_metrics(g, H, complete=complete[H])
        rows.append({**dict(zip(keys, key)), "n_folds": g["fold"].nunique(), **m, **s,
                     "auc_pr_lift": m["auc_pr"] / m["prevalence"], "sens_minus_chance": s["seizure_sensitivity"] - s["chance_sensitivity"]})
        for k, gf in g.groupby("fold"):
            mf = tp.epoch_metrics(gf["y_true"], gf["y_prob"])
            frows.append({**dict(zip(keys, key)), "fold": k, "n": mf["n"], "n_pos": mf["n_pos"], "roc_auc": mf["roc_auc"],
                          "auc_pr": mf["auc_pr"], "tp": int(((gf.y_pred == 1) & (gf.y_true == 1)).sum()),
                          "fp": int(((gf.y_pred == 1) & (gf.y_true == 0)).sum())})
    return pd.DataFrame(rows), pd.DataFrame(frows)


def holm(p):
    import thesis_report as trp
    return trp.holm(p)


def paired_tests(pm, variant_a, variant_b, family, exclude=()):
    from scipy.stats import wilcoxon
    rows = []
    for (rep, H), g in pm[~pm.patient_id.isin(exclude)].groupby(["representation", "horizon_min"]):
        for met in ["roc_auc", "auc_pr", "seizure_sensitivity", "sens_minus_chance", "fa_per_hour", "balanced_accuracy"]:
            A = g[g.variant == variant_a].set_index("patient_id")[met]
            B = g[g.variant == variant_b].set_index("patient_id")[met]
            j = A.dropna().index.intersection(B.dropna().index)
            d = (A[j] - B[j]).to_numpy()
            p = float(wilcoxon(A[j], B[j]).pvalue) if len(j) >= 5 and np.any(d != 0) else np.nan
            rows.append({"family": family, "representation": rep, "horizon_min": H, "metric": met,
                         "A": variant_a, "B": variant_b, "n_patients": len(j), "mean_A": float(A[j].mean()),
                         "mean_B": float(B[j].mean()), "mean_diff": float(d.mean()) if len(j) else np.nan,
                         "median_diff": float(np.median(d)) if len(j) else np.nan,
                         "n_A_higher": int((d > 0).sum()), "n_A_lower": int((d < 0).sum()), "p_wilcoxon": p})
    return rows


def evaluate(name):
    d = exp_dir(name)
    P = pd.concat([pd.read_parquet(f) for f in sorted((d / "parts").glob("predictions__*.parquet"))], ignore_index=True)
    if name == "tcn":     # paired comparator: the expanded-baseline TCN (lr 1e-3) on the identical epochs
        B = pd.concat([pd.read_parquet(f) for f in sorted((rte.OUT / "predictions").glob("main__*__ALL__LR-RF-TCN.parquet"))])
        B = B[B.model == "TCN"].rename(columns={"model": "variant"}).assign(variant="baseline_lr1e-3")
        P = pd.concat([B[P.columns.intersection(B.columns)], P[P.columns.intersection(B.columns)]], ignore_index=True)
    keys = ["patient_id", "variant", "representation", "horizon_min"]
    chk = P.groupby(["variant", "representation", "horizon_min"]).size().unstack()
    assert chk.nunique().max() == 1, f"variants are not evaluated on identical epoch counts:\n{chk}"
    pm, fm = evaluate_frame(P, keys)
    pm.to_csv(d / "patient_metrics.csv", index=False)
    fm.to_csv(d / "fold_metrics.csv", index=False)
    agg = {f"{c}_{s}": (c, s) for c in METRICS for s in ("mean", "median", "std")}
    summ = pm.groupby(["variant", "representation", "horizon_min"]).agg(n_patients=("patient_id", "nunique"), **agg).reset_index()
    cm = pm.groupby(["variant", "representation", "horizon_min"])[["tp", "fp", "tn", "fn", "n_seizures", "n_predicted",
                                                                   "n_false_alarms", "interictal_hours"]].sum().reset_index()
    cm["fa_per_hour_pooled"] = cm["n_false_alarms"] / cm["interictal_hours"]
    summ = summ.merge(cm, on=["variant", "representation", "horizon_min"])
    summ.to_csv(d / "summary.csv", index=False)
    cm.to_csv(d / "confusion_matrices.csv", index=False)
    comps = {"lr": [("Csel_raw", "C1_raw"), ("C1_log", "C1_raw"), ("Csel_log", "C1_raw")],
             "rf": [("sel_0.5", "leaf2_0.5"), ("sel_T1", "sel_0.5"), ("sel_T2", "sel_0.5")],
             "tcn": [("lr1e-4", "baseline_lr1e-3")]}[name]
    rows = []
    for scope, excl in (("all_cases", ()), ("unique_subjects_excl_chb21", (SUBJECT_DUP,))):
        for a, b in comps:
            for r in paired_tests(pm, a, b, f"{name}:{a}_vs_{b}", excl):
                rows.append({"scope": scope, **r})
    T = pd.DataFrame(rows)
    T["p_holm"] = np.nan
    for _, idx in T.groupby(["scope", "family", "metric"]).groups.items():   # Holm over the 6 rep x H configurations
        T.loc[idx, "p_holm"] = holm(T.loc[idx, "p_wilcoxon"].to_numpy())
    T.to_csv(d / "paired_tests.csv", index=False)
    if name == "tcn":
        recs = []
        for f in sorted((d / "parts").glob("tcn_training__*.json")):
            recs += json.loads(f.read_text())
        base = []
        for f in sorted((rte.OUT / "tcn_training").glob("main__*.json")):
            base += json.loads(f.read_text())
        diag = []
        for tag, R in (("baseline_lr1e-3", base), ("lr1e-4", recs)):
            for r in R:
                ifs = r.get("inner_folds", [])
                diag.append({"variant": tag, "patient_id": r["patient_id"], "representation": r["representation"],
                             "horizon_min": r["horizon_min"], "outer_fold": r["outer_fold"], "best_epoch": r["best_epoch"],
                             "stop_epoch": r.get("stop_epoch"), "best_mean_val_loss": r.get("best_mean_val_loss"),
                             "val_loss_epoch1": (r.get("mean_val_loss") or [np.nan])[0],
                             "untrained_ratio_note": "", "final_train_loss_last": (r.get("final_train_loss") or [np.nan])[-1],
                             "inner_train_loss_last_mean": float(np.mean([f["train_loss"][-1] for f in ifs])) if ifs else np.nan,
                             "fit_sec": r.get("fit_sec")})
        D = pd.DataFrame(diag)
        D.to_csv(d / "tcn_training_diagnostics.csv", index=False)
    log(name, f"eval {name}: {len(pm)} patient rows, {len(T)} tests")
    return pm, summ, T


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["lr", "rf", "tcn", "eval"])
    ap.add_argument("what", nargs="?")
    ap.add_argument("--patients", default=None)
    a = ap.parse_args()
    if a.stage == "eval":
        evaluate(a.what)
    else:
        run(a.stage, a.patients.split(",") if a.patients else None)
