"""
Runner for the final thesis experiments.

Since 2026-11-01 the split is patient-specific Leave-One-Seizure-Group-Out (LOSO,
thesis_pipeline.assign_folds). Since the 2026-11-01 reorganization, machine-readable results
go to outputs/internal_data/ and the readable per-model reports to
outputs/<AVG|CHANNEL_WISE>/H<HH>_<H>min/<LR|RF|TCN>/report.md (report stage). The earlier
capped grouped K-fold results in outputs/final_thesis_experiments/ and the preliminary LOSO
run in outputs/loso_experiments/ are HISTORICAL and are never written by this runner
(guarded in log/prepare/run_models).

Run from the project root (or use main.py, the PyCharm entry point, with the same arguments):
  python src/run_thesis_experiments.py prepare [--patients chb01,chb02]   # Phase 1-2
  python src/run_thesis_experiments.py models  [--patients ...] [--models LR,RF,TCN]
                                               [--reps AVG,CW] [--groups ALL,TIME,SPEC] [--tag smoke]
  python src/run_thesis_experiments.py report                              # Phase 5 tables, figures, report.md

Every stage appends to experiment_run_log.md. Nothing outside OUT is written;
legacy and historical outputs are untouched.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import chbmit_pipeline as cp
import thesis_pipeline as tp

OUTPUTS = tp.PROJECT_ROOT / "outputs"
HISTORICAL_KFOLD_OUT = OUTPUTS / "final_thesis_experiments"   # read-only (capped K-fold)
# Preliminary LOSO prepare + smoke run of 2026-11-01 (before the output reorganization); kept, read-only.
HISTORICAL_LOSO_PRELIM_OUT = OUTPUTS / "loso_experiments"
PROTECTED_OUTS = (HISTORICAL_KFOLD_OUT, HISTORICAL_LOSO_PRELIM_OUT)
# Since the 2026-11-01 reorganization: machine-readable results (cache, predictions, CSV, JSON,
# figures, run log) go to outputs/internal_data/; readable per-model reports go to
# outputs/<AVG|CHANNEL_WISE>/H<HH>_<H>min/<LR|RF|TCN>/report.md (written by final_reports.py).
# Results root (2026-11-07): default = outputs/ (unchanged baseline layout). A NEW cohort analysis sets
# EEG_RESULTS_ROOT (e.g. outputs/expanded_cohort_baseline) so that internal_data/, the report tree
# <AVG|CHANNEL_WISE>/... and FINAL_COMPARISON.md are written there and the baseline is never touched.
RESULTS_ROOT = Path(os.environ["EEG_RESULTS_ROOT"]).resolve() if os.environ.get("EEG_RESULTS_ROOT") else OUTPUTS


def results_root() -> Path:
    """Report-tree root, resolved at CALL time: EEG_RESULTS_ROOT if set, else the CURRENT value of OUTPUTS
    (so code/tests that redirect rte.OUTPUTS keep redirecting the report tree, as before 2026-11-07)."""
    return Path(os.environ["EEG_RESULTS_ROOT"]).resolve() if os.environ.get("EEG_RESULTS_ROOT") else OUTPUTS
# Timeline fallback (2026-11-07): "edf_header" = when a case's summary has no clock times (chb24), take
# recording start times from the EDF headers (cp.edf_header_timeline). Default "none" = unchanged.
TIMELINE_FALLBACK = os.environ.get("EEG_TIMELINE_FALLBACK", "none")
OUT = RESULTS_ROOT / "internal_data"
CACHE = OUT / "cache"
FINAL_REP_DIRS = {"AVG": "AVG", "CW": "CHANNEL_WISE"}   # representation code -> report folder
FINAL_MODELS = ("LR", "RF", "TCN")
SEED = 42


def final_dir(rep: str, H: int, model: str) -> Path:
    """Report folder of one (representation, horizon, model), e.g. ('CW', 30, 'TCN') ->
    outputs/CHANNEL_WISE/H30_30min/TCN."""
    if H not in tp.HORIZONS or model not in FINAL_MODELS:
        raise ValueError(f"unknown horizon/model: {H}, {model}")
    return results_root() / FINAL_REP_DIRS[rep] / f"H{H:02d}_{H}min" / model


def now():
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def guard_historical():
    """Refuse to write into a historical results folder (results must not be mixed)."""
    if any(Path(OUT).resolve() == p.resolve() for p in PROTECTED_OUTS):
        raise RuntimeError(f"{OUT} holds historical results and is read-only; use outputs/internal_data")


def log(msg: str):
    guard_historical()
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"- [{now()}] {msg}"
    print(line, flush=True)
    with open(OUT / "experiment_run_log.md", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def complete_patients(index) -> tuple[list[str], pd.DataFrame]:
    plan = pd.read_csv(tp.V1_DIR / "processing_plan.csv")
    rows = []
    for pid, g in plan.groupby("patient_id"):
        n_ck = sum(all(p.exists() for p in cp.checkpoint_paths(tp.CKPT_DIR, pid, r)) for r in g["recording_id"])
        rows.append({"patient_id": pid, "n_planned": len(g), "n_checkpointed": n_ck,
                     "processing_complete": n_ck == len(g)})
    st = pd.DataFrame(rows)
    return st.loc[st["processing_complete"], "patient_id"].tolist(), st


# ---------------------------------------------------------------------------
# Phase 1-2
# ---------------------------------------------------------------------------
def prepare(patients: list[str] | None):
    guard_historical()
    existing = sorted((OUT / "predictions").glob("*.parquet")) if (OUT / "predictions").exists() else []
    if existing:   # the cache/split define the folds of existing predictions: never re-derive them silently
        raise RuntimeError(f"{len(existing)} prediction file(s) already exist in {OUT / 'predictions'}; "
                           "prepare would overwrite the cache/split they depend on. Resume with the 'models' stage.")
    CACHE.mkdir(parents=True, exist_ok=True)
    index = cp.load_corpus_index(cp.META_DIR)
    done, status = complete_patients(index)
    if patients is None:
        patients = done
    log(f"prepare: results root {results_root()}; timeline fallback {TIMELINE_FALLBACK}")
    log(f"prepare: complete patients {len(done)}/24: {','.join(done)}; preparing {','.join(patients)}")
    qc_rows, sz_rows, rec_rows, man_rows, cov_rows, pat_rows, link_rows = [], [], [], [], [], [], []
    for pid in patients:
        t0 = time.time()
        hdr = None
        if TIMELINE_FALLBACK == "edf_header" and not cp.summary_has_clock_times(index, pid):
            hdr = cp.edf_header_timeline(index, pid, cp.EDF_DIR)
            log(f"prepare {pid}: summary has no clock times -> EDF-header timeline ({len(hdr)} files)")
        ep, rec_table, seizures, rep = tp.load_patient_epochs(index, pid, header_timeline=hdr)
        rep["processing_complete"] = pid in done
        rec_rows.append(rep)
        if ep.empty:
            pat_rows.append({"patient_id": pid, "status": "excluded", "reason": "no loaded recordings"})
            continue
        tp.add_labels(ep)
        for H in tp.HORIZONS:
            tp.validate_labels(ep, H)
            vc = ep[f"reason_h{H}"].fillna(ep[f"label_h{H}"]).value_counts()
            qc_rows.append({"patient_id": pid, "horizon_min": H, "n_epochs": len(ep),
                            **{k: int(vc.get(k, 0)) for k in ["PREICTAL", "INTERICTAL"] + tp.LABEL_REASONS}})
        unit_of, pairs = tp.build_split_units(ep)
        for a, b in pairs:
            link_rows.append({"patient_id": pid, "recording_a": a, "recording_b": b})
        ut, K = tp.assign_folds(ep, unit_of)
        # seizure inventory: every annotated seizure, with its fate per horizon
        for _, s in seizures.iterrows():
            row = {"patient_id": pid, "seizure_id": s["seizure_id"], "recording_id": s["recording_id"],
                   "onset_sec": s["onset_sec"], "duration_sec": s["duration_sec"],
                   "recording_loaded": s["recording_id"] in set(ep["recording_id"])}
            for H in tp.HORIZONS:
                row[f"n_preictal_h{H}"] = int(((ep[f"label_h{H}"] == "PREICTAL") & (ep["target_seizure_id"] == s["seizure_id"])).sum())
            sz_rows.append(row)
        # observed preictal duration per seizure / horizon (flags partially observed intervals)
        av = tp.preictal_availability(ep, seizures["seizure_id"])
        for row in sz_rows:
            if row["patient_id"] != pid:
                continue
            for H in tp.HORIZONS:
                a = av[(av.seizure_id == row["seizure_id"]) & (av.horizon_min == H)].iloc[0]
                row[f"available_preictal_min_h{H}"] = a["available_preictal_min"]
                row[f"incomplete_observation_h{H}"] = bool(a["incomplete_observation"])
                row[f"missing_reasons_h{H}"] = a["missing_reasons"]
        n_sz_units = int((ut["n_pre_ref"] > 0).sum())
        inter_h = float((ep["label_h5"] == "INTERICTAL").sum() * tp.EPOCH_SEC / 3600)
        status_row = {"patient_id": pid, "processing_complete": pid in done,
                      "n_recordings_loaded": ep["recording_id"].nunique(),
                      "n_recordings_seizure_free": int((ep.groupby("recording_id")["recording_n_seizures"].first() == 0).sum()),
                      "timeline_available": bool(ep["timeline_available"].all()),
                      "timeline_source": "edf_header" if hdr is not None else "summary",
                      "n_units": len(ut), "n_seizure_units_h5": n_sz_units, "n_folds": K,
                      "n_seizures_annotated": len(seizures),
                      "n_seizures_with_preictal_h5": int(ep.loc[ep["label_h5"] == "PREICTAL", "target_seizure_id"].nunique()),
                      "n_seizures_with_preictal_h30": int(ep.loc[ep["label_h30"] == "PREICTAL", "target_seizure_id"].nunique()),
                      "interictal_hours": inter_h, "recorded_hours": len(ep) * tp.EPOCH_SEC / 3600}
        if K == 0:
            status_row.update(status="excluded", reason=f"only {n_sz_units} split unit(s) with PREICTAL at H=5 (< {tp.MIN_SEIZURE_UNITS})")
        elif inter_h < cp.MIN_INTERICTAL_HOURS:
            status_row.update(status="excluded", reason=f"interictal {inter_h:.2f} h < {cp.MIN_INTERICTAL_HOURS} h")
            K = 0
        else:
            cov, fold = tp.validate_folds(ep, unit_of, ut, K)
            cov_rows.append(cov)
            ep["fold"] = fold.to_numpy()
            status_row.update(status="included", reason="")
            if not cov["test_both_classes"].all():
                status_row["reason"] = f"{int((~cov['test_both_classes']).sum())} (fold,H) test sets lack a class (reported, kept)"
        pat_rows.append(status_row)
        ep["unit_id"] = ep["recording_id"].map(unit_of)
        if "fold" not in ep:
            ep["fold"] = -1
        for (rid, uid, f), g in ep.groupby(["recording_id", "unit_id", "fold"]):
            man_rows.append({"patient_id": pid, "recording_id": rid, "unit_id": uid, "fold": int(f),
                             "block_id": g["block_id"].iloc[0], "n_epochs": len(g),
                             "recording_n_seizures": int(g["recording_n_seizures"].iloc[0]),
                             **{f"n_pre_h{H}": int((g[f"label_h{H}"] == "PREICTAL").sum()) for H in tp.HORIZONS},
                             **{f"n_inter_h{H}": int((g[f"label_h{H}"] == "INTERICTAL").sum()) for H in tp.HORIZONS}})
        keep = ["patient_id", "recording_id", "epoch_idx", "t_start_sec", "y_seizure", "target_seizure_id",
                "unit_id", "fold", "rec_order", "rec_abs_start_sec", "rec_duration_sec"] + \
               [f"label_h{H}" for H in tp.HORIZONS] + \
               [f"reason_h{H}" for H in tp.HORIZONS] + tp.feature_columns("CW") + tp.feature_columns("AVG")
        ep[keep].to_parquet(CACHE / f"{pid}_epochs.parquet", index=False)
        log(f"prepare {pid}: epochs={len(ep)} units={len(ut)} sz_units={n_sz_units} K={K} "
            f"status={status_row['status']} {status_row['reason']} ({time.time() - t0:.0f}s)")
    pd.concat(rec_rows).to_csv(OUT / "recording_inventory.csv", index=False)
    pd.DataFrame(qc_rows).to_csv(OUT / "labeling_qc.csv", index=False)
    pd.DataFrame(sz_rows).to_csv(OUT / "seizure_inventory.csv", index=False)
    pd.DataFrame(man_rows).to_csv(OUT / "split_manifest.csv", index=False)
    pd.DataFrame(link_rows, columns=["patient_id", "recording_a", "recording_b"]).to_csv(OUT / "split_unit_links.csv", index=False)
    (pd.concat(cov_rows) if cov_rows else pd.DataFrame()).to_csv(OUT / "split_validation.csv", index=False)
    ps = pd.DataFrame(pat_rows).merge(status, on="patient_id", how="left", suffixes=("", "_plan"))
    ps.to_csv(OUT / "dataset_summary.csv", index=False)
    log(f"prepare finished: {int((ps['status'] == 'included').sum())} included / {len(ps)} prepared")


# ---------------------------------------------------------------------------
# Phase 3 models
# ---------------------------------------------------------------------------
TCN_SEQ_LEN = 10
TCN_HIDDEN, TCN_KERNEL = 16, 3
TCN_MAX_EPOCHS, TCN_PATIENCE, TCN_LR, TCN_BATCH = 40, 6, 1e-3, 64   # initial, untuned configuration
TCN_MIN_DELTA = 1e-4             # improvement needed to reset patience (unchanged)
TCN_FALLBACK_EPOCHS = 20         # existing fixed budget, used ONLY when no valid inner fold exists (flagged)
TCN_LOG: list[dict] = []         # one training record per TCN outer fold (filled by run_fold)


def make_model(name):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    if name == "LR":
        return LogisticRegression(class_weight="balanced", solver="lbfgs", max_iter=2000, random_state=SEED)
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, class_weight="balanced", min_samples_leaf=2,
                                      n_jobs=-1, random_state=SEED)
    raise ValueError(name)


def sequences(Xs: np.ndarray, rec: np.ndarray, idx: np.ndarray, L=TCN_SEQ_LEN):
    """Causal windows ending at each row in idx (rows sorted by recording, epoch).
    History stays inside the same recording (same split unit); the first L-1
    epochs of a recording are left-padded by repeating the first epoch, so every
    labeled epoch gets a prediction (identical test epochs to LR/RF)."""
    out = np.empty((len(idx), L, Xs.shape[1]), np.float32)
    starts = {}
    for i, r in enumerate(rec):
        starts.setdefault(r, i)
    for j, t in enumerate(idx):
        s0 = starts[rec[t]]
        w = np.arange(t - L + 1, t + 1)
        w = np.maximum(w, s0)
        out[j] = Xs[w]
    return out


def build_tcn(n_feat, seed):
    """Fresh TinyTCNBinary (same architecture as EEG_TCN_loso_binary.ipynb), seeded init."""
    import torch
    from torch import nn

    class CausalConv1d(nn.Module):
        def __init__(self, cin, cout, k, d):
            super().__init__()
            self.pad = (k - 1) * d
            self.conv = nn.Conv1d(cin, cout, k, dilation=d)

        def forward(self, x):
            return self.conv(nn.functional.pad(x, (self.pad, 0)))

    class TinyTCNBinary(nn.Module):  # same architecture as EEG_TCN_loso_binary.ipynb
        def __init__(self, n_features, hidden=16, kernel_size=3):
            super().__init__()
            self.block1 = CausalConv1d(n_features, hidden, kernel_size, 1)
            self.block2 = CausalConv1d(hidden, hidden, kernel_size, 2)
            self.block3 = CausalConv1d(hidden, hidden, kernel_size, 4)
            self.relu = nn.ReLU()
            self.classifier = nn.Linear(hidden, 1)

        def forward(self, x):
            x = x.transpose(1, 2)
            x = self.relu(self.block1(x)); x = self.relu(self.block2(x)); x = self.relu(self.block3(x))
            return self.classifier(x[:, :, -1]).squeeze(-1)

    torch.manual_seed(seed); np.random.seed(seed)
    return TinyTCNBinary(n_feat, TCN_HIDDEN, TCN_KERNEL)


def pos_weight(y) -> float:
    """BCE pos_weight = n_neg / n_pos of the labels it is trained on (TRAIN data only)."""
    y = np.asarray(y)
    n_pos = int(y.sum())
    return (len(y) - n_pos) / n_pos


class _TCNRun:
    """One TCN being trained epoch by epoch (Adam, BCEWithLogits with pos_weight, batch 64,
    seeded shuffling) -- the unchanged training settings, factored out so that several
    inner-validation models can be advanced in lockstep."""

    def __init__(self, Xtr, ytr, n_feat, seed):
        import torch
        from torch import nn
        self.torch = torch
        self.model = build_tcn(n_feat, seed)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=TCN_LR)
        self.pw = pos_weight(ytr)
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([self.pw], dtype=torch.float32))
        self.Xt, self.yt = torch.from_numpy(Xtr), torch.from_numpy(np.asarray(ytr).astype(np.float32))
        self.g = torch.Generator().manual_seed(seed)

    def train_epoch(self) -> float:
        """One pass over the training data; returns the sample-weighted mean training loss."""
        self.model.train()
        perm = self.torch.randperm(len(self.Xt), generator=self.g)
        tot = 0.0
        for s in range(0, len(self.Xt), TCN_BATCH):
            b = perm[s:s + TCN_BATCH]
            self.opt.zero_grad(); loss = self.loss_fn(self.model(self.Xt[b]), self.yt[b]); loss.backward(); self.opt.step()
            tot += loss.item() * len(b)
        return tot / len(self.Xt)

    def loss(self, X, y) -> float:
        self.model.eval()
        with self.torch.no_grad():
            return self.loss_fn(self.model(self.torch.from_numpy(X)),
                                self.torch.from_numpy(np.asarray(y).astype(np.float32))).item()


class EarlyStopping:
    """Patience on a validation-loss sequence (epochs are 1-based). An epoch improves when its
    loss is < best - min_delta. step() returns True when `patience` epochs in a row did not
    improve. best_epoch is the epoch with the lowest loss seen so far (no minimum is imposed)."""

    def __init__(self, patience=TCN_PATIENCE, min_delta=TCN_MIN_DELTA):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.best_epoch, self.bad = np.inf, 0, 0

    def step(self, epoch: int, loss: float) -> bool:
        if loss < self.best - self.min_delta:
            self.best, self.best_epoch, self.bad = loss, epoch, 0
        else:
            self.bad += 1
        return self.bad >= self.patience


def train_tcn(Xtr, ytr, Xva, yva, n_feat, seed, n_epochs=TCN_FALLBACK_EPOCHS):
    """FINAL training: a fresh TCN trained from scratch on (Xtr, ytr) for exactly n_epochs, with
    no validation hold-out (Xva/yva must be None; kept in the signature for callers such as
    resource_benchmark.fit_capture, which read result[0]). Returns (model, n_epochs, False, train_loss_history)."""
    assert Xva is None and yva is None, "final TCN training uses no validation data"
    run = _TCNRun(Xtr, ytr, n_feat, seed)
    hist = [run.train_epoch() for _ in range(int(n_epochs))]
    run.model.eval()
    return run.model, int(n_epochs), False, hist


def scale_train_only(X, fit_mask):
    """StandardScaler fit on the rows in fit_mask only; z clipped to [-50, 50] (same transform as run_fold)."""
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X[fit_mask])
    assert sc.n_samples_seen_ == int(fit_mask.sum())
    Xs = np.clip(np.nan_to_num(sc.transform(X), nan=0.0, posinf=0.0, neginf=0.0), -50, 50)
    return Xs.astype(np.float32), sc


def inner_splits(ep, tr, y_all):
    """Inner Leave-One-Seizure-Group-Out over outer TRAIN only.

    The outer folds other than the outer test fold already partition the outer TRAIN units
    into one seizure group each (+ its deterministically assigned seizure-free units), with
    whole recordings / split units (cross-recording seizure links kept). Inner fold j uses
    outer fold j as VALIDATION and the remaining outer-TRAIN folds as inner TRAIN. A fold is
    usable only if both its validation and inner-train part contain both classes at this
    horizon; otherwise it is skipped with a warning (never patched with mixed epochs).
    Returns (usable [(j, inner_train_mask, val_mask)], warnings, n_seizure_groups_in_train)."""
    fold = ep["fold"].to_numpy()
    js = sorted(int(j) for j in np.unique(fold[tr]))
    n_groups = sum(bool((tr & (fold == j) & (y_all == 1)).any()) for j in js)
    usable, warns = [], []
    for j in js:
        va = tr & (fold == j)
        itr = tr & (fold != j)
        if not (y_all[va] == 1).any():
            warns.append(f"inner fold {j} skipped: validation group has no PREICTAL epoch at this horizon")
        elif not (y_all[va] == 0).any():
            warns.append(f"inner fold {j} skipped: validation group has no INTERICTAL epoch")
        elif y_all[itr].min() == y_all[itr].max():
            warns.append(f"inner fold {j} skipped: inner TRAIN has one class")
        else:
            usable.append((j, itr, va))
    return usable, warns, n_groups


def tcn_fit_predict(ep, X, Xs, y_all, tr, te, k):
    """TCN for one outer LOSO fold.
      1. epoch selection by inner LOSO on outer TRAIN (scaler + pos_weight fit on each inner
         TRAIN); all inner models advance in lockstep, early stopping (patience) on the MEAN
         inner validation loss; selected epoch = argmin of that mean curve;
      2. a fresh TCN is trained on ALL outer TRAIN (Xs: scaler fit on full outer TRAIN,
         pos_weight from outer TRAIN) for the selected number of epochs;
      3. one prediction of the untouched outer TEST fold.
    Returns (test probabilities, training record)."""
    import torch
    rec = ep["recording_id"].to_numpy()
    units = ep["unit_id"].to_numpy()
    n_feat = X.shape[1]
    tr_idx, te_idx = np.where(tr)[0], np.where(te)[0]
    usable, warns, n_groups = inner_splits(ep, tr, y_all)
    r = {"n_outer_train": int(tr.sum()), "n_outer_train_pre": int(y_all[tr].sum()),
         "n_outer_test": int(te.sum()), "n_outer_test_pre": int(y_all[te].sum()),
         "n_seizure_groups_outer_train": n_groups, "max_epochs": TCN_MAX_EPOCHS, "patience": TCN_PATIENCE,
         "min_delta": TCN_MIN_DELTA, "inner_folds": [], "n_inner_folds_used": len(usable)}
    if n_groups == 2:
        warns.append("only 2 seizure groups in outer TRAIN: each inner model trains on 1 seizure group and the "
                     "epoch is selected from at most 2 validation groups (high variance)")
    if usable:
        runs = []
        for i, (j, itr, va) in enumerate(usable):
            assert not (va & te).any() and not (itr & te).any() and not (itr & va).any()
            assert not set(rec[va]) & set(rec[itr]) and not set(units[va]) & set(units[itr])
            Xs_i, sc_i = scale_train_only(X, itr)                          # inner TRAIN only
            seed_i = SEED + 1000 * (k + 1) + j
            run = _TCNRun(sequences(Xs_i, rec, np.where(itr)[0]), y_all[itr], n_feat, seed_i)
            Xva_s, yva = sequences(Xs_i, rec, np.where(va)[0]), y_all[va]
            runs.append((run, Xva_s, yva))
            r["inner_folds"].append({
                "val_outer_fold": j, "seed": seed_i,
                "val_seizure_groups": sorted(set(units[va & (y_all == 1)])),
                "val_units": sorted(set(units[va])), "val_recordings": sorted(set(rec[va])),
                "n_inner_train": int(itr.sum()), "n_inner_train_pre": int(y_all[itr].sum()),
                "n_val": int(va.sum()), "n_val_pre": int(yva.sum()),
                "scaler_n_samples": int(sc_i.n_samples_seen_), "pos_weight": run.pw,
                "train_loss": [], "val_loss": []})
        stopper = EarlyStopping(TCN_PATIENCE, TCN_MIN_DELTA)
        mean_curve, stop_epoch = [], TCN_MAX_EPOCHS
        for e in range(1, TCN_MAX_EPOCHS + 1):
            vl = []
            for (run, Xva_s, yva), rf in zip(runs, r["inner_folds"]):
                rf["train_loss"].append(run.train_epoch())
                rf["val_loss"].append(run.loss(Xva_s, yva))
                vl.append(rf["val_loss"][-1])
            mean_curve.append(float(np.mean(vl)))
            if stopper.step(e, mean_curve[-1]):
                stop_epoch = e
                break
        best = stopper.best_epoch
        for rf in r["inner_folds"]:
            rf["best_epoch_own"] = int(np.argmin(rf["val_loss"]) + 1)
        r.update(selection="inner_loso_mean_val_loss", mean_val_loss=mean_curve, best_epoch=best,
                 best_mean_val_loss=float(stopper.best), stop_epoch=stop_epoch,
                 early_stopped=stop_epoch < TCN_MAX_EPOCHS or stopper.bad >= TCN_PATIENCE)
        del runs
    else:
        best = TCN_FALLBACK_EPOCHS
        warns.append(f"no usable inner fold: inner validation impossible, fixed fallback of {TCN_FALLBACK_EPOCHS} epochs used")
        r.update(selection=f"fallback_fixed_{TCN_FALLBACK_EPOCHS}_epochs", mean_val_loss=[], best_epoch=None,
                 best_mean_val_loss=None, stop_epoch=None, early_stopped=False)
    # final model: fresh init, ALL outer TRAIN, no hold-out, selected number of epochs
    seed_f = SEED + k
    model, n_ep, _, hist = train_tcn(sequences(Xs, rec, tr_idx), y_all[tr], None, None, n_feat, seed_f, n_epochs=best)
    with torch.no_grad():
        logits = model(torch.from_numpy(sequences(Xs, rec, te_idx))).numpy()
    r.update(final_epochs=n_ep, final_seed=seed_f, final_n_train=int(tr.sum()), final_pos_weight=pos_weight(y_all[tr]),
             final_train_loss=hist, selected_epoch_is_1=(best == 1), warnings=warns)
    return 1.0 / (1.0 + np.exp(-logits)), r


def run_fold(ep, k, H, rep, group, models, cols):
    """Train on folds != k, predict fold k. Returns list of prediction frames."""
    from sklearn.preprocessing import StandardScaler
    lab = f"label_h{H}"
    labeled = ep[lab].notna().to_numpy()
    y_all = (ep[lab] == "PREICTAL").astype(int).to_numpy()
    tr = labeled & (ep["fold"] != k).to_numpy()
    te = labeled & (ep["fold"] == k).to_numpy()
    assert not set(ep.loc[tr, "recording_id"]) & set(ep.loc[te, "recording_id"])
    X = ep[cols].to_numpy(np.float64)
    ytr = y_all[tr]
    if ytr.min() == ytr.max():
        return [], f"train has one class at fold {k}"
    sc = StandardScaler().fit(X[tr])               # TRAIN labeled epochs only
    assert sc.n_samples_seen_ == tr.sum()
    Xs = sc.transform(X)
    Xs = np.clip(np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0), -50, 50)
    timing = [c for c in ("rec_abs_start_sec", "rec_duration_sec") if c in ep.columns]   # for FA refractory streams
    base = ep.loc[te, ["patient_id", "recording_id", "epoch_idx", "t_start_sec", "target_seizure_id", "unit_id"] + timing].copy()
    base["fold"], base["horizon_min"], base["representation"], base["feature_group"] = k, H, rep, group
    base["y_true"] = y_all[te]
    out = []
    for m in models:
        t0 = time.time()
        info = ""
        if m in ("LR", "RF"):
            clf = make_model(m).fit(Xs[tr], ytr)
            prob = clf.predict_proba(Xs[te])[:, list(clf.classes_).index(1)]
        else:
            import torch
            torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
            prob, rlog = tcn_fit_predict(ep, X, Xs.astype(np.float32), y_all, tr, te, k)
            rlog = {"patient_id": ep["patient_id"].iloc[0], "horizon_min": H, "representation": rep,
                    "feature_group": group, "outer_fold": k, **rlog, "fit_sec": time.time() - t0}
            TCN_LOG.append(rlog)
            info = (f"epochs={rlog['final_epochs']} val={'yes' if rlog['n_inner_folds_used'] else 'no(fixed 20 epochs)'} "
                    f"best_epoch={rlog['best_epoch']} inner_folds={rlog['n_inner_folds_used']}")
        p = base.copy()
        p["model"], p["y_prob"] = m, prob
        p["y_pred"] = (prob >= 0.5).astype(int)
        p["fit_sec"], p["info"] = time.time() - t0, info
        out.append(p)
    return out, ""


def write_tcn_log(path: Path, records: list[dict]):
    """JSON list of TCN training records (one per outer fold); never overwrites an existing file."""
    if path.exists():
        raise RuntimeError(f"{path} exists; refusing to overwrite earlier TCN training records")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(records, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    os.replace(tmp, path)      # atomic: a crash never leaves a half-written record


def run_models(patients, models, reps, groups, tag):
    guard_historical()
    pred_dir = OUT / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    ds = pd.read_csv(OUT / "dataset_summary.csv")
    incl = ds.loc[ds["status"] == "included", "patient_id"].tolist()
    patients = [p for p in (patients or incl) if p in incl]
    log(f"models[{tag}]: patients={','.join(patients)} models={models} reps={reps} groups={groups} seed={SEED}")
    fail_rows = []
    for pid in patients:
        ep = pd.read_parquet(CACHE / f"{pid}_epochs.parquet").sort_values(["rec_order", "epoch_idx"]).reset_index(drop=True)
        K = int(ep["fold"].max()) + 1
        for rep in reps:
            for group in groups:
                ms = [m for m in models if not (m == "TCN" and group != "ALL")]   # TCN only on ALL features
                if not ms:
                    continue
                f_out = pred_dir / f"{tag}__{pid}__{rep}__{group}__{'-'.join(ms)}.parquet"
                if f_out.exists():     # resume: completed (patient, representation, group) files are never recomputed
                    log(f"  skip existing {f_out.name}")
                    if "TCN" in ms and not (OUT / "tcn_training" / f"{tag}__{pid}__{rep}__{group}.json").exists():
                        log(f"  WARNING: TCN training record missing for {f_out.name}")
                    continue
                t0 = time.time()
                cols = tp.feature_columns(rep, group)
                parts = []
                TCN_LOG.clear()
                for H in tp.HORIZONS:
                    for k in range(K):
                        try:
                            res, why = run_fold(ep, k, H, rep, group, ms, cols)
                        except Exception as ex:  # recorded, never silently dropped
                            res, why = [], f"{type(ex).__name__}: {ex}"
                        if why:
                            fail_rows.append({"tag": tag, "patient_id": pid, "representation": rep, "feature_group": group,
                                              "horizon_min": H, "fold": k, "models": "-".join(ms), "reason": why})
                            log(f"  FOLD NOT EVALUATED {pid} {rep} {group} H={H} k={k}: {why}")
                        parts += res
                if parts:   # written once per (patient, representation, group), atomically (resume-safe)
                    tmp = f_out.with_name(f_out.name + ".partial")
                    pd.concat(parts, ignore_index=True).to_parquet(tmp, index=False)
                    os.replace(tmp, f_out)
                if TCN_LOG:   # per-fold TCN training records (inner validation curves, selected epoch, warnings)
                    write_tcn_log(OUT / "tcn_training" / f"{tag}__{pid}__{rep}__{group}.json", TCN_LOG)
                    sel = [r["best_epoch"] for r in TCN_LOG]
                    log(f"  TCN {pid} {rep}: {len(TCN_LOG)} folds, selected epochs {sel}, "
                        f"epoch-1 selections {sum(e == 1 for e in sel)}, fallback {sum(e is None for e in sel)}")
                log(f"  {pid} {rep} {group} {ms}: {len(parts)} model-fold predictions ({time.time() - t0:.0f}s)")
                if fail_rows:      # failures saved per configuration, so an interrupted run keeps them
                    f = OUT / "failed_folds.csv"
                    pd.DataFrame(fail_rows).to_csv(f, mode="a", header=not f.exists(), index=False)
                    fail_rows = []
                del parts
                gc.collect()                       # release fold models / sequences before the next configuration
        del ep
        gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "models", "report"])
    ap.add_argument("--patients", default=None)
    ap.add_argument("--models", default="LR,RF")
    ap.add_argument("--reps", default="AVG,CW")
    ap.add_argument("--groups", default="ALL")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    pats = a.patients.split(",") if a.patients else None
    if a.stage == "prepare":
        prepare(pats)
    elif a.stage == "models":
        run_models(pats, a.models.split(","), a.reps.split(","), a.groups.split(","), a.tag)
    else:
        import final_reports
        import results_audit
        import thesis_report
        thesis_report.main()
        final_reports.main()
        results_audit.main(regenerate_reports=False)   # detailed metrics, statistics, figures (no retraining)
