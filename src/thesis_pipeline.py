"""
Final thesis experiment pipeline (CHB-MIT, binary PREICTAL vs INTERICTAL).

Added 2026-10-30. Reuses the validated preprocessing / metadata functions in
chbmit_pipeline.py (summary parsing, patient timeline, contiguous blocks,
per-epoch metadata) and the validated label vocabulary of
EEG_binary_preictal_labeling.ipynb (make_binary_labels), extended to the
patient timeline with explicit observed-context guards.

Layers (each one is unit-tested in tests/test_thesis_pipeline.py):
  1. load_patient_epochs()   -- checkpoints + metadata on the patient timeline
  2. label_epochs()          -- PREICTAL / INTERICTAL / excluded (+ reason)
  3. build_split_units()     -- recordings linked by a shared peri-ictal interval
  4. assign_folds()          -- patient-specific Leave-One-Seizure-Group-Out folds over whole units
                                (changed 2026-11-01 from capped grouped K-fold), natural test distribution
  5. validate_folds()        -- leakage / coverage assertions
  6. preictal_availability() -- observed preictal duration per seizure and horizon (incomplete flag)
  7. metrics helpers         -- epoch-level and seizure-level metrics

PROVISIONAL CHOICES (pending supervisor confirmation, documented in
outputs/final_thesis_experiments/methodology_report.md):
  P1 Recordings whose labels depend on a seizure in another recording (preictal,
     ambiguous or postictal interval crossing the file boundary) are grouped into
     one split unit (union-find), using the horizon-independent 30-min window.
  P2 Epochs need >= GUARD_MIN of continuously observed EEG (gaps <= 60 s count as
     continuous) before them (both classes) and after them (INTERICTAL), so that an
     unrecorded gap can never hide a seizure that would change the label.
     Without clock times (chb24, files missing from the summary) only the
     recording itself counts as observed; no cross-recording timing is invented.
  P3 Fixed a-priori hyperparameters and threshold 0.5 (no tuning on any data);
     class weights computed on TRAIN only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import chbmit_pipeline as cp

PROJECT_ROOT = cp.PROJECT_ROOT
V1_DIR = PROJECT_ROOT / "outputs" / "chbmit_multipatient_v1"
CKPT_DIR = V1_DIR / "checkpoints"

HORIZONS = (5, 15, 30)
EXCLUSION_MIN = 30          # postictal / interictal distance (validated rule, >= 30)
GUARD_MIN = 30              # observed-context guard around an epoch (P2)
EPOCH_SEC = cp.EPOCH_SEC
FEATURES = list(cp.FEATURES)
CHANNELS = ["FP1_F7", "F7_T7", "T7_P7", "P7_O1", "FP1_F3", "F3_C3", "C3_P3", "P3_O1",
            "FP2_F4", "F4_C4", "C4_P4", "P4_O2", "FP2_F8", "F8_T8", "T8_P8", "P8_O2",
            "FZ_CZ", "CZ_PZ"]

# Feature groups (defined here, from the 14 features actually computed in
# chbmit_pipeline.compute_features; no new features are introduced).
FEATURE_GROUPS = {
    "ALL": FEATURES,
    "TIME": ["std", "var", "rms"],                                  # time-domain amplitude
    "SPEC": ["delta", "theta", "alpha", "beta", "rel_delta", "rel_theta", "rel_alpha",
             "rel_beta", "theta_alpha_ratio", "delta_beta_ratio", "entropy"],  # spectral
}
assert sorted(FEATURE_GROUPS["TIME"] + FEATURE_GROUPS["SPEC"]) == sorted(FEATURES)

# E2 spectral ablation groups (added 2026-11-02, IMPROVEMENT_PLAN.md; ALL/TIME/SPEC above unchanged).
# NO_<band> removes that band's absolute power, its relative power and every ratio containing it.
# They remove the EXPLICIT band features only: the remaining relative powers still sum to 1 - rel_<band>,
# and var/std/rms (total power) and entropy (1-40 Hz) still contain every band.
_BAND_FEATS = {"delta": {"delta", "rel_delta", "delta_beta_ratio"}, "theta": {"theta", "rel_theta", "theta_alpha_ratio"},
               "alpha": {"alpha", "rel_alpha", "theta_alpha_ratio"}, "beta": {"beta", "rel_beta", "delta_beta_ratio"}}
FEATURE_GROUPS["SPEC_REL"] = ["rel_delta", "rel_theta", "rel_alpha", "rel_beta", "theta_alpha_ratio", "delta_beta_ratio"]
for _b, _drop in _BAND_FEATS.items():
    FEATURE_GROUPS[f"NO_{_b.upper()}"] = [f for f in FEATURES if f not in _drop]
assert all(set(v) <= set(FEATURES) for v in FEATURE_GROUPS.values())


def feature_columns(representation: str, group: str = "ALL") -> list[str]:
    feats = FEATURE_GROUPS[group]
    if representation == "AVG":
        return [f"avg__{f}" for f in feats]
    if representation == "CW":
        return [f"{f}__{ch}" for ch in CHANNELS for f in feats]
    raise ValueError(representation)


def seizure_annotation_files(index: dict) -> set[str]:
    """'chbXX/chbXX_YY.edf' for every official .seizures annotation file in SHA256SUMS."""
    return {k[:-len(".seizures")] for k in index["sha256"] if k.endswith(".seizures")}


# ---------------------------------------------------------------------------
# 1. Data loading on the patient timeline
# ---------------------------------------------------------------------------
def load_patient_epochs(index: dict, patient_id: str, ckpt_dir: Path = CKPT_DIR, header_timeline=None):
    """Return (epochs_df, rec_table, seizures, load_report).

    epochs_df: one row per checkpointed 30-s epoch with features + metadata.
    Distances used for labeling are written to dt_next_sec / dt_prev_sec /
    obs_before_sec / obs_after_sec / target_seizure_id / prev_seizure_id, taken
    from the patient timeline when the recording has clock times, else from the
    recording itself (no invented cross-recording timing).
    """
    # header_timeline (2026-11-07, optional): cp.edf_header_timeline() output, used by
    # patient_recording_table ONLY when the summary lacks clock times (chb24). None = unchanged.
    rec_table = cp.patient_recording_table(index, patient_id, header_timeline=header_timeline)
    seizures = cp.patient_seizure_table(rec_table)
    blocks = cp.contiguous_blocks(rec_table)
    report = []
    parts = []
    for _, r in rec_table.iterrows():
        rid = r["recording_id"]
        pq, js = cp.checkpoint_paths(ckpt_dir, patient_id, rid)
        row = {"patient_id": patient_id, "recording_id": rid, "edf_name": r["edf_name"],
               "in_summary": bool(r["in_summary"]), "timeline": bool(np.isfinite(r["abs_start_sec"])),
               "n_seizures_annotated": r["n_seizures"]}
        if not (pq.exists() and js.exists()):
            row["status"] = "no_checkpoint"
            report.append(row)
            continue
        if (not r["in_summary"]) and r["in_records_with_seizures"]:
            row["status"] = "excluded_seizure_annotation_unavailable"
            report.append(row)
            continue
        if r["annotation_conflict"]:
            # RECORDS-WITH-SEIZURES disagrees with the summary. Accept the summary only
            # when the official <edf>.seizures annotation file (listed in SHA256SUMS)
            # agrees with it (2 of 3 sources); otherwise exclude the recording.
            has_ann = f"{patient_id}/{r['edf_name']}" in seizure_annotation_files(index)
            if has_ann == (r["n_seizures"] > 0):
                row["annotation_note"] = "RECORDS-WITH-SEIZURES conflict resolved: summary and .seizures file agree"
            else:
                row["status"] = "excluded_annotation_conflict"
                report.append(row)
                continue
        prov = json.loads(js.read_text())
        feats = pd.read_parquet(pq)
        rec = {"patient_id": patient_id, "recording_id": rid, "edf_name": r["edf_name"],
               "abs_start_sec": r["abs_start_sec"], "duration_sec": prov["duration_sec"]}
        meta = cp.epoch_metadata_for_recording(rec, int(prov["n_epochs"]), seizures, blocks.get(rid))
        assert len(meta) == len(feats) and (meta["epoch_idx"].to_numpy() == feats["epoch_idx"].to_numpy()).all()
        df = pd.concat([meta.reset_index(drop=True), feats.drop(columns=["recording_id", "epoch_idx"])], axis=1)
        if bool(np.isfinite(r["abs_start_sec"])):
            df["dt_next_sec"] = df["global_time_to_next_seizure_sec"]
            df["dt_prev_sec"] = df["global_time_since_previous_seizure_sec"]
            df["target_seizure_id"] = df["global_next_seizure_id"]
            df["prev_seizure_id"] = df["global_previous_seizure_id"]
            df["block_id"] = f"{patient_id}_blk{blocks[rid][0]:.0f}"
        else:
            df["dt_next_sec"] = df["time_to_next_seizure_sec"]
            df["dt_prev_sec"] = df["time_since_previous_seizure_sec"]
            df["target_seizure_id"] = df["next_seizure_id"]
            df["prev_seizure_id"] = df["previous_seizure_id"]
            df["block_id"] = f"{patient_id}_iso_{rid}"
        df["obs_before_sec"] = df["observed_before_sec"]
        df["obs_after_sec"] = df["observed_after_sec"]
        df["rec_abs_start_sec"] = r["abs_start_sec"]
        df["rec_duration_sec"] = float(prov["duration_sec"])   # true recording length (FA refractory streams)
        df["rec_order"] = int(rec_table.index[rec_table["recording_id"] == rid][0])
        parts.append(df)
        row.update(status="loaded", n_epochs=len(df), duration_sec=prov["duration_sec"])
        report.append(row)
    epochs = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return epochs, rec_table, seizures, pd.DataFrame(report)


# ---------------------------------------------------------------------------
# 2. Labeling
# ---------------------------------------------------------------------------
# "seizure_onset_boundary" is RETIRED (2026-11-01 boundary fix): an epoch ending exactly at onset is now
# PREICTAL. The name is kept so that QC tables keep the same columns (its count is always 0).
LABEL_REASONS = ["seizure_overlap", "postictal_exclusion", "unknown_postictal_context",
                 "ambiguous_preictal_gap", "seizure_onset_boundary", "preictal_across_unobserved_gap",
                 "insufficient_observed_context_before", "insufficient_observed_context_after"]

# INTERVAL CONVENTION (2026-11-01). Epochs are half-open [t_start, t_end) with t_end = t_start + 30 s;
# a seizure occupies [onset, offset). dt_next = onset - t_end (>= 0 for every epoch that does not
# overlap the seizure). For horizon H the preictal window is [onset - H, onset), and an epoch is
# PREICTAL when it overlaps that window without overlapping the seizure, i.e. when its END lies in
# (onset - H, onset]  <=>  0 <= dt_next < H. Every fully observed window therefore has exactly
# H*60/30 PREICTAL epochs, whether or not the onset lies on the 30-s grid: when it does, these are the
# epochs inside [onset - H, onset), including the one ending exactly at onset; when it does not, the
# first one starts < 30 s before onset - H. (Before the fix: 0 < dt_next <= H, which excluded the epoch
# ending at onset and included the epoch ending at onset - H, i.e. one lying wholly outside the window.)


def label_epochs(y_seizure, dt_next, dt_prev, obs_before, obs_after, horizon_min,
                 exclusion_min=EXCLUSION_MIN, guard_min=GUARD_MIN):
    """Vectorized labeling. Returns (label[object], reason[object]).

    PREICTAL  : not seizure; 0 <= dt_next < H (see INTERVAL CONVENTION); target onset inside the observed
                block (dt_next <= obs_after); dt_prev > X (or none); obs_before >= G.
    INTERICTAL: not seizure; dt_next > X (or none); dt_prev > X (or none);
                obs_before >= G and obs_after >= G.
    Everything else is excluded with exactly one reason (first match in
    LABEL_REASONS order).
    """
    if exclusion_min < 30:
        raise ValueError("Supervisor requirement: exclusion_minutes must be >= 30.")
    if horizon_min > exclusion_min:
        raise ValueError("preictal horizon must be <= exclusion window")
    H, X, G = horizon_min * 60.0, exclusion_min * 60.0, guard_min * 60.0
    y = np.asarray(y_seizure).astype(bool)
    dn = np.asarray(dt_next, float)
    dp = np.asarray(dt_prev, float)
    ob = np.asarray(obs_before, float)
    oa = np.asarray(obs_after, float)
    has_n, has_p = np.isfinite(dn), np.isfinite(dp)
    near_past = has_p & (dp <= X)
    n = len(y)
    label = np.full(n, None, dtype=object)
    reason = np.full(n, None, dtype=object)
    todo = np.ones(n, bool)

    def put(mask, r):
        m = todo & mask
        reason[m] = r
        todo[m] = False

    put(y, "seizure_overlap")
    put(near_past, "postictal_exclusion")
    in_block = has_n & (dn <= oa + 1e-6)
    eps = 1e-6
    pre_win = has_n & (dn >= -eps) & (dn < H - eps) & in_block
    put(pre_win & (ob < G), "unknown_postictal_context")
    m = todo & pre_win
    label[m] = "PREICTAL"
    todo[m] = False
    put(has_n & (dn >= H - eps) & (dn <= X) & in_block, "ambiguous_preictal_gap")
    put(has_n & (dn <= X), "preictal_across_unobserved_gap")
    put(ob < G, "insufficient_observed_context_before")
    put(oa < G, "insufficient_observed_context_after")
    label[todo] = "INTERICTAL"
    assert ((label == None) == (reason != None)).all()
    return label, reason


def add_labels(epochs: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    for H in horizons:
        lab, rea = label_epochs(epochs["y_seizure"], epochs["dt_next_sec"], epochs["dt_prev_sec"],
                                epochs["obs_before_sec"], epochs["obs_after_sec"], H)
        epochs[f"label_h{H}"] = lab
        epochs[f"reason_h{H}"] = rea
    return epochs


def validate_labels(epochs: pd.DataFrame, H: int):
    """Independent re-check of the label invariants (raises on violation)."""
    X, G, Hs = EXCLUSION_MIN * 60.0, GUARD_MIN * 60.0, H * 60.0
    pre = epochs[epochs[f"label_h{H}"] == "PREICTAL"]
    inter = epochs[epochs[f"label_h{H}"] == "INTERICTAL"]
    assert (pre["y_seizure"] == 0).all() and (inter["y_seizure"] == 0).all()
    assert ((pre["dt_next_sec"] >= -1e-6) & (pre["dt_next_sec"] < Hs - 1e-6)).all()
    assert (pre["dt_next_sec"] <= pre["obs_after_sec"] + 1e-6).all()
    assert (pre["dt_prev_sec"].isna() | (pre["dt_prev_sec"] > X)).all()
    assert (pre["obs_before_sec"] >= G).all()
    assert (inter["dt_next_sec"].isna() | (inter["dt_next_sec"] > X)).all()
    assert (inter["dt_prev_sec"].isna() | (inter["dt_prev_sec"] > X)).all()
    assert ((inter["obs_before_sec"] >= G) & (inter["obs_after_sec"] >= G)).all()
    assert pre["target_seizure_id"].notna().all()
    return {"n_preictal": len(pre), "n_interictal": len(inter)}


# ---------------------------------------------------------------------------
# 3. Split units (P1)
# ---------------------------------------------------------------------------
def build_split_units(epochs: pd.DataFrame, window_min=EXCLUSION_MIN) -> pd.Series:
    """recording_id -> unit_id. Two recordings are linked when an epoch of one has
    its next seizure onset within `window_min` (preictal/ambiguous interval) or its
    previous seizure end within `window_min` (postictal interval) and that seizure
    is annotated in the other recording. Linking is transitive (union-find).
    Horizon-independent, so all horizons use identical units and folds."""
    W = window_min * 60.0
    recs = sorted(epochs["recording_id"].unique())
    parent = {r: r for r in recs}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    sz_rec = lambda sid: None if sid is None or (isinstance(sid, float) and np.isnan(sid)) else sid.rsplit("_sz", 1)[0]
    near_n = epochs["dt_next_sec"].notna() & (epochs["dt_next_sec"] <= W)
    near_p = epochs["dt_prev_sec"].notna() & (epochs["dt_prev_sec"] <= W)
    pairs = set()
    for col, mask in (("target_seizure_id", near_n), ("prev_seizure_id", near_p)):
        sub = epochs.loc[mask, ["recording_id", col]].drop_duplicates()
        for rid, sid in sub.itertuples(index=False):
            other = sz_rec(sid)
            if other is not None and other != rid:
                pairs.add((rid, other))
    for a, b in pairs:
        if b not in parent:      # seizure annotated in a recording without checkpoint
            continue
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = {r: find(r) for r in recs}
    pid = epochs["patient_id"].iloc[0]
    return pd.Series({r: f"{pid}_U_{roots[r]}" for r in recs}, name="unit_id"), sorted(pairs)


# ---------------------------------------------------------------------------
# 4. Fold assignment
# ---------------------------------------------------------------------------
MIN_SEIZURE_UNITS = 3     # same floor as chbmit_pipeline.MIN_ELIGIBLE_SEIZURES
SPLIT_SCHEME = ("patient-specific Leave-One-Seizure-Group-Out (LOSO) over whole split units: "
                "one fold per seizure group (split unit with >= 1 PREICTAL epoch at any horizon), "
                "seizure-free units each tested once (deterministic interictal-size balancing)")


def assign_folds(epochs: pd.DataFrame, unit_of: pd.Series, ref_h: int = 5):
    """Patient-specific Leave-One-Seizure-Group-Out (LOSO) folds over whole split units.

    Seizure group = split unit containing >= 1 PREICTAL epoch at ANY horizon (labels are
    nested, so this is the longest horizon). Seizures in the same recording, or in
    recordings linked by a shared 30-min peri-ictal interval (build_split_units), form ONE
    group, because a recording is never split. K = number of seizure groups; fold i holds
    out exactly seizure group i (chronological order), so every eligible seizure is tested
    exactly once, at every horizon, with identical folds for all horizons/models/features.

    Seizure-free units (no PREICTAL at any horizon): each is tested in exactly one fold,
    assigned deterministically, largest interictal count first, to the fold with the
    fewest interictal epochs so far (ties: earlier unit / lower fold index). In every
    fold, TRAIN = all units outside the test fold.

    Eligibility (unchanged rule): >= MIN_SEIZURE_UNITS seizure groups at the strictest
    horizon ref_h. Returns (unit_table, K) or (unit_table, 0) if not eligible."""
    e = epochs.assign(unit_id=epochs["recording_id"].map(unit_of))
    lab, lab_max = f"label_h{ref_h}", f"label_h{max(HORIZONS)}"
    ut = e.groupby("unit_id").agg(
        n_rec=("recording_id", "nunique"),
        first_order=("rec_order", "min"),
        n_pre_ref=(lab, lambda s: int((s == "PREICTAL").sum())),
        n_inter=(lab, lambda s: int((s == "INTERICTAL").sum())),
        n_pre_h30=("label_h30", lambda s: int((s == "PREICTAL").sum())),
        n_pre_any=(lab_max, lambda s: int((s == "PREICTAL").sum())),
    ).reset_index().sort_values("first_order")
    assert not ((ut["n_pre_ref"] > 0) & (ut["n_pre_any"] == 0)).any(), "PREICTAL labels not nested across horizons"
    ut["seizure_group"] = ut["n_pre_any"] > 0
    ut["fold"] = -1
    if int((ut["n_pre_ref"] > 0).sum()) < MIN_SEIZURE_UNITS:
        return ut, 0
    sz_units = ut[ut["seizure_group"]]
    K = len(sz_units)
    for i, u in enumerate(sz_units["unit_id"]):
        ut.loc[ut["unit_id"] == u, "fold"] = i
    load = ut[ut["fold"] >= 0].groupby("fold")["n_inter"].sum().reindex(range(K), fill_value=0).to_dict()
    rest = ut[ut["fold"] < 0].sort_values(["n_inter", "first_order"], ascending=[False, True])
    for u, ni in zip(rest["unit_id"], rest["n_inter"]):
        f = min(load, key=lambda k: (load[k], k))
        ut.loc[ut["unit_id"] == u, "fold"] = f
        load[f] += ni
    return ut, K


def validate_folds(epochs: pd.DataFrame, unit_of: pd.Series, unit_table: pd.DataFrame, K: int):
    """Leakage / coverage checks. Raises on leakage; returns coverage rows."""
    e = epochs.assign(unit_id=epochs["recording_id"].map(unit_of))
    fold_of_unit = unit_table.set_index("unit_id")["fold"]
    e["fold"] = e["unit_id"].map(fold_of_unit)
    assert (e["fold"] >= 0).all() and e["fold"].notna().all(), "unassigned epochs"
    assert e.groupby("recording_id")["fold"].nunique().max() == 1, "recording split across folds"
    assert e.groupby("unit_id")["fold"].nunique().max() == 1, "unit split across folds"
    # LOSO: every fold holds out exactly one seizure group (PREICTAL at any horizon)
    lab_max = f"label_h{max(HORIZONS)}"
    group_of_fold = {}
    for k in range(K):
        g = sorted(e.loc[(e["fold"] == k) & (e[lab_max] == "PREICTAL"), "unit_id"].unique())
        assert len(g) == 1, f"LOSO violated: fold {k} holds out {len(g)} seizure groups {g}"
        group_of_fold[k] = g[0]
    for H in HORIZONS:
        lab = f"label_h{H}"
        # every eligible seizure (>= 1 PREICTAL epoch at H) is tested in exactly one fold
        n_folds_per_sz = e[e[lab] == "PREICTAL"].groupby("target_seizure_id")["fold"].nunique()
        assert (n_folds_per_sz == 1).all(), f"H={H}: a seizure's PREICTAL epochs are tested in > 1 fold"
    rows = []
    for k in range(K):
        te, tr = e[e["fold"] == k], e[e["fold"] != k]
        shared_rec = set(te["recording_id"]) & set(tr["recording_id"])
        shared_unit = set(te["unit_id"]) & set(tr["unit_id"])
        assert not shared_rec and not shared_unit
        held = group_of_fold[k]
        for H in HORIZONS:
            lab = f"label_h{H}"
            # every PREICTAL test epoch's target seizure has no PREICTAL epoch in TRAIN
            te_sz = set(te.loc[te[lab] == "PREICTAL", "target_seizure_id"])
            tr_sz = set(tr.loc[tr[lab] == "PREICTAL", "target_seizure_id"])
            assert not (te_sz & tr_sz), "seizure preictal interval split between train and test"
            # test PREICTAL epochs come only from the held-out seizure group
            assert set(te.loc[te[lab] == "PREICTAL", "unit_id"]) <= {held}, "PREICTAL outside held-out group"
            rows.append({"patient_id": e["patient_id"].iloc[0], "fold": k, "horizon_min": H,
                         "held_out_group": held,
                         "held_out_recordings": ";".join(sorted(e.loc[e["unit_id"] == held, "recording_id"].unique())),
                         "held_out_seizures": ";".join(sorted(te_sz)), "n_held_out_seizures": len(te_sz),
                         "n_test_rec": te["recording_id"].nunique(), "n_train_rec": tr["recording_id"].nunique(),
                         "n_test_units": te["unit_id"].nunique(), "n_train_units": tr["unit_id"].nunique(),
                         "shared_recordings": len(shared_rec), "shared_units": len(shared_unit),
                         "shared_target_seizures": len(te_sz & tr_sz),
                         "test_pre": int((te[lab] == "PREICTAL").sum()), "test_inter": int((te[lab] == "INTERICTAL").sum()),
                         "train_pre": int((tr[lab] == "PREICTAL").sum()), "train_inter": int((tr[lab] == "INTERICTAL").sum()),
                         "test_seizures": len(te_sz), "train_seizures": len(tr_sz)})
    cov = pd.DataFrame(rows)
    cov["test_both_classes"] = (cov["test_pre"] > 0) & (cov["test_inter"] > 0)
    cov["train_both_classes"] = (cov["train_pre"] > 0) & (cov["train_inter"] > 0)
    cov["test_prevalence"] = cov["test_pre"] / (cov["test_pre"] + cov["test_inter"]).replace(0, np.nan)
    return cov, e["fold"]


# ---------------------------------------------------------------------------
# 6. Preictal availability per seizure (flags partially observed preictal intervals)
# ---------------------------------------------------------------------------
def preictal_availability(epochs: pd.DataFrame, seizure_ids, horizons=HORIZONS) -> pd.DataFrame:
    """One row per (seizure, horizon). The full window holds H*60/EPOCH_SEC epochs
    (epochs whose end lies in (onset - H, onset], i.e. 0 <= dt_next < H; INTERVAL CONVENTION). Reports how many of them are
    PREICTAL (= available), the available duration in minutes, an 'incomplete' flag, the
    reasons for the missing slots (label exclusion reasons, plus 'unrecorded' for slots
    with no recorded epoch, e.g. a gap between files or the recording start), and whether
    the seizure is eligible (>= 1 PREICTAL epoch). Labels are not changed."""
    rows = []
    for sid in seizure_ids:
        own = epochs[epochs["target_seizure_id"] == sid]
        for H in horizons:
            full = int(round(H * 60 / EPOCH_SEC))
            win = own[(own["dt_next_sec"] >= -1e-6) & (own["dt_next_sec"] < H * 60 - 1e-6)]
            lab = win[f"label_h{H}"]
            n_pre = int((lab == "PREICTAL").sum())
            reasons = win.loc[lab != "PREICTAL", f"reason_h{H}"].value_counts().to_dict()
            unrec = max(0, full - len(win))
            if unrec:
                reasons["unrecorded"] = unrec
            rows.append({"seizure_id": sid, "horizon_min": H, "eligible": n_pre > 0,
                         "n_preictal_epochs": n_pre, "n_window_epochs": full,
                         "available_preictal_min": n_pre * EPOCH_SEC / 60.0,
                         "incomplete_observation": 0 < n_pre < full,
                         "missing_reasons": ";".join(f"{k}={v}" for k, v in sorted(reasons.items()))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 7. Metrics
# ---------------------------------------------------------------------------
def epoch_metrics(y_true, y_prob, thr=0.5) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, float)
    y_pred = (y_prob >= thr).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum()); fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum()); fn = int(((y_pred == 0) & (y_true == 1)).sum())
    both = (tp + fn) > 0 and (tn + fp) > 0
    nan = float("nan")
    rec = tp / (tp + fn) if tp + fn else nan
    spec = tn / (tn + fp) if tn + fp else nan
    prec = tp / (tp + fp) if tp + fp else nan
    f1 = 2 * prec * rec / (prec + rec) if (tp + fn) and (tp + fp) and (prec + rec) > 0 else (0.0 if tp + fn else nan)
    return {"n": len(y_true), "n_pos": tp + fn, "n_neg": tn + fp, "prevalence": (tp + fn) / len(y_true) if len(y_true) else nan,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": prec, "recall": rec, "specificity": spec, "f1": f1,
            "balanced_accuracy": (rec + spec) / 2 if both else nan,
            "roc_auc": float(roc_auc_score(y_true, y_prob)) if both else nan,
            "auc_pr": float(average_precision_score(y_true, y_prob)) if both else nan,
            "both_classes": both}


def complete_seizure_ids(seizure_inventory: pd.DataFrame, H: int) -> set:
    """Eligible seizures (>= 1 PREICTAL epoch at H) whose preictal window is FULLY observed
    (incomplete_observation_h{H} False), from run_thesis_experiments' seizure_inventory.csv."""
    inv = seizure_inventory
    elig = inv[f"n_preictal_h{H}"] > 0
    inc = inv[f"incomplete_observation_h{H}"].astype(str).str.lower().isin(["true", "1"])
    return set(inv.loc[elig & ~inc, "seizure_id"])


def alarm_streams(pred: pd.DataFrame, gap_tol_sec: float = cp.CONTIGUITY_GAP_TOLERANCE_SEC):
    """(stream id, time on the stream clock) for every prediction row.

    A stream is a chain of recordings of the same patient (and the same outer fold, i.e. the same
    trained model) that are truly contiguous: each starts <= gap_tol_sec after the previous one ends
    (the project's contiguity tolerance, also used for the observed-context guard; CHB-MIT files are
    never gapless, median gap 7 s). Larger gaps, recordings without clock time, and old prediction
    files without recording timing start a new stream, so actual gaps are never bridged. Time on
    the stream = absolute clock time (rec_abs_start_sec + t_start_sec), so a few-second gap counts as
    elapsed time; without clock time it is t_start_sec within the recording."""
    has_clock = {"rec_abs_start_sec", "rec_duration_sec"} <= set(pred.columns)
    keys = ["patient_id"] + (["fold"] if "fold" in pred.columns else [])
    stream = pd.Series(index=pred.index, dtype=object)
    t = pred["t_start_sec"].astype(float).copy()
    if not has_clock:
        stream[:] = pred["recording_id"].astype(str)
        return stream, t, "recording (no recording timing in the predictions)"
    for key, g in pred.groupby(keys if "patient_id" in pred.columns else ["recording_id"], sort=False):
        recs = g.groupby("recording_id").agg(a0=("rec_abs_start_sec", "first"), d=("rec_duration_sec", "first"))
        recs = recs.sort_values("a0", na_position="last")
        sid, prev_end, n = {}, np.nan, 0
        for rid, r in recs.iterrows():
            if not np.isfinite(r.a0):
                sid[rid] = f"{key}|{rid}"
                continue
            if not (np.isfinite(prev_end) and r.a0 - prev_end <= gap_tol_sec + 1e-6):
                n += 1
            sid[rid] = f"{key}|s{n}"
            prev_end = r.a0 + r.d
        stream[g.index] = g["recording_id"].map(sid)
        clock = g["rec_abs_start_sec"].notna()
        t[g.index[clock]] = (g.loc[clock, "rec_abs_start_sec"] + g.loc[clock, "t_start_sec"]).astype(float)
    return stream, t, f"contiguous recordings (gap <= {gap_tol_sec:g} s, same fold)"


def seizure_events(pred: pd.DataFrame, complete: set | None = None) -> pd.DataFrame:
    """One row per seizure with >= 1 PREICTAL test epoch: number of PREICTAL test epochs, whether
    any of them raised an alarm, and its preictal completeness (None = unknown)."""
    pre = pred[pred["y_true"] == 1]
    sz = pre.groupby("target_seizure_id").agg(n_preictal_test=("y_pred", "size"), predicted=("y_pred", "max")).reset_index()
    sz["predicted"] = sz["predicted"].astype(bool)
    sz["preictal_complete"] = None if complete is None else sz["target_seizure_id"].isin(complete)
    return sz.rename(columns={"target_seizure_id": "seizure_id"})


def seizure_metrics(pred: pd.DataFrame, H: int, complete: set | None = None,
                    gap_tol_sec: float = cp.CONTIGUITY_GAP_TOLERANCE_SEC) -> dict:
    """Provisional alarm protocol (pending D4): an alarm is a positive epoch
    prediction (threshold 0.5), SPH = 0, SOP = H.
      - seizure sensitivity (denominator: ALL ELIGIBLE seizures = every seizure with >= 1 PREICTAL
        test epoch, complete or not): a seizure is predicted when >= 1 of its PREICTAL epochs raises
        an alarm. Reported again for seizures with a FULLY observed preictal window (`complete`,
        from seizure_inventory) and for the incomplete ones; incomplete seizures are never dropped
        from the all-eligible value. Without `complete` the split is NaN (unknown).
      - false alarms: alarm onsets on INTERICTAL epochs, with a refractory period of H minutes
        after each counted false alarm; the refractory clock runs along truly contiguous recordings
        (alarm_streams) and is reset at every real gap. FA/h = false alarms / INTERICTAL test hours.
      - time in warning: fraction of INTERICTAL test time under alarm.
      - chance sensitivity: expected sensitivity of a random predictor raising
        alarms on the same fraction p of epochs: mean(1 - (1 - p)^n_preictal_epochs).
    pred columns: recording_id, epoch_idx, t_start_sec, y_true, y_pred, target_seizure_id
    (+ patient_id, fold, rec_abs_start_sec, rec_duration_sec when available)."""
    ev = seizure_events(pred, complete)
    inter = pred[pred["y_true"] == 0]
    stream, t, scope = alarm_streams(inter, gap_tol_sec) if len(inter) else (pd.Series(dtype=object), pd.Series(dtype=float), "n/a")
    n_fa = 0
    if len(inter):
        tmp = pd.DataFrame({"s": stream, "t": t, "yp": inter["y_pred"].to_numpy()}, index=inter.index).sort_values(["s", "t"])
        for _, g in tmp.groupby("s", sort=False):
            last = -np.inf
            for tt, yp in zip(g["t"].to_numpy(), g["yp"].to_numpy()):
                if yp == 1 and tt - last >= H * 60.0:
                    n_fa += 1
                    last = tt
    inter_h = len(inter) * EPOCH_SEC / 3600.0
    p = float(pred["y_pred"].mean()) if len(pred) else np.nan
    nan = float("nan")
    out = {"n_seizures": len(ev), "n_predicted": int(ev["predicted"].sum()) if len(ev) else 0,
           "seizure_sensitivity": float(ev["predicted"].mean()) if len(ev) else nan,
           "chance_sensitivity": float(np.mean(1 - (1 - p) ** ev["n_preictal_test"].to_numpy())) if len(ev) else nan,
           "n_false_alarms": n_fa, "interictal_hours": inter_h,
           "fa_per_hour": n_fa / inter_h if inter_h > 0 else nan,
           "time_in_warning_interictal": float(inter["y_pred"].mean()) if len(inter) else nan,
           "alarm_rate_all": p, "fa_refractory_scope": scope}
    if complete is None:
        out.update(n_seizures_complete=nan, n_predicted_complete=nan, seizure_sensitivity_complete=nan,
                   n_seizures_incomplete=nan, n_predicted_incomplete=nan, seizure_sensitivity_incomplete=nan)
    else:
        c, i = ev[ev["preictal_complete"]], ev[~ev["preictal_complete"]]
        out.update(n_seizures_complete=len(c), n_predicted_complete=int(c["predicted"].sum()),
                   seizure_sensitivity_complete=float(c["predicted"].mean()) if len(c) else nan,
                   n_seizures_incomplete=len(i), n_predicted_incomplete=int(i["predicted"].sum()),
                   seizure_sensitivity_incomplete=float(i["predicted"].mean()) if len(i) else nan)
    return out
