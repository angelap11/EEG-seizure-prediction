"""Synthetic tests for thesis_pipeline.py (run: python tests/test_thesis_pipeline.py).

Plain asserts (no pytest dependency). Each test builds a synthetic patient with
known timing, so every expected label / unit / fold is derivable by hand.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # pipeline modules live in src/
import chbmit_pipeline as cp  # noqa: E402
import thesis_pipeline as tp  # noqa: E402

MIN = 60.0


def synth_patient(files, tol=cp.CONTIGUITY_GAP_TOLERANCE_SEC, clock=True):
    """files: list of (recording_id, abs_start_sec, duration_sec, [(on, off), ...])."""
    rec_table = pd.DataFrame([{
        "patient_id": "chb99", "recording_id": rid, "edf_name": rid + ".edf",
        "seizures": __import__("json").dumps(sz),
        "abs_start_sec": a0 if clock else np.nan, "abs_end_sec": a0 + d if clock else np.nan,
    } for rid, a0, d, sz in files])
    seizures = cp.patient_seizure_table(rec_table)
    blocks = cp.contiguous_blocks(rec_table, tol)
    parts = []
    for i, (rid, a0, d, sz) in enumerate(files):
        rec = {"patient_id": "chb99", "recording_id": rid, "edf_name": rid + ".edf",
               "abs_start_sec": a0 if clock else np.nan, "duration_sec": d}
        m = cp.epoch_metadata_for_recording(rec, int(d // 30), seizures, blocks.get(rid))
        if clock:
            m["dt_next_sec"], m["dt_prev_sec"] = m["global_time_to_next_seizure_sec"], m["global_time_since_previous_seizure_sec"]
            m["target_seizure_id"], m["prev_seizure_id"] = m["global_next_seizure_id"], m["global_previous_seizure_id"]
        else:
            m["dt_next_sec"], m["dt_prev_sec"] = m["time_to_next_seizure_sec"], m["time_since_previous_seizure_sec"]
            m["target_seizure_id"], m["prev_seizure_id"] = m["next_seizure_id"], m["previous_seizure_id"]
        m["obs_before_sec"], m["obs_after_sec"] = m["observed_before_sec"], m["observed_after_sec"]
        m["rec_order"] = i
        parts.append(m)
    return tp.add_labels(pd.concat(parts, ignore_index=True))


def lab(e, rid, k, H=5):
    r = e[(e.recording_id == rid) & (e.epoch_idx == k)].iloc[0]
    norm = lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else x
    return norm(r[f"label_h{H}"]), norm(r[f"reason_h{H}"])


def test_cross_recording_preictal():
    # A: 0-3600, B: 3600-7200 contiguous; seizure in B at 5 min (300-360 s).
    e = synth_patient([("A", 0, 3600, []), ("B", 3600, 3600, [(300, 360)]), ("C", 7200, 3600, [])])
    # A's last epoch (3570-3600) ENDS exactly 5 min before onset (dt_next = 300 s): it lies wholly
    # before the H=5 window [3600, 3900) -> not PREICTAL at H=5 (interval convention, 2026-11-01 fix;
    # previously PREICTAL), but PREICTAL at H=15 via the patient timeline (cross-recording link).
    assert lab(e, "A", 119, 5) == (None, "ambiguous_preictal_gap")
    assert lab(e, "A", 119, 15) == ("PREICTAL", None)
    # A epoch 3330-3360 -> dt_next = 540 s: H=5 ambiguous, H=15 PREICTAL
    assert lab(e, "A", 111, 5) == (None, "ambiguous_preictal_gap")
    assert lab(e, "A", 111, 15)[0] == "PREICTAL"
    # B epoch 0 (3600-3630) dt_next=270 -> PREICTAL
    assert lab(e, "B", 0)[0] == "PREICTAL"
    assert lab(e, "B", 10) == (None, "seizure_overlap")
    # C epoch 0 starts 3240 s after seizure end -> > 30 min: INTERICTAL needs guards satisfied
    assert lab(e, "C", 0)[0] == "INTERICTAL"
    # B epoch 12 (360-390 s after start): 0 s after offset -> postictal
    assert lab(e, "B", 12) == (None, "postictal_exclusion")
    # postictal crosses into C? seizure end abs 3960; C starts 7200 -> no. Check B late epoch interictal.
    assert lab(e, "B", 100)[0] == "INTERICTAL"
    for H in tp.HORIZONS:
        tp.validate_labels(e, H)
    return e


def test_unobserved_gap_guards():
    # A: 0-3600; 2-h gap; B: 10800-14400 with seizure at 600 s.
    e = synth_patient([("A", 0, 3600, []), ("B", 10800, 3600, [(600, 660)])])
    # A's last 30 min: insufficient observed context after (gap may hide a seizure)
    assert lab(e, "A", 119) == (None, "insufficient_observed_context_after")
    assert lab(e, "A", 0) == (None, "insufficient_observed_context_before")
    # B preictal epochs at 300-600 s: only 5-10 min observed before -> unknown postictal context
    assert lab(e, "B", 15) == (None, "unknown_postictal_context")
    # no epoch of A can be PREICTAL for B's seizure (gap)
    assert (e[e.recording_id == "A"]["label_h30"] != "PREICTAL").all()
    # A 1-h recording isolated by gaps cannot satisfy 30 min + 30 s + 30 min of observed context
    assert (e[e.recording_id == "A"]["label_h5"] == "INTERICTAL").sum() == 0


def test_no_clock_times():
    # chb24-like: no clock times -> every recording isolated, nothing invented.
    e = synth_patient([("A", 0, 7200, []), ("B", 7200, 7200, [(3600, 3660)])], clock=False)
    # A epoch 239 would be far from B's seizure; but without timing only within-rec guards apply
    assert lab(e, "A", 239) == (None, "insufficient_observed_context_after")
    assert lab(e, "A", 60)[0] == "INTERICTAL"
    # B preictal at 3300-3600 with 55 min observed before -> PREICTAL
    assert lab(e, "B", 115)[0] == "PREICTAL"
    assert (e["dt_next_sec"].isna() | (e["recording_id"] == "B")).all()


def test_seizure_free_recording_included():
    e = synth_patient([("A", 0, 3600, [(1800, 1860)]), ("B", 3600, 14400, [])])
    # B (seizure-free) is >30 min after A's seizure from 4260 s onwards -> INTERICTAL
    b = e[e.recording_id == "B"]
    assert (b["label_h5"] == "INTERICTAL").sum() > 300
    assert lab(e, "B", 0) == (None, "postictal_exclusion")


def test_units_and_folds():
    files = []
    t = 0.0
    # 8 recordings 1 h each, contiguous; seizures in r1 (at 2 min -> preictal reaches r0),
    # r3 (mid), r5 (mid), r7 (mid). r1 seizure links r0-r1; postictal of r3 at 3500 links r3-r4
    sz = {1: [(120, 180)], 3: [(3400, 3450)], 5: [(1500, 1550)], 7: [(2000, 2050)]}
    for i in range(8):
        files.append((f"r{i}", t, 3600, sz.get(i, [])))
        t += 3600
    e = synth_patient(files)
    unit_of, pairs = tp.build_split_units(e)
    assert unit_of["r0"] == unit_of["r1"], "preictal across boundary must group r0+r1"
    assert unit_of["r3"] == unit_of["r4"], "postictal across boundary must group r3+r4"
    assert unit_of["r5"] != unit_of["r6"] and unit_of["r2"] != unit_of["r1"]
    e = e.assign(patient_id="chb99")
    ut, K = tp.assign_folds(e, unit_of)
    assert K >= 2
    cov, fold = tp.validate_folds(e, unit_of, ut, K)
    assert (cov["shared_recordings"] == 0).all() and (cov["shared_units"] == 0).all()
    assert (cov["shared_target_seizures"] == 0).all()
    # every recording tested exactly once
    e2 = e.assign(fold=fold.to_numpy())
    assert e2.groupby("recording_id")["fold"].nunique().max() == 1
    # natural (unbalanced) test sets: counts equal the raw labels
    for H in tp.HORIZONS:
        assert cov[cov.horizon_min == H]["test_pre"].sum() == (e[f"label_h{H}"] == "PREICTAL").sum()
        assert cov[cov.horizon_min == H]["test_inter"].sum() == (e[f"label_h{H}"] == "INTERICTAL").sum()


def test_leakage_detector_fires():
    files = [(f"r{i}", i * 3600.0, 3600, [(120, 180)] if i in (1, 3, 5) else []) for i in range(7)]
    e = synth_patient(files).assign(patient_id="chb99")
    unit_of, _ = tp.build_split_units(e)
    ut, K = tp.assign_folds(e, unit_of)
    # corrupt: put r0 (holds preictal of r1's seizure) in a different fold than r1 by breaking the unit
    bad_unit = unit_of.copy()
    bad_unit["r0"] = "chb99_U_broken"
    ut2 = pd.concat([ut, pd.DataFrame([{"unit_id": "chb99_U_broken", "fold": (ut.set_index("unit_id").loc[unit_of["r1"], "fold"] + 1) % K}])])
    try:
        tp.validate_folds(e, bad_unit, ut2, K)
    except AssertionError:
        return
    raise AssertionError("leakage across a split preictal interval was not detected")


def test_metrics():
    m = tp.epoch_metrics([0, 0, 0, 1, 1], [0.1, 0.6, 0.2, 0.7, 0.4])
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 2, 1)
    assert abs(m["balanced_accuracy"] - (0.5 + 2 / 3) / 2) < 1e-12
    assert abs(m["roc_auc"] - 5 / 6) < 1e-12
    m1 = tp.epoch_metrics([0, 0, 0], [0.1, 0.6, 0.2])
    assert np.isnan(m1["roc_auc"]) and np.isnan(m1["auc_pr"]) and not m1["both_classes"]
    pred = pd.DataFrame({
        "recording_id": ["A"] * 6 + ["B"] * 4,
        "epoch_idx": list(range(6)) + list(range(4)),
        "t_start_sec": [0, 30, 60, 90, 600, 630, 0, 30, 60, 90],
        "y_true": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
        "y_pred": [1, 1, 0, 1, 1, 0, 0, 0, 1, 0],
        "target_seizure_id": [None] * 6 + ["s1", "s1", "s2", "s2"]})
    s = tp.seizure_metrics(pred, H=5)
    # alarms at 0,30,90 within 5 min refractory -> 1; alarm at 600 -> 2nd
    assert s["n_false_alarms"] == 2 and s["n_seizures"] == 2 and s["n_predicted"] == 1
    assert abs(s["fa_per_hour"] - 2 / (6 * 30 / 3600)) < 1e-9


def test_feature_columns():
    assert len(tp.feature_columns("CW")) == 252 and len(tp.feature_columns("AVG")) == 14
    assert len(tp.feature_columns("CW", "TIME")) == 54 and len(tp.feature_columns("AVG", "SPEC")) == 11


# ---------------------------------------------------------------------------
# LOSO (Leave-One-Seizure-Group-Out), added 2026-11-01
# ---------------------------------------------------------------------------
def _loso_patient():
    """7 isolated 1-h seizure recordings (onset 40 min), one isolated 4-h recording with
    TWO eligible seizures (40 min and 160 min), and 4 isolated 3-h seizure-free recordings.
    Recordings are 10 h apart (never contiguous), so each recording is its own unit.
    -> 9 eligible seizures, 8 seizure groups, 4 seizure-free units."""
    files, t = [], 0.0
    for i in range(7):
        files.append((f"s{i}", t, 3600, [(2400, 2450)])); t += 36000
    files.append(("d0", t, 4 * 3600, [(2400, 2450), (9600, 9650)])); t += 36000
    for i in range(4):
        files.append((f"f{i}", t, 3 * 3600, [])); t += 36000
    return synth_patient(files).assign(patient_id="chb99")


def test_loso_one_seizure_group_per_fold():
    e = _loso_patient()
    unit_of, _ = tp.build_split_units(e)
    assert unit_of.nunique() == 12
    ut, K = tp.assign_folds(e, unit_of)
    assert K == 8, f"K must equal the number of seizure groups (no cap at 5), got {K}"
    cov, fold = tp.validate_folds(e, unit_of, ut, K)
    e2 = e.assign(fold=fold.to_numpy())
    # the two seizures of d0 share a fold (a recording is never split)
    for H in tp.HORIZONS:
        c = cov[cov.horizon_min == H]
        assert c["n_held_out_seizures"].sum() == 9, "every eligible seizure held out exactly once"
        assert c.loc[c.held_out_recordings == "d0", "n_held_out_seizures"].item() == 2
        assert (c["n_held_out_seizures"] >= 1).all()
        assert c["test_pre"].sum() == (e[f"label_h{H}"] == "PREICTAL").sum()        # natural, unbalanced
        assert c["test_inter"].sum() == (e[f"label_h{H}"] == "INTERICTAL").sum()
    # each seizure-free unit tested in exactly one fold; folds identical for every horizon
    assert e2.groupby("recording_id")["fold"].nunique().max() == 1
    assert set(e2.loc[e2.recording_id.str.startswith("f"), "fold"]) <= set(range(K))
    assert (ut.loc[~ut.seizure_group, "fold"] >= 0).all()


def test_loso_detects_two_groups_in_one_fold():
    e = _loso_patient()
    unit_of, _ = tp.build_split_units(e)
    ut, K = tp.assign_folds(e, unit_of)
    bad = ut.copy()
    bad.loc[bad.unit_id == unit_of["s1"], "fold"] = int(bad.loc[bad.unit_id == unit_of["s0"], "fold"].item())
    try:
        tp.validate_folds(e, unit_of, bad, K)
    except AssertionError as ex:
        assert "LOSO" in str(ex)
        return
    raise AssertionError("two seizure groups in one fold were not detected")


def test_loso_eligibility_floor():
    files = [("s0", 0.0, 3600, [(2400, 2450)]), ("s1", 36000.0, 3600, [(2400, 2450)]),
             ("f0", 72000.0, 3 * 3600, [])]
    e = synth_patient(files).assign(patient_id="chb99")
    unit_of, _ = tp.build_split_units(e)
    ut, K = tp.assign_folds(e, unit_of)
    assert K == 0, "fewer than MIN_SEIZURE_UNITS seizure groups -> not eligible"


def test_preictal_availability_flags_partial_interval():
    # one contiguous 6-h recording: seizure A at 60 min, seizure B 40 min after A ends.
    # B: H5 complete (10 epochs); H15/H30 truncated by the 30-min postictal exclusion of A.
    a_on, a_off = 3600, 3650
    b_on = a_off + 40 * 60
    e = synth_patient([("r0", 0.0, 6 * 3600, [(a_on, a_off), (b_on, b_on + 50)])]).assign(patient_id="chb99")
    sid_b = e.loc[(e.label_h5 == "PREICTAL") & (e.dt_next_sec < 600), "target_seizure_id"].iloc[-1]
    av = tp.preictal_availability(e, [sid_b]).set_index("horizon_min")
    assert av.loc[5, "n_preictal_epochs"] == 10 and not av.loc[5, "incomplete_observation"]
    for H in (15, 30):
        assert av.loc[H, "incomplete_observation"], H
        assert av.loc[H, "available_preictal_min"] < H
        assert "postictal_exclusion" in av.loc[H, "missing_reasons"]
        assert av.loc[H, "n_preictal_epochs"] == (e[f"label_h{H}"].eq("PREICTAL") & e.target_seizure_id.eq(sid_b)).sum()


def test_historical_kfold_folder_is_read_only():
    import run_thesis_experiments as rte
    saved = rte.OUT
    try:
        rte.OUT = rte.HISTORICAL_KFOLD_OUT
        try:
            rte.guard_historical()
        except RuntimeError:
            return
        raise AssertionError("writing into the historical K-fold folder was not blocked")
    finally:
        rte.OUT = saved


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as ex:  # report every failure, do not stop at the first
            failed += 1
            import traceback
            print(f"FAIL {t.__name__}: {type(ex).__name__}: {ex}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
