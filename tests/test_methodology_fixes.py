"""Regression tests for the 2026-11-01 methodology fixes (run: python tests/test_methodology_fixes.py):
  1. preictal epoch boundaries (interval convention, onsets on the 30-s grid),
  2. false-alarm refractory across truly contiguous recordings (never across real gaps),
  3. seizure sensitivity for all eligible seizures and for fully observed preictal windows.
Plain asserts, synthetic data only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # pipeline modules live in src/
sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_pipeline as tp  # noqa: E402
from test_thesis_pipeline import lab, synth_patient  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Preictal epoch boundaries
# ---------------------------------------------------------------------------
def pre_idx(e, rid, H):
    return sorted(e[(e.recording_id == rid) & (e[f"label_h{H}"] == "PREICTAL")].epoch_idx)


def test_onset_on_grid_includes_epoch_ending_at_onset():
    e = synth_patient([("A", 0, 7200, [(3600, 3660)])])          # onset exactly on the 30-s grid
    for H in tp.HORIZONS:
        n = H * 2
        assert pre_idx(e, "A", H) == list(range(120 - n, 120)), H   # epochs inside [onset - H, onset)
        tp.validate_labels(e, H)
    assert lab(e, "A", 119, 5) == ("PREICTAL", None)                # [3570, 3600) ends AT onset
    assert lab(e, "A", 109, 5) == (None, "ambiguous_preictal_gap")  # [3270, 3300) lies before the window
    assert lab(e, "A", 120, 5) == (None, "seizure_overlap")
    assert not (e[[f"reason_h{H}" for H in tp.HORIZONS]] == "seizure_onset_boundary").any().any()


def test_onset_off_grid_same_epoch_count():
    e = synth_patient([("A", 0, 7200, [(3615, 3675)])])          # onset 15 s into an epoch
    for H in tp.HORIZONS:
        assert pre_idx(e, "A", H) == list(range(120 - H * 2, 120)), H
    assert lab(e, "A", 120, 5) == (None, "seizure_overlap")       # [3600, 3630) overlaps the seizure


def test_cross_recording_onset_at_file_start():
    # B starts exactly when A ends and its seizure starts at B's first second (onset abs 3600):
    # A's last epoch ends at onset -> PREICTAL via the patient timeline; A and B stay linked.
    e = synth_patient([("A", 0, 3600, []), ("B", 3600, 3600, [(0, 60)]), ("C", 7200, 3600, [])])
    assert lab(e, "A", 119, 5) == ("PREICTAL", None)
    assert pre_idx(e, "A", 5) == list(range(110, 120))
    assert lab(e, "B", 0, 5) == (None, "seizure_overlap")
    unit_of, pairs = tp.build_split_units(e)
    assert unit_of["A"] == unit_of["B"] and ("A", "B") in pairs
    for H in tp.HORIZONS:
        tp.validate_labels(e, H)


def test_availability_complete_for_grid_aligned_seizure():
    e = synth_patient([("A", 0, 7200, [(3600, 3660)])])
    sid = e["target_seizure_id"].dropna().iloc[0]
    av = tp.preictal_availability(e, [sid]).set_index("horizon_min")
    for H in tp.HORIZONS:
        assert av.loc[H, "n_preictal_epochs"] == av.loc[H, "n_window_epochs"] == H * 2
        assert not av.loc[H, "incomplete_observation"] and av.loc[H, "missing_reasons"] == ""


# ---------------------------------------------------------------------------
# 2. False-alarm refractory
# ---------------------------------------------------------------------------
def stream_pred(recs, alarms, fold=None):
    """recs: [(recording_id, abs_start or nan, duration_s)], all epochs INTERICTAL;
    alarms: set of (recording_id, epoch_idx) with y_pred = 1."""
    rows = []
    for i, (rid, a0, d) in enumerate(recs):
        for k in range(int(d // 30)):
            rows.append({"patient_id": "chb99", "fold": (fold or {}).get(rid, 0), "recording_id": rid, "epoch_idx": k,
                         "t_start_sec": k * 30.0, "y_true": 0, "y_pred": int((rid, k) in alarms),
                         "target_seizure_id": None, "rec_abs_start_sec": a0, "rec_duration_sec": float(d)})
    return pd.DataFrame(rows)


def n_fa(pred, H=5):
    return tp.seizure_metrics(pred, H)["n_false_alarms"]


def test_refractory_continues_across_contiguous_recordings():
    p = stream_pred([("r1", 0.0, 600), ("r2", 605.0, 600)], {("r1", 19), ("r2", 0)})   # 35 s apart, gap 5 s
    assert n_fa(p) == 1
    assert "contiguous" in tp.seizure_metrics(p, 5)["fa_refractory_scope"]
    # chain of three contiguous files
    p = stream_pred([("r1", 0.0, 600), ("r2", 607.0, 600), ("r3", 1210.0, 600)], {("r1", 19), ("r2", 3), ("r3", 0)})
    assert n_fa(p) == 2          # r1/19 at 570 s counts; r2/3 at 697 s suppressed; r3/0 at 1210 s counts


def test_refractory_never_bridges_real_gaps():
    al = {("r1", 19), ("r2", 0)}
    assert n_fa(stream_pred([("r1", 0.0, 600), ("r2", 700.0, 600)], al)) == 2      # gap 100 s > 60 s
    assert n_fa(stream_pred([("r1", 0.0, 600), ("r2", 660.0, 600)], al)) == 1      # gap exactly 60 s
    assert n_fa(stream_pred([("r1", 0.0, 600), ("r2", 661.0, 600)], al)) == 2      # gap 61 s
    assert n_fa(stream_pred([("r1", np.nan, 600), ("r2", np.nan, 600)], al)) == 2  # no clock times
    assert n_fa(stream_pred([("r1", 0.0, 600), ("r2", 605.0, 600)], al, fold={"r2": 1})) == 2   # other model
    old = stream_pred([("r1", 0.0, 600), ("r2", 605.0, 600)], al).drop(columns=["rec_abs_start_sec", "rec_duration_sec"])
    assert n_fa(old) == 2        # old prediction files without timing: per recording, as before


def test_refractory_uses_clock_time_including_the_gap():
    # r1 alarm at 570 s; r2 (gap 55 s) epoch 8 starts at 655 + 240 = 895 s -> 325 s later: new false alarm
    # (on a gapless concatenated clock it would be 270 s and be suppressed)
    assert n_fa(stream_pred([("r1", 0.0, 600), ("r2", 655.0, 600)], {("r1", 19), ("r2", 8)})) == 2
    assert n_fa(stream_pred([("r1", 0.0, 600), ("r2", 655.0, 600)], {("r1", 19), ("r2", 7)})) == 1   # 295 s


def test_refractory_within_recording_and_seizure_boundaries():
    assert n_fa(stream_pred([("r1", 0.0, 1200)], {("r1", 0), ("r1", 8)})) == 1      # 240 s < 300 s
    assert n_fa(stream_pred([("r1", 0.0, 1200)], {("r1", 0), ("r1", 10)})) == 2     # 300 s >= H
    # alarms on PREICTAL epochs are true alarms: not false alarms, they do not start a refractory period,
    # and they do not change the seizure count
    p = stream_pred([("r1", 0.0, 1200)], {("r1", 0), ("r1", 5), ("r1", 12)})
    p.loc[p.epoch_idx.between(4, 9), ["y_true", "target_seizure_id"]] = [1, "r1_sz0"]
    s = tp.seizure_metrics(p, 5)
    assert s["n_false_alarms"] == 2 and s["n_seizures"] == 1 and s["n_predicted"] == 1   # epochs 0 and 12 (360 s)
    # interictal false alarms on both sides of a seizure (>= 1 h apart by the labeling rules) are 2 events
    p = stream_pred([("r1", 0.0, 3600), ("r2", 3605.0, 3600)], {("r1", 0), ("r2", 119)})
    assert n_fa(p, 30) == 2


# ---------------------------------------------------------------------------
# 3. Incomplete preictal intervals
# ---------------------------------------------------------------------------
def sz_pred():
    """s1: 4 PREICTAL test epochs, one alarm; s2: 2 PREICTAL test epochs, no alarm."""
    rows = [{"patient_id": "chb99", "fold": 0, "recording_id": "r1", "epoch_idx": k, "t_start_sec": 30.0 * k,
             "y_true": 1, "y_pred": int(k == 1), "target_seizure_id": "s1"} for k in range(4)]
    rows += [{"patient_id": "chb99", "fold": 1, "recording_id": "r2", "epoch_idx": k, "t_start_sec": 30.0 * k,
              "y_true": 1, "y_pred": 0, "target_seizure_id": "s2"} for k in range(2)]
    rows += [{"patient_id": "chb99", "fold": 1, "recording_id": "r3", "epoch_idx": k, "t_start_sec": 30.0 * k,
              "y_true": 0, "y_pred": 0, "target_seizure_id": None} for k in range(20)]
    return pd.DataFrame(rows)


def test_sensitivity_all_eligible_and_complete_only():
    s = tp.seizure_metrics(sz_pred(), 5, complete={"s1"})
    assert s["n_seizures"] == 2 and s["seizure_sensitivity"] == 0.5                  # all eligible: both kept
    assert s["n_seizures_complete"] == 1 and s["seizure_sensitivity_complete"] == 1.0
    assert s["n_seizures_incomplete"] == 1 and s["seizure_sensitivity_incomplete"] == 0.0
    assert s["n_seizures_complete"] + s["n_seizures_incomplete"] == s["n_seizures"]
    u = tp.seizure_metrics(sz_pred(), 5)                                             # completeness unknown
    assert u["seizure_sensitivity"] == 0.5 and np.isnan(u["seizure_sensitivity_complete"])


def test_complete_ids_from_inventory_and_events():
    inv = pd.DataFrame({"seizure_id": ["s1", "s2", "s3"], "n_preictal_h5": [10, 4, 0],
                        "incomplete_observation_h5": ["False", "True", "False"]})       # as read back from CSV
    assert tp.complete_seizure_ids(inv, 5) == {"s1"}                                  # s3 not eligible at all
    inv["incomplete_observation_h5"] = [False, True, False]
    assert tp.complete_seizure_ids(inv, 5) == {"s1"}
    ev = tp.seizure_events(sz_pred(), {"s1"}).set_index("seizure_id")
    assert ev.loc["s1", "predicted"] and not ev.loc["s2", "predicted"]
    assert ev.loc["s1", "preictal_complete"] and not ev.loc["s2", "preictal_complete"]
    assert ev.loc["s1", "n_preictal_test"] == 4


def test_incomplete_flag_from_availability():
    # seizure 10 min after the observed start: H=5 window complete, H=15/30 truncated by missing context
    e = synth_patient([("A", 0, 7200, [(2400, 2460)])])
    sid = e["target_seizure_id"].dropna().iloc[0]
    av = tp.preictal_availability(e, [sid]).set_index("horizon_min")
    assert not av.loc[5, "incomplete_observation"] and av.loc[5, "n_preictal_epochs"] == 10
    for H in (15, 30):
        n = av.loc[H, "n_preictal_epochs"]
        assert 0 < n < H * 2 and av.loc[H, "incomplete_observation"]
        assert n == (e[f"label_h{H}"].eq("PREICTAL") & e.target_seizure_id.eq(sid)).sum()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print("PASS", t.__name__)
        except Exception as ex:  # report every failure
            failed += 1
            import traceback; traceback.print_exc()
            print("FAIL", t.__name__, type(ex).__name__, ex)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
