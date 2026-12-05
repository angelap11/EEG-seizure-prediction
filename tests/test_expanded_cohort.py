"""Tests for the 2026-11-07 expanded-cohort additions (EDF-header timeline fallback, results root).
Plain asserts (no pytest dependency). Run: ./.venv/Scripts/python.exe tests/test_expanded_cohort.py"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import chbmit_pipeline as cp  # noqa: E402

_INDEX = None


def index():
    global _INDEX
    if _INDEX is None:
        _INDEX = cp.load_corpus_index(cp.META_DIR)
    return _INDEX


def _edf_header(path, date="25.01.07", time="16.26.28", n_rec=3600, rec_dur=1):
    b = bytearray(b" " * 256)
    b[0:8] = b"0       "
    b[168:176] = date.encode()
    b[176:184] = time.encode()
    b[236:244] = f"{n_rec:<8d}".encode()
    b[244:252] = f"{rec_dur:<8d}".encode()
    Path(path).write_bytes(bytes(b) + b"\0" * 16)


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


def test_edf_header_start_parses():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.edf"
        _edf_header(p)
        h = cp.edf_header_start(p)
        assert h["time_of_day_sec"] == 16 * 3600 + 26 * 60 + 28 and h["duration_sec"] == 3600.0
        assert h["start"].year == 2007


def test_empty_header_raises():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "e.edf"
        p.write_bytes(b"")
        _raises(lambda: cp.edf_header_start(p))


def _fake_index(names):
    return {"records": [f"chbX9/{n}" for n in names], "summaries": {"chbX9": {"files": [], "montages": []}}}


def test_header_timeline_day_rollover_and_overlap():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _edf_header(d / "a.edf", "25.01.07", "23.30.00", 3600)
        _edf_header(d / "b.edf", "26.01.07", "00.30.05", 3600)
        tl = cp.edf_header_timeline(_fake_index(["a.edf", "b.edf"]), "chbX9", d)
        assert list(tl["edf_name"]) == ["a.edf", "b.edf"]
        assert abs(tl["gap_before_sec"].iloc[1] - 5.0) < 1e-9
        _edf_header(d / "c.edf", "26.01.07", "00.00.00", 3600)   # overlaps a.edf by 30 min
        _raises(lambda: cp.edf_header_timeline(_fake_index(["a.edf", "c.edf"]), "chbX9", d))


def test_header_timeline_ignored_when_summary_has_clocks():
    """Cases with summary clock times: the recording table is IDENTICAL with or without a header timeline."""
    a = cp.patient_recording_table(index(), "chb01")
    bogus = pd.DataFrame({"edf_name": a["edf_name"], "abs_start_sec": 0.0, "abs_end_sec": 1.0,
                          "summary_duration_sec": 1.0, "gap_before_sec": np.nan, "timeline_source": "edf_header"})
    b = cp.patient_recording_table(index(), "chb01", header_timeline=bogus)
    pd.testing.assert_frame_equal(a, b)
    assert cp.summary_has_clock_times(index(), "chb01") and not cp.summary_has_clock_times(index(), "chb24")


def test_chb24_header_timeline_one_block():
    if not (cp.EDF_DIR / "chb24_01.edf").exists():
        print("  (skipped: chb24 EDFs not available; set CHBMIT_EDF_DIR)")
        return
    tl = cp.edf_header_timeline(index(), "chb24", cp.EDF_DIR)
    rt = cp.patient_recording_table(index(), "chb24", header_timeline=tl)
    assert len(rt) == 22 and np.isfinite(rt["abs_start_sec"]).all()
    assert len(set(cp.contiguous_blocks(rt).values())) == 1
    default = cp.patient_recording_table(index(), "chb24")
    assert np.isnan(default["abs_start_sec"]).all()          # default behaviour unchanged


def test_results_root_default_unchanged():
    saved = os.environ.pop("EEG_RESULTS_ROOT", None), os.environ.pop("EEG_TIMELINE_FALLBACK", None)
    try:
        import importlib
        import run_thesis_experiments as rte
        importlib.reload(rte)
        assert rte.RESULTS_ROOT == rte.OUTPUTS and rte.OUT == rte.OUTPUTS / "internal_data"
        assert rte.final_dir("CW", 30, "TCN") == rte.OUTPUTS / "CHANNEL_WISE" / "H30_30min" / "TCN"
        assert rte.TIMELINE_FALLBACK == "none"
    finally:
        for k, v in zip(("EEG_RESULTS_ROOT", "EEG_TIMELINE_FALLBACK"), saved):
            if v is not None:
                os.environ[k] = v


def test_outputs_override_redirects_report_tree():
    """Regression (2026-11-07): tests/code that redirect rte.OUTPUTS must also redirect report.md and
    FINAL_COMPARISON.md (a first version used an import-time root and let test_final_reports write into outputs/)."""
    saved_env = os.environ.pop("EEG_RESULTS_ROOT", None)
    import run_thesis_experiments as rte
    saved = rte.OUTPUTS
    try:
        rte.OUTPUTS = Path(tempfile.gettempdir()) / "fake_outputs"
        assert rte.results_root() == rte.OUTPUTS
        assert str(rte.final_dir("AVG", 5, "LR")).startswith(str(rte.OUTPUTS))
    finally:
        rte.OUTPUTS = saved
        if saved_env is not None:
            os.environ["EEG_RESULTS_ROOT"] = saved_env


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as ex:
            failed += 1
            import traceback
            print(f"FAIL {t.__name__}: {type(ex).__name__}: {ex}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
