"""Execution-safety tests for the full grid (run: python tests/test_execution_safety.py):
resume skips completed configurations, partial files are never taken as complete, prepare refuses
to overwrite the split under existing predictions, failures are saved per configuration, and all
18 report destinations exist and are writable. Synthetic data in a temporary folder only.
"""
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # pipeline modules live in src/
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_thesis_experiments as rte  # noqa: E402
import thesis_pipeline as tp  # noqa: E402
from test_tcn_training import synth_ep  # noqa: E402


class TempOut:
    def __enter__(self):
        self.d = tempfile.TemporaryDirectory()
        self.saved = rte.OUT, rte.CACHE
        rte.OUT = Path(self.d.name) / "internal_data"
        rte.CACHE = rte.OUT / "cache"
        rte.CACHE.mkdir(parents=True)
        ep = synth_ep()
        ep.to_parquet(rte.CACHE / "chb97_epochs.parquet", index=False)
        pd.DataFrame([{"patient_id": "chb97", "status": "included", "reason": ""}]).to_csv(rte.OUT / "dataset_summary.csv", index=False)
        return rte.OUT

    def __exit__(self, *a):
        rte.OUT, rte.CACHE = self.saved
        self.d.cleanup()


def test_resume_skips_completed_configuration():
    with TempOut() as out:
        rte.run_models(["chb97"], ["LR"], ["AVG"], ["ALL"], "t")
        f = out / "predictions" / "t__chb97__AVG__ALL__LR.parquet"
        assert f.exists() and not list(out.rglob("*.partial"))
        m0 = f.stat().st_mtime_ns
        rte.run_models(["chb97"], ["LR"], ["AVG", "CW"], ["ALL"], "t")        # resume + one new configuration
        assert f.stat().st_mtime_ns == m0                                     # not recomputed / not overwritten
        assert (out / "predictions" / "t__chb97__CW__ALL__LR.parquet").exists()
        assert "skip existing t__chb97__AVG__ALL__LR.parquet" in (out / "experiment_run_log.md").read_text(encoding="utf-8")


def test_partial_file_is_not_treated_as_complete():
    with TempOut() as out:
        (out / "predictions").mkdir()
        stale = out / "predictions" / "t__chb97__AVG__ALL__LR.parquet.partial"
        stale.write_text("interrupted write")
        rte.run_models(["chb97"], ["LR"], ["AVG"], ["ALL"], "t")
        f = out / "predictions" / "t__chb97__AVG__ALL__LR.parquet"
        assert len(pd.read_parquet(f)) > 0                                    # recomputed in full


def test_prepare_refuses_when_predictions_exist():
    with TempOut() as out:
        rte.run_models(["chb97"], ["LR"], ["AVG"], ["ALL"], "t")
        try:
            rte.prepare(["chb97"])
        except RuntimeError as ex:
            assert "Resume with the 'models' stage" in str(ex)
            return
        raise AssertionError("prepare overwrote the split under existing predictions")


def test_failed_folds_saved_per_configuration():
    with TempOut() as out:
        ep = pd.read_parquet(rte.CACHE / "chb97_epochs.parquet")
        # fold 0 holds the only seizure groups' PREICTAL except R0 -> remove PREICTAL from R1, R2:
        # training without fold 0 then has one class -> "train has one class at fold 0", recorded, not dropped
        for h in tp.HORIZONS:
            ep.loc[ep.recording_id.isin(["R1", "R2"]) & (ep[f"label_h{h}"] == "PREICTAL"), f"label_h{h}"] = "INTERICTAL"
        ep.to_parquet(rte.CACHE / "chb97_epochs.parquet", index=False)
        rte.run_models(["chb97"], ["LR"], ["AVG"], ["ALL"], "t")
        ff = pd.read_csv(out / "failed_folds.csv")
        assert len(ff) == 3 and set(ff.fold) == {0} and set(ff.horizon_min) == set(tp.HORIZONS)
        assert ff.reason.str.contains("one class").all()


def test_tcn_records_written_atomically_and_never_overwritten():
    with TempOut() as out:
        p = out / "tcn_training" / "t__chb97__AVG__ALL.json"
        rte.write_tcn_log(p, [{"a": 1}])
        assert p.exists() and not p.with_name(p.name + ".partial").exists()
        try:
            rte.write_tcn_log(p, [{"a": 2}])
        except RuntimeError:
            return
        raise AssertionError("TCN record overwritten")


def test_all_18_destinations_exist_and_are_writable():
    dirs = [rte.final_dir(r, H, m) for r in ("AVG", "CW") for H in tp.HORIZONS for m in rte.FINAL_MODELS]
    assert len(set(dirs)) == 18
    for d in dirs:
        assert d.is_dir() and os.access(d, os.W_OK), d
        assert d.parent.parent.parent == rte.OUTPUTS
    assert rte.OUT == rte.OUTPUTS / "internal_data" and rte.OUT.is_dir() and os.access(rte.OUT, os.W_OK)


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
