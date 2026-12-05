"""Validation of the final Run B metrics (src/final_metrics_runb.py, added 2026-11-23).

Read-only: checks the written tables and reports against the saved Run B predictions with an
independent sklearn implementation. Run:  .venv/Scripts/python.exe tests/test_final_metrics_runb.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))
import final_metrics_runb as fm  # noqa: E402

FMD = fm.FM
KEYS = fm.KEYS
EXPECTED = {"configs": 18, "cases": 18, "subjects": 17, "folds": 81, "eligible_seizures": 99}   # validation expectations
STALE = [r"patients evaluated \(13\)", r"62,?951", r"55 \(sum over patients\)", r"\b13 patients\b"]


@lru_cache(maxsize=1)
def preds():
    return fm.load_predictions()[0]


def csv(name):
    return pd.read_csv(FMD / name)


def test_18_configurations_and_cohort():
    pooled, cov = csv("pooled_metrics.csv"), csv("coverage.csv")
    assert len(pooled) == len(cov) == EXPECTED["configs"]
    assert set(map(tuple, pooled[KEYS].values)) == {(m, r, H) for m in fm.MODELS for r in fm.REPS for H in fm.HS}
    prov = json.loads((FMD / "provenance.json").read_text(encoding="utf-8"))
    assert prov["n_cases"] == EXPECTED["cases"] and prov["n_subjects"] == EXPECTED["subjects"]
    assert prov["folds_per_configuration"] == [EXPECTED["folds"]]
    assert prov["eligible_seizures_h5"] == EXPECTED["eligible_seizures"]
    assert (cov.cases == EXPECTED["cases"]).all() and (cov.folds == EXPECTED["folds"]).all()
    assert (pooled.n_cases == EXPECTED["cases"]).all()


def test_no_missing_or_duplicated_predictions():
    P = preds()
    cov = csv("coverage.csv")
    assert cov.ok.all() and (cov[["duplicates", "missing", "unexpected", "fold_mismatch", "label_mismatch"]] == 0).all().all()
    assert not P.duplicated(KEYS + ["patient_id", "recording_id", "epoch_idx"]).any()
    # identical test epochs for every model and representation at a horizon
    for H in fm.HS:
        sets = {k: frozenset(map(tuple, g[["patient_id", "recording_id", "epoch_idx"]].values))
                for k, g in P[P.horizon_min == H].groupby(["model", "representation"])}
        assert len(set(sets.values())) == 1


def test_confusion_totals_match_prediction_counts():
    P, pooled, ct = preds(), csv("pooled_metrics.csv"), csv("case_metrics.csv")
    n = P.groupby(KEYS).size().rename("rows").reset_index().merge(pooled, on=KEYS)
    assert ((n.tp + n.tn + n.fp + n.fn) == n.rows).all() and (n.n == n.rows).all()
    assert ((ct.tp + ct.tn + ct.fp + ct.fn) == ct.n).all()
    s = ct.groupby(KEYS)[["tp", "fp", "tn", "fn"]].sum().reset_index().merge(pooled, on=KEYS, suffixes=("_c", ""))
    for k in ["tp", "fp", "tn", "fn"]:
        assert (s[f"{k}_c"] == s[k]).all()


def test_metrics_match_independent_sklearn_recomputation():
    from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                                 f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)
    P, ct, pooled = preds(), csv("case_metrics.csv").set_index(KEYS + ["patient_id"]), csv("pooled_metrics.csv").set_index(KEYS)
    worst = 0.0

    def cmp(a, b):
        nonlocal worst
        if np.isnan(a) and np.isnan(b):
            return
        worst = max(worst, abs(a - b))

    for key, g in P.groupby(KEYS + ["patient_id"]):
        y, p = g.y_true.to_numpy().astype(int), g.y_prob.to_numpy()
        yp = (p >= 0.5).astype(int)
        r = ct.loc[key]
        tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
        assert (tp, fp, tn, fn) == (r.tp, r.fp, r.tn, r.fn)
        cmp(accuracy_score(y, yp), r.accuracy)
        cmp(balanced_accuracy_score(y, yp), r.balanced_accuracy)
        cmp(recall_score(y, yp), r.recall)
        cmp(recall_score(y, yp, pos_label=0), r.specificity)
        cmp(fp / (fp + tn), r.fpr)
        cmp(precision_score(y, yp, zero_division=np.nan), r.precision)
        cmp(f1_score(y, yp, zero_division=0.0), r.f1)
        cmp(f1_score(y, yp, average="macro", zero_division=0.0), r.macro_f1)
        if tp + fp and tn + fn:
            cmp(matthews_corrcoef(y, yp), r.mcc)
        cmp(roc_auc_score(y, p), r.roc_auc)
        cmp(average_precision_score(y, p), r.auc_pr)
        cmp(y.mean(), r.prevalence)
    for key, g in P.groupby(KEYS):
        y, p = g.y_true.to_numpy().astype(int), g.y_prob.to_numpy()
        yp = (p >= 0.5).astype(int)
        r = pooled.loc[key]
        cmp(accuracy_score(y, yp), r.pooled_accuracy)
        cmp(precision_score(y, yp), r.pooled_precision)
        cmp(recall_score(y, yp), r.pooled_recall)
        cmp(matthews_corrcoef(y, yp), r.pooled_mcc)
        cmp(roc_auc_score(y, p), r.pooled_roc_auc)
    assert worst < 1e-9, worst


def test_mean_per_case_and_pooled_are_distinct_and_correct():
    ct, summ, pooled = csv("case_metrics.csv"), csv("summary_metrics.csv").set_index(KEYS), csv("pooled_metrics.csv").set_index(KEYS)
    differ = 0
    for key, g in ct.groupby(KEYS):
        for k in ["accuracy", "precision", "recall", "roc_auc", "seizure_sensitivity", "fa_per_hour"]:
            assert abs(g[k].dropna().mean() - summ.loc[key, f"{k}_mean"]) < 1e-12
        x = pooled.loc[key]
        assert abs(x.pooled_precision - x.tp / (x.tp + x.fp)) < 1e-12
        assert abs(x.pooled_fa_per_hour - g.n_false_alarms.sum() / g.interictal_hours.sum()) < 1e-12
        assert abs(x.pooled_seizure_sensitivity - g.n_predicted.sum() / g.n_seizures.sum()) < 1e-12
        differ += abs(summ.loc[key, "precision_mean"] - x.pooled_precision) > 1e-6
    assert differ > 0          # the two summaries are genuinely different quantities


def test_seizure_counts_and_onsets():
    ct, inv = csv("case_metrics.csv"), pd.read_csv(fm.OUT / "seizure_inventory.csv")
    incl = pd.read_csv(fm.OUT / "dataset_summary.csv").query("status == 'included'").patient_id
    inv = inv[inv.patient_id.isin(incl)]
    for H in fm.HS:
        assert (ct[ct.horizon_min == H].groupby(["model", "representation"]).n_seizures.sum() == int((inv[f"n_preictal_h{H}"] > 0).sum())).all()
    L = csv("lead_times.csv")
    assert (L.earliest_possible_sec < L.horizon_min * 60).all() and (L.earliest_possible_sec >= 0).all()
    d = L[L.detected]
    assert (d.lead_time_sec <= d.earliest_possible_sec + 1e-9).all()
    det = d.groupby(KEYS).size().reset_index(name="d").merge(csv("pooled_metrics.csv"), on=KEYS)
    assert (det.d == det.n_predicted).all()


def _reports():
    return [fm.report_path(r, H, m) for m in fm.MODELS for r in fm.REPS for H in fm.HS]


def test_active_reports_use_run_b_only():
    pooled = csv("pooled_metrics.csv").set_index(KEYS)
    files = _reports() + [fm.ROOT / "FINAL_COMPARISON.md", fm.ROOT / "DETAILED_METRICS_COMPARISON.md"]
    assert len(set(files)) == 20
    for f in files:
        t = f.read_text(encoding="utf-8")
        for pat in STALE:
            assert not re.search(pat, t), (f, pat)
        assert t.count(fm.MARKER) <= 1
    for m in fm.MODELS:
        for r in fm.REPS:
            for H in fm.HS:
                t = fm.report_path(r, H, m).read_text(encoding="utf-8")
                assert fm.MARKER in t and "18 cases / 17 subjects" in t and "outer LOSO folds 81" in t
                x = pooled.loc[(m, r, H)]
                assert f"TP {int(x.tp):,}" in t and f"FN {int(x.fn):,}" in t and f"test epochs {int(x.n):,}" in t
                assert f"{int(x.n_seizures)} / {int(x.n_predicted)}" in t


def test_top_level_paths_point_to_run_b_and_legacy_is_preserved():
    O = fm.tp.PROJECT_ROOT / "outputs"
    for m in fm.MODELS:
        for r in fm.REPS:
            for H in fm.HS:
                sub = Path(fm.REPORT_DIRS[r]) / f"H{H:02d}_{H}min" / m / "report.md"
                stub = (O / sub).read_text(encoding="utf-8")
                assert "SUPERSEDED" in stub and f"expanded_cohort_baseline/{sub.as_posix()}" in stub
                assert "generated by src/final_reports.py" not in stub        # final_reports refuses to overwrite it
                assert "patients evaluated (13)" in (O / "legacy_run_A_13_cases" / sub).read_text(encoding="utf-8")
    assert "expanded_cohort_baseline/FINAL_COMPARISON.md" in (O / "FINAL_COMPARISON.md").read_text(encoding="utf-8")


def test_every_number_is_traceable_to_existing_sources():
    prov = json.loads((FMD / "provenance.json").read_text(encoding="utf-8"))
    for name, h in prov["prediction_sha256"].items():
        p = fm.OUT / "predictions" / name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h, name    # predictions unchanged since the tables were written
    for f in _reports() + [fm.ROOT / "DETAILED_METRICS_COMPARISON.md"]:
        srcs = re.findall(r"- `(internal_data/final_metrics/[^`]+)`", f.read_text(encoding="utf-8"))
        assert len(srcs) == len(fm.SRC) and all((fm.ROOT / s).exists() for s in srcs), f
    V = json.loads((FMD / "validation.json").read_text(encoding="utf-8"))
    assert all(v["pass"] for v in V.values())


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
