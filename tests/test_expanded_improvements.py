"""Tests for src/exp_expanded_improvements.py (2026-11-07). Plain asserts.
Run: ./.venv/Scripts/python.exe tests/test_expanded_improvements.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import exp_expanded_improvements as X  # noqa: E402
import thesis_pipeline as tp           # noqa: E402


def test_log_only_power_columns():
    for rep in ("AVG", "CW"):
        cols = tp.feature_columns(rep)
        M = np.full((3, len(cols)), 0.25)
        out = X.transform(M, cols, True)
        changed = {X.feat_name(c) for c, ch in zip(cols, (out != M).any(axis=0)) if ch}
        assert changed == set(X.LOG_FEATURES), changed
        assert np.allclose(out[:, [i for i, c in enumerate(cols) if X.feat_name(c) == "var"]], np.log10(0.25))
        assert (X.transform(M, cols, False) is M)


def test_log_refuses_non_positive():
    cols = tp.feature_columns("AVG")
    M = np.ones((2, len(cols)))
    M[0, cols.index("avg__delta")] = 0.0
    try:
        X.transform(M, cols, True)
    except ValueError:
        return
    raise AssertionError("log applied to a non-positive power value")


def test_non_power_features_untouched():
    cols = tp.feature_columns("CW")
    M = np.random.default_rng(0).uniform(0.1, 2, (4, len(cols)))
    out = X.transform(M, cols, True)
    for name in ("std", "rms", "rel_delta", "theta_alpha_ratio", "entropy"):
        idx = [i for i, c in enumerate(cols) if X.feat_name(c) == name]
        assert np.array_equal(out[:, idx], M[:, idx]), name


def test_inner_select_tiebreak_and_no_test_use():
    """Synthetic patient: 3 seizure groups in outer TRAIN; selection must use only outer-TRAIN rows."""
    rng = np.random.default_rng(1)
    n = 400
    fold = np.repeat([0, 1, 2, 3], n // 4)
    y = np.zeros(n, int)
    for f in range(4):
        y[f * 100: f * 100 + 15] = 1
    ep = pd.DataFrame({"fold": fold})
    Xm = rng.normal(size=(n, 3)) + y[:, None] * 0.8
    tr = fold != 0
    Xm_poison = Xm.copy()
    Xm_poison[~tr] = 1e6                       # outer TEST rows must not influence anything
    a = X.inner_select(ep, Xm, y, tr, X.make_lr, X.LR_C_GRID, parallel=False)
    b = X.inner_select(ep, Xm_poison, y, tr, X.make_lr, X.LR_C_GRID, parallel=False)
    assert a[0] == b[0] and [r["mean_inner_auc"] for r in a[1]] == [r["mean_inner_auc"] for r in b[1]]
    assert len(a[4]) == 3 and all(not np.isfinite(o[~tr]).any() for o in a[2].values())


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
