"""Unit tests for resource_benchmark.py (synthetic data; no EDF, no models)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # pipeline modules live in src/
import chbmit_pipeline as cp  # noqa: E402
import resource_benchmark as rb  # noqa: E402
import thesis_pipeline as tp  # noqa: E402


def test_subsets_nested_balanced_and_valid():
    ks = sorted(rb.CHANNEL_SUBSETS)
    assert ks == [1, 3, 6, 12, 18]
    for a, b in zip(ks, ks[1:]):
        assert set(rb.CHANNEL_SUBSETS[a]) < set(rb.CHANNEL_SUBSETS[b])
    for k, s in rb.CHANNEL_SUBSETS.items():
        assert len(set(s)) == k and set(s) <= set(tp.CHANNELS)
        lateral = [c for c in s if c not in ("FZ_CZ", "CZ_PZ")]
        odd = {"1", "3", "5", "7"}            # 10-20: odd = left, even = right
        left = sum(any(ch[-1] in odd for ch in c.split("_")) for c in lateral)
        assert left * 2 == len(lateral), f"subset {k} not hemispherically balanced"


def test_cols_for():
    assert rb.cols_for("CW", "ALL") == tp.feature_columns("CW", "ALL")
    assert rb.cols_for("AVG", "SPEC") == tp.feature_columns("AVG", "SPEC")
    assert rb.cols_for("CW18", "ALL") == tp.feature_columns("CW", "ALL")
    assert rb.cols_for("CW1", "ALL") == [f"{f}__CZ_PZ" for f in tp.FEATURES]
    assert len(rb.cols_for("CW6", "ALL")) == 6 * 14


def test_group_feature_functions_equal_compute_features():
    rng = np.random.default_rng(0)
    for C in (1, 3, 18):
        ep = rng.standard_normal((4, C, 7680)) * 1e-5
        cw, av = cp.compute_features(ep, 256.0)
        for g in ("TIME", "SPEC"):
            idx = [cp.FEATURES.index(f) for f in tp.FEATURE_GROUPS[g]]
            cwg, avg = rb.FEATURE_FUNCS[g](ep, 256.0)
            np.testing.assert_allclose(cwg, cw[..., idx], rtol=1e-12, atol=0)
            np.testing.assert_allclose(avg, av[:, idx], rtol=1e-12, atol=0)


def test_single_channel_cw_differs_from_avg18():
    """CW1 (one channel) and AVG18 (mean over 18 channels) are different representations."""
    rng = np.random.default_rng(1)
    ep = rng.standard_normal((2, 18, 7680)) * np.linspace(1, 3, 18)[None, :, None]
    cw, av = cp.compute_features(ep, 256.0)
    cz = tp.CHANNELS.index("CZ_PZ")
    assert not np.allclose(cw[:, cz, :], av)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
