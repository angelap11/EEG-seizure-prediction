"""Tests for E1 (threshold selection) and E2 (feature groups) (run: python tests/test_improvements.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_threshold_selection as e1  # noqa: E402
import thesis_pipeline as tp  # noqa: E402
from test_tcn_training import masks, synth_ep  # noqa: E402


def test_t1_equals_brute_force():
    rng = np.random.RandomState(0)
    for _ in range(20):
        y = (rng.rand(300) < 0.1).astype(int); y[:2] = [0, 1]
        s = np.round(rng.rand(300) * (0.6 + 0.3 * y), 3)            # ties included
        thr, ba, _ = e1.select_t1(s, y)
        best = max(((0.5 * (((s >= c) & (y == 1)).sum() / y.sum() + ((s < c) & (y == 0)).sum() / (1 - y).sum()), c)
                    for c in np.unique(np.r_[s, 0.5])), key=lambda t: (round(t[0], 12), t[1]))
        assert np.isclose(ba, best[0]) and thr == best[1]


def frame(rng, n_rec=4, n=40):
    rows = []
    for r in range(n_rec):
        y = np.zeros(n, int); y[-6:] = 1 if r % 2 == 0 else 0
        rows.append(pd.DataFrame({"patient_id": "p", "recording_id": f"r{r}", "epoch_idx": np.arange(n), "t_start_sec": np.arange(n) * 30.,
                                  "target_seizure_id": np.where(y == 1, f"s{r}", None), "rec_abs_start_sec": r * (n * 30 + 5.),
                                  "rec_duration_sec": n * 30., "y_true": y, "score": np.round(rng.rand(n) * (0.7 + 0.3 * y), 2),
                                  "fold": r // 2}))
    return pd.concat(rows, ignore_index=True)


def test_t2_equals_brute_force_over_all_unique_scores():
    rng = np.random.RandomState(1)
    for _ in range(15):
        fr = frame(rng)
        thr, sens, fah, feas, _ = e1.select_t2(fr, 5)
        R = []
        for c in np.unique(np.r_[fr.score, 0.5]):
            m = tp.seizure_metrics(fr.assign(y_pred=(fr.score >= c).astype(int)), 5)
            R.append((c, m["seizure_sensitivity"], m["fa_per_hour"]))
        R = pd.DataFrame(R, columns=["thr", "sens", "fah"])
        f = R[R.fah <= e1.FA_BUDGET + 1e-12]
        best = (f.sort_values(["sens", "fah", "thr"], ascending=[False, True, False]) if len(f)
                else R.sort_values(["fah", "thr"], ascending=[True, False])).iloc[0]
        assert np.isclose(sens, best.sens) and np.isclose(fah, best.fah), (thr, sens, fah, best.to_dict())


def test_fa_count_non_increasing_in_threshold():
    rng = np.random.RandomState(2)
    fr = frame(rng)
    fa = [tp.seizure_metrics(fr.assign(y_pred=(fr.score >= c).astype(int)), 5)["n_false_alarms"] for c in np.unique(fr.score)]
    assert all(a >= b for a, b in zip(fa, fa[1:]))


def test_inner_scores_never_touch_outer_test():
    ep = synth_ep()
    X = ep[tp.feature_columns("AVG")].to_numpy(float)
    for k in range(3):
        tr, te, y = masks(ep, k)
        for m in ("LR", "RF"):
            s, ifold, usable, warns, ng = e1.inner_oof(ep, X, y, tr, m)
            assert not (np.isfinite(s) & te).any() and np.isfinite(s[tr]).all()
            assert set(ifold[tr]) == {j for j, _, _ in usable} and k not in set(ifold[tr])


def test_feature_groups_definitions():
    G = tp.FEATURE_GROUPS
    assert G["ALL"] == list(tp.FEATURES) and len(G["TIME"]) == 3 and len(G["SPEC"]) == 11
    assert G["SPEC_REL"] == ["rel_delta", "rel_theta", "rel_alpha", "rel_beta", "theta_alpha_ratio", "delta_beta_ratio"]
    assert set(tp.FEATURES) - set(G["NO_DELTA"]) == {"delta", "rel_delta", "delta_beta_ratio"}
    assert set(tp.FEATURES) - set(G["NO_THETA"]) == {"theta", "rel_theta", "theta_alpha_ratio"}
    assert set(tp.FEATURES) - set(G["NO_ALPHA"]) == {"alpha", "rel_alpha", "theta_alpha_ratio"}
    assert set(tp.FEATURES) - set(G["NO_BETA"]) == {"beta", "rel_beta", "delta_beta_ratio"}
    for g, feats in G.items():
        assert tp.feature_columns("AVG", g) == [f"avg__{f}" for f in feats]
        assert len(tp.feature_columns("CW", g)) == 18 * len(feats)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t(); print("PASS", t.__name__)
        except Exception as ex:  # report every failure
            failed += 1; import traceback; traceback.print_exc(); print("FAIL", t.__name__, type(ex).__name__, ex)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
