"""Tests for the TCN inner-validation / early-stopping / retraining procedure
(run: python tests/test_tcn_training.py). Plain asserts, synthetic data, tiny epoch budgets.
Two tests read existing outputs (outputs/loso_experiments, read-only) and are skipped if absent.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # pipeline modules live in src/
import run_thesis_experiments as rte  # noqa: E402
import thesis_pipeline as tp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PRELIM = ROOT / "outputs" / "loso_experiments"


class SmallBudget:
    """Temporarily shrink the epoch budget so the tests run in seconds."""
    def __init__(self, max_epochs=6, patience=2, fallback=3):
        self.new = dict(TCN_MAX_EPOCHS=max_epochs, TCN_PATIENCE=patience, TCN_FALLBACK_EPOCHS=fallback)

    def __enter__(self):
        self.old = {k: getattr(rte, k) for k in self.new}
        for k, v in self.new.items():
            setattr(rte, k, v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(rte, k, v)


def synth_ep(H=5, no_pre_folds=()):
    """5 recordings = 5 split units. Seizure groups R0, R1, R2 (folds 0, 1, 2); seizure-free
    R3 -> fold 0, R4 -> fold 1. Last 10 epochs of a seizure recording are PREICTAL."""
    rng = np.random.RandomState(1)
    fold_of = {"R0": 0, "R1": 1, "R2": 2, "R3": 0, "R4": 1}
    parts = []
    for i, (rid, f) in enumerate(fold_of.items()):
        n = 60
        y = np.zeros(n, int)
        if rid in ("R0", "R1", "R2") and f not in no_pre_folds:
            y[-10:] = 1
        d = pd.DataFrame({"patient_id": "chb97", "recording_id": rid, "epoch_idx": np.arange(n),
                          "t_start_sec": np.arange(n) * 30.0, "unit_id": f"U{rid}", "fold": f, "rec_order": i,
                          "target_seizure_id": np.where(y == 1, f"{rid}_s", None)})
        for h in tp.HORIZONS:
            d[f"label_h{h}"] = np.where(y == 1, "PREICTAL", "INTERICTAL")
        d.loc[:2, f"label_h{H}"] = None                     # a few unlabeled epochs (excluded)
        cols = tp.feature_columns("AVG") + tp.feature_columns("CW")
        F = pd.DataFrame(rng.randn(n, len(cols)) + 1.5 * y[:, None] + 3.0, columns=cols)
        parts.append(pd.concat([d, F], axis=1))
    return pd.concat(parts, ignore_index=True).sort_values(["rec_order", "epoch_idx"]).reset_index(drop=True)


def masks(ep, k, H=5):
    labeled = ep[f"label_h{H}"].notna().to_numpy()
    y = (ep[f"label_h{H}"] == "PREICTAL").astype(int).to_numpy()
    return labeled & (ep["fold"] != k).to_numpy(), labeled & (ep["fold"] == k).to_numpy(), y


def test_early_stopping_rules():
    def run(curve, patience=3):
        es = rte.EarlyStopping(patience, 1e-4)
        for e, v in enumerate(curve, 1):
            if es.step(e, v):
                return es.best_epoch, e
        return es.best_epoch, None
    assert run([5, 4, 3, 3.5, 3.6, 3.7]) == (3, 6)                 # best 3, stops 3 epochs later
    assert run([5, 4, 3, 2, 1]) == (5, None)                       # keeps improving: no stop
    assert run([1, 2, 3, 4]) == (1, 4)                             # epoch 1 is reported, not hidden
    assert run([3, 3.00005, 3.00001, 2.99995]) == (1, 4)           # changes < min_delta do not count
    assert run([3, 2.5, 2.6, 2.4, 2.7, 2.8, 2.9]) == (4, 7)        # patience resets on improvement


def test_inner_splits_no_leakage():
    ep = synth_ep()
    units, rec = ep["unit_id"].to_numpy(), ep["recording_id"].to_numpy()
    for k in range(3):
        tr, te, y = masks(ep, k)
        usable, warns, n_groups = rte.inner_splits(ep, tr, y)
        assert n_groups == 2 and len(usable) == 2, (k, warns)
        for j, itr, va in usable:
            assert j != k
            assert not (va & te).any() and not (itr & te).any()                   # outer TEST untouched
            assert not (itr & va).any() and ((itr | va) == tr).all()               # partition of outer TRAIN
            assert not set(rec[itr]) & set(rec[va]) and not set(units[itr]) & set(units[va])
            assert (ep.loc[va, "fold"] == j).all()                                 # validation = one outer fold
            assert ep.loc[va & (y == 1), "unit_id"].nunique() == 1                 # exactly one seizure group


def test_inner_split_skips_group_without_class():
    ep = synth_ep(no_pre_folds=(2,))           # seizure group of fold 2 has no PREICTAL at this horizon
    tr, te, y = masks(ep, 0)
    usable, warns, n_groups = rte.inner_splits(ep, tr, y)
    assert n_groups == 1 and usable == [] and len(warns) == 2, warns   # no fabricated validation set


def test_scaling_train_only():
    rng = np.random.RandomState(0)
    X = rng.randn(50, 4) * 3 + 7
    m = np.zeros(50, bool); m[:20] = True
    Xs, sc = rte.scale_train_only(X, m)
    assert sc.n_samples_seen_ == 20
    assert np.allclose(sc.mean_, X[m].mean(0)) and np.allclose(Xs[m].mean(0), 0, atol=1e-5)
    assert not np.allclose(sc.mean_, X.mean(0))


def _tcn_fold(rep, k=0, ep=None):
    ep = synth_ep() if ep is None else ep
    rte.TCN_LOG.clear()
    with SmallBudget():
        res, why = rte.run_fold(ep, k, 5, rep, "ALL", ["LR", "TCN"], tp.feature_columns(rep))
    assert why == "", why
    return ep, res, rte.TCN_LOG[-1]


def test_tcn_fold_avg_and_cw():
    for rep in ("AVG", "CW"):
        ep, res, r = _tcn_fold(rep)
        tr, te, y = masks(ep, 0)
        lr, tcn = res
        # same outer TEST epochs as LR, exactly the labeled epochs of fold 0
        key = ["recording_id", "epoch_idx"]
        assert lr[key].equals(tcn[key]) and len(tcn) == te.sum() and (tcn["fold"] == 0).all()
        assert np.isfinite(tcn["y_prob"]).all() and set(tcn["y_pred"]) <= {0, 1}
        assert r["n_outer_train"] == tr.sum() and r["n_outer_test"] == te.sum()
        for f in r["inner_folds"]:
            va = tr & (ep["fold"] == f["val_outer_fold"]).to_numpy()
            itr = tr & ~va
            assert f["n_inner_train"] + f["n_val"] == tr.sum()
            assert f["scaler_n_samples"] == itr.sum() == f["n_inner_train"]          # inner scaler: inner TRAIN only
            assert np.isclose(f["pos_weight"], (itr.sum() - y[itr].sum()) / y[itr].sum())  # inner class weights
            assert len(f["train_loss"]) == len(f["val_loss"]) == len(r["mean_val_loss"])
            assert f["val_outer_fold"] != 0
        assert np.isclose(r["final_pos_weight"], (tr.sum() - y[tr].sum()) / y[tr].sum())
        # best epoch = argmin of the mean inner validation curve; stop rule consistent with patience
        mc = r["mean_val_loss"]
        assert r["best_epoch"] == int(np.argmin(mc)) + 1
        assert np.allclose(mc, np.mean([f["val_loss"] for f in r["inner_folds"]], axis=0))
        assert r["stop_epoch"] == len(mc)
        assert r["stop_epoch"] == 6 or r["stop_epoch"] - r["best_epoch"] == 2
        # final model: fresh, ALL outer TRAIN, selected number of epochs
        assert r["final_n_train"] == tr.sum() and r["final_epochs"] == r["best_epoch"]
        assert len(r["final_train_loss"]) == r["final_epochs"]
        assert r["selected_epoch_is_1"] == (r["best_epoch"] == 1)
        assert any("only 2 seizure groups" in w for w in r["warnings"])


def test_final_retraining_uses_full_outer_train():
    calls = []
    orig = rte.train_tcn

    def spy(Xtr, ytr, Xva, yva, n_feat, seed, n_epochs=3):
        calls.append({"n": len(Xtr), "pos": int(np.sum(ytr)), "val": Xva, "n_epochs": n_epochs, "seed": seed})
        return orig(Xtr, ytr, Xva, yva, n_feat, seed, n_epochs=n_epochs)
    rte.train_tcn = spy
    try:
        ep, res, r = _tcn_fold("AVG", k=1)
    finally:
        rte.train_tcn = orig
    tr, te, y = masks(ep, 1)
    assert len(calls) == 1                                   # exactly one final training per outer fold
    c = calls[0]
    assert c["n"] == tr.sum() and c["pos"] == y[tr].sum() and c["val"] is None
    assert c["n_epochs"] == r["best_epoch"] and c["seed"] == rte.SEED + 1


def test_deterministic():
    _, a, ra = _tcn_fold("AVG")
    _, b, rb = _tcn_fold("AVG")
    assert np.array_equal(a[1]["y_prob"].to_numpy(), b[1]["y_prob"].to_numpy())
    assert ra["mean_val_loss"] == rb["mean_val_loss"] and ra["best_epoch"] == rb["best_epoch"]


def test_fallback_when_no_usable_inner_fold():
    ep = synth_ep(no_pre_folds=(2,))
    _, res, r = _tcn_fold("AVG", k=0, ep=ep)
    assert r["n_inner_folds_used"] == 0 and r["best_epoch"] is None
    assert r["final_epochs"] == 3 and r["selection"].startswith("fallback")              # SmallBudget fallback
    assert any("no usable inner fold" in w for w in r["warnings"])


def test_lr_rf_unchanged_vs_saved_smoke_predictions():
    f = PRELIM / "predictions" / "smoke__chb06__AVG__ALL__LR-RF-TCN.parquet"
    c = PRELIM / "cache" / "chb06_epochs.parquet"
    if not (f.exists() and c.exists()):
        print("  (skipped: preliminary LOSO outputs not found)"); return
    old = pd.read_parquet(f)
    ep = pd.read_parquet(c).sort_values(["rec_order", "epoch_idx"]).reset_index(drop=True)
    for H, k in [(5, 0), (30, 3)]:
        res, why = rte.run_fold(ep, k, H, "AVG", "ALL", ["LR", "RF"], tp.feature_columns("AVG"))
        for p in res:
            m = p["model"].iloc[0]
            o = old[(old.model == m) & (old.horizon_min == H) & (old.fold == k)]
            mg = p.merge(o, on=["recording_id", "epoch_idx"], suffixes=("", "_old"))
            assert len(mg) == len(p) == len(o), (m, H, k)
            assert (mg.y_true == mg.y_true_old).all()
            # LR: bit-identical. RF: predict_proba sums tree votes in parallel threads, so the summation
            # order (and the last bit) varies run to run (~2e-16, also between two runs of the same code).
            tol = 0.0 if m == "LR" else 1e-12
            assert np.abs(mg.y_prob - mg.y_prob_old).max() <= tol, (m, H, k)
            assert (mg.y_pred == mg.y_pred_old).all(), (m, H, k)


def test_outer_folds_identical_to_saved_prepare():
    files = sorted((PRELIM / "cache").glob("chb*_epochs.parquet"))
    if not files:
        print("  (skipped: preliminary LOSO cache not found)"); return
    for fp in files:
        ep = pd.read_parquet(fp)
        unit_of = ep.groupby("recording_id")["unit_id"].first()
        ut, K = tp.assign_folds(ep, unit_of)
        if (ep["fold"] < 0).all():
            continue                                         # excluded patient (no folds saved)
        new = ep["unit_id"].map(ut.set_index("unit_id")["fold"])
        assert K == ep["fold"].max() + 1 and (new.to_numpy() == ep["fold"].to_numpy()).all(), fp.name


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
