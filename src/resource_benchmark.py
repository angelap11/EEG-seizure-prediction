"""
Computational-resource measurements and channel-count ablation (extension requested by
the supervisor). Reads the existing cache / predictions of outputs/final_thesis_experiments
and writes ONLY to outputs/final_thesis_experiments/resource_and_channel_analysis/.
Existing code is reused unchanged: models are trained by run_thesis_experiments.run_fold
(the fitted objects are captured), features by chbmit_pipeline.compute_features.

Stages (run in order):
  train     refit fold BENCH_FOLD of every included patient / horizon / representation /
            group with run_fold, capture + save the models, record training time, and check
            that the refitted models reproduce the stored main predictions.
  infer     one fresh single-threaded process per saved model: model-loading time, per-window
            inference latency (warm-up + repeats), batch throughput, memory, model size.
  features  per-window feature-extraction time for 18/12/6/3/1 channels x ALL/TIME/SPEC,
            EDF loading and filtering time per recording, tracemalloc peaks. Features are
            checked against the stored checkpoint features.
  ablation  LR/RF (and optionally TCN) on channel-wise features of nested channel subsets,
            every fold, every horizon, identical labels/folds/test epochs.
  report    tables, figures, resource_report.md.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import chbmit_pipeline as cp
import run_thesis_experiments as rtx
import thesis_pipeline as tp

OUT2 = rtx.HISTORICAL_KFOLD_OUT / "resource_and_channel_analysis"
MODELS_DIR = OUT2 / "models"
BENCH_FOLD = 0
N_WARMUP, N_WINDOWS, N_REPEATS = 10, 100, 10
FEAT_WINDOWS_PER_REC, FEAT_REPEATS = 60, 3
SINGLE_THREAD_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                     "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}

# Nested channel subsets, fixed a priori from montage anatomy (no data used):
# midline first (hemisphere-neutral), then bilateral temporal, frontotemporal,
# central/parasagittal and occipital pairs, frontopolar last. Each level adds
# left/right homologous pairs, so every subset with >1 channel is hemispherically balanced.
CHANNEL_SUBSETS = {
    1: ["CZ_PZ"],
    3: ["CZ_PZ", "T7_P7", "T8_P8"],
    6: ["CZ_PZ", "T7_P7", "T8_P8", "FZ_CZ", "F7_T7", "F8_T8"],
    12: ["CZ_PZ", "T7_P7", "T8_P8", "FZ_CZ", "F7_T7", "F8_T8",
         "C3_P3", "C4_P4", "P7_O1", "P8_O2", "F3_C3", "F4_C4"],
    18: list(tp.CHANNELS),
}
for _k, _s in CHANNEL_SUBSETS.items():
    assert len(_s) == len(set(_s)) == _k and set(_s) <= set(tp.CHANNELS)
for _a, _b in zip([1, 3, 6, 12], [3, 6, 12, 18]):
    assert set(CHANNEL_SUBSETS[_a]) < set(CHANNEL_SUBSETS[_b])


def cw_columns(channels, group="ALL"):
    return [f"{f}__{ch}" for ch in channels for f in tp.FEATURE_GROUPS[group]]


def cols_for(rep, group):
    """AVG / CW = main representations; CW<k> = channel-wise features of CHANNEL_SUBSETS[k]."""
    if rep in ("AVG", "CW"):
        return tp.feature_columns(rep, group)
    return cw_columns(CHANNEL_SUBSETS[int(rep[2:])], group)


def log(msg):
    OUT2.mkdir(parents=True, exist_ok=True)
    line = f"- [{rtx.now()}] {msg}"
    print(line, flush=True)
    with open(OUT2 / "run_log.md", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def included_patients():
    ds = pd.read_csv(rtx.HISTORICAL_KFOLD_OUT / "dataset_summary.csv")
    return ds.loc[ds["status"] == "included", "patient_id"].tolist()


def load_cache(pid):
    return (pd.read_parquet((rtx.HISTORICAL_KFOLD_OUT / "cache") / f"{pid}_epochs.parquet")
            .sort_values(["rec_order", "epoch_idx"]).reset_index(drop=True))


# ---------------------------------------------------------------------------
# TCN module with the architecture of run_thesis_experiments.train_tcn (that class is
# local to the function and cannot be unpickled). Equivalence is asserted numerically
# on every saved model (identical outputs).
# ---------------------------------------------------------------------------
def tcn_module(n_features, hidden=rtx.TCN_HIDDEN, kernel=rtx.TCN_KERNEL):
    import torch
    from torch import nn

    class CausalConv1d(nn.Module):
        def __init__(self, cin, cout, k, d):
            super().__init__()
            self.pad = (k - 1) * d
            self.conv = nn.Conv1d(cin, cout, k, dilation=d)

        def forward(self, x):
            return self.conv(nn.functional.pad(x, (self.pad, 0)))

    class TinyTCNBinary(nn.Module):
        def __init__(self):
            super().__init__()
            self.block1 = CausalConv1d(n_features, hidden, kernel, 1)
            self.block2 = CausalConv1d(hidden, hidden, kernel, 2)
            self.block3 = CausalConv1d(hidden, hidden, kernel, 4)
            self.relu = nn.ReLU()
            self.classifier = nn.Linear(hidden, 1)

        def forward(self, x):
            x = x.transpose(1, 2)
            x = self.relu(self.block1(x)); x = self.relu(self.block2(x)); x = self.relu(self.block3(x))
            return self.classifier(x[:, :, -1]).squeeze(-1)

    return TinyTCNBinary()


# ---------------------------------------------------------------------------
# Stage: train (refit fold BENCH_FOLD with the unchanged run_fold, capture models)
# ---------------------------------------------------------------------------
def fit_capture(ep, k, H, rep, group, models, cols):
    """Call rtx.run_fold unchanged; capture fitted estimators and wall-clock fit time."""
    from time import perf_counter
    cap = {"models": {}, "fit_sec": {}}
    orig_make, orig_train = rtx.make_model, rtx.train_tcn

    def make_cap(name):
        clf = orig_make(name)
        f = clf.fit

        def timed_fit(X, y):
            t0 = perf_counter(); r = f(X, y); cap["fit_sec"][name] = perf_counter() - t0
            return r
        clf.fit = timed_fit
        cap["models"][name] = clf
        return clf

    def train_cap(*a, **kw):
        t0 = perf_counter(); res = orig_train(*a, **kw); cap["fit_sec"]["TCN"] = perf_counter() - t0
        cap["models"]["TCN"] = res[0]
        return res

    rtx.make_model, rtx.train_tcn = make_cap, train_cap
    try:
        preds, why = rtx.run_fold(ep, k, H, rep, group, models, cols)
    finally:
        rtx.make_model, rtx.train_tcn = orig_make, orig_train
    for clf in cap["models"].values():
        clf.__dict__.pop("fit", None)
    return preds, why, cap


def stage_train(patients, subsets=None, horizons=tp.HORIZONS):
    """subsets=None: main configurations (AVG/CW x ALL/TIME/SPEC, LR/RF/TCN), checked against
    predictions/main__*. subsets=[12, 6, ...]: CW<k> x ALL with LR/RF, checked against the
    channel-ablation predictions."""
    import torch
    from sklearn.preprocessing import StandardScaler
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rows, repro = [], []
    if subsets is None:
        configs = [(rep, g, ["LR", "RF"] + (["TCN"] if g == "ALL" else []), "main")
                   for rep in ("AVG", "CW") for g in ("ALL", "TIME", "SPEC")]
    else:
        configs = [(f"CW{k}", "ALL", ["LR", "RF"], "ablation") for k in subsets]
    for pid in patients:
        ep = load_cache(pid)
        for rep, group, ms, src in configs:
            cols = cols_for(rep, group)
            sdir = rtx.HISTORICAL_KFOLD_OUT / "predictions" if src == "main" else OUT2 / "predictions_channel_ablation"
            stored = pd.read_parquet(sdir / f"{src}__{pid}__{rep}__{group}__{'-'.join(ms)}.parquet")
            for H in horizons:
                preds, why, cap = fit_capture(ep, BENCH_FOLD, H, rep, group, ms, cols)
                if why:
                    log(f"train {pid} {rep} {group} H={H}: NOT FITTED ({why})")
                    rows.append({"patient_id": pid, "representation": rep, "feature_group": group,
                                 "horizon_min": H, "model": "-".join(ms), "status": why})
                    continue
                lab = f"label_h{H}"
                tr = (ep[lab].notna() & (ep["fold"] != BENCH_FOLD)).to_numpy()
                scaler = StandardScaler().fit(ep.loc[tr, cols].to_numpy(np.float64))   # identical to run_fold
                for p in preds:
                    m = p["model"].iloc[0]
                    s = stored[(stored.model == m) & (stored.horizon_min == H) & (stored.fold == BENCH_FOLD)]
                    j = p.merge(s, on=["recording_id", "epoch_idx"], suffixes=("", "_stored"))
                    diff = float(np.max(np.abs(j["y_prob"] - j["y_prob_stored"]))) if len(j) else np.nan
                    repro.append({"patient_id": pid, "representation": rep, "feature_group": group,
                                  "horizon_min": H, "model": m, "n_test": len(p), "n_matched": len(j),
                                  "max_abs_prob_diff": diff,
                                  "same_predictions": bool(len(j) == len(p) == len(s) and diff <= 1e-6)})
                    name = f"{pid}__{rep}__{group}__H{H}__{m}"
                    mdl = cap["models"][m]
                    if m == "TCN":
                        path = MODELS_DIR / f"{name}.pt"
                        torch.save(mdl.state_dict(), path)
                        chk = tcn_module(len(cols)); chk.load_state_dict(torch.load(path)); chk.eval()
                        x = torch.randn(64, rtx.TCN_SEQ_LEN, len(cols))
                        with torch.no_grad():
                            assert torch.equal(chk(x), mdl(x)), "TCN re-instantiation differs"
                        size, extra = path.stat().st_size, {"n_params": int(sum(v.numel() for v in mdl.parameters()))}
                    else:
                        path = MODELS_DIR / f"{name}.pkl"
                        path.write_bytes(pickle.dumps(mdl, protocol=pickle.HIGHEST_PROTOCOL))
                        size = path.stat().st_size
                        extra = ({"n_params": int(mdl.coef_.size + mdl.intercept_.size)} if m == "LR" else
                                 {"n_nodes_total": int(sum(t.tree_.node_count for t in mdl.estimators_)),
                                  "max_depth": int(max(t.tree_.max_depth for t in mdl.estimators_))})
                    (MODELS_DIR / f"{name}.scaler.pkl").write_bytes(pickle.dumps(scaler, protocol=pickle.HIGHEST_PROTOCOL))
                    rows.append({"patient_id": pid, "representation": rep, "feature_group": group, "horizon_min": H,
                                 "model": m, "status": "ok", "n_features": len(cols), "n_train": int(tr.sum()),
                                 "train_sec": cap["fit_sec"][m], "model_file": path.name, "model_bytes": size,
                                 "n_test_epochs_fold": len(p), **extra})
            log(f"train {pid} {rep} {group}: done")
        del ep
    sfx = "" if subsets is None else "_channel_subsets"
    pd.DataFrame(rows).to_csv(OUT2 / f"trained_models{sfx}.csv", index=False)
    pd.DataFrame(repro).to_csv(OUT2 / f"reproduction_check{sfx}.csv", index=False)
    r = pd.DataFrame(repro)
    log(f"train finished: {len(r)} models; reproduce stored predictions: {int(r.same_predictions.sum())}/{len(r)}")


# ---------------------------------------------------------------------------
# Stage: infer (fresh single-threaded subprocess per model)
# ---------------------------------------------------------------------------
def mem_now():
    import psutil
    mi = psutil.Process().memory_info()
    peak = getattr(mi, "peak_wset", None)
    if peak is None:                                   # non-Windows fallback
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return mi.rss / 2**20, peak / 2**20


def inference_stream(pid, rep, group):
    """Raw (unscaled) feature rows of one contiguous TEST recording of fold BENCH_FOLD,
    in time order: N_WARMUP + N_WINDOWS + TCN_SEQ_LEN - 1 consecutive windows (10+100+9 = 119)."""
    ep = load_cache(pid)
    cols = cols_for(rep, group)
    need = N_WARMUP + N_WINDOWS + rtx.TCN_SEQ_LEN - 1
    te = ep[ep["fold"] == BENCH_FOLD]
    sizes = te.groupby("recording_id").size()
    rid = sizes.idxmax()                              # longest test recording (1-h files: 120 windows)
    g = te[te["recording_id"] == rid].sort_values("epoch_idx")
    X = g[cols].to_numpy(np.float64)
    if len(X) < need:                                 # repeat the stream; compute cost is content-independent
        X = np.resize(X, (need, X.shape[1]))
    return X[:need], rid


def infer_worker(name):
    """Runs inside a fresh process with single-thread env. Prints one JSON line."""
    from time import perf_counter_ns
    r0 = mem_now()
    pid, rep, group, Htag, m = name.split("__")
    is_tcn = m == "TCN"
    if is_tcn:
        import torch
        torch.set_num_threads(1)
    X, rid = inference_stream(pid, rep, group)
    t0 = perf_counter_ns()                            # library imports: timed separately, NOT model loading
    import sklearn.preprocessing, sklearn.linear_model, sklearn.ensemble  # noqa: F401
    import_ms = (perf_counter_ns() - t0) / 1e6
    r_import = mem_now()
    t0 = perf_counter_ns()
    scaler = pickle.loads((MODELS_DIR / f"{name}.scaler.pkl").read_bytes())
    if is_tcn:
        model = tcn_module(X.shape[1])
        model.load_state_dict(torch.load(MODELS_DIR / f"{name}.pt"))
        model.eval()
    else:
        model = pickle.loads((MODELS_DIR / f"{name}.pkl").read_bytes())
        if m == "RF":
            model.n_jobs = 1                         # single-threaded latency; predictions unchanged
    load_ms = (perf_counter_ns() - t0) / 1e6
    r_load = mem_now()
    L = rtx.TCN_SEQ_LEN

    def prep(row):                                    # identical post-processing to run_fold
        z = scaler.transform(row[None, :])
        return np.clip(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), -50, 50)

    if is_tcn:
        from collections import deque
        buf = deque((prep(X[i])[0] for i in range(L - 1)), maxlen=L)

        def step(row):
            buf.append(prep(row)[0])
            with torch.no_grad():
                logit = model(torch.from_numpy(np.asarray(buf, np.float32)[None]))
            return float(1.0 / (1.0 + np.exp(-logit.item())))
        start = L - 1
    else:
        def step(row):
            return float(model.predict_proba(prep(row))[0, 1])
        start = 0
    stream = X[start:]
    for i in range(N_WARMUP):
        step(stream[i])
    lat = np.empty((N_REPEATS, N_WINDOWS))
    for r in range(N_REPEATS):
        if is_tcn:                                    # restart the buffer from the same history each repeat
            buf.clear(); buf.extend(prep(X[i])[0] for i in range(N_WARMUP, N_WARMUP + L - 1))
        for i in range(N_WINDOWS):
            row = stream[N_WARMUP + i]
            t = perf_counter_ns(); step(row); lat[r, i] = (perf_counter_ns() - t) / 1e3   # microseconds
    r_inf = mem_now()
    # batch throughput (secondary): all N_WINDOWS at once
    Z = np.clip(np.nan_to_num(scaler.transform(stream[N_WARMUP:N_WARMUP + N_WINDOWS]), nan=0, posinf=0, neginf=0), -50, 50)
    bt = []
    for _ in range(N_REPEATS):
        t = perf_counter_ns()
        if is_tcn:
            Zall = np.clip(np.nan_to_num(scaler.transform(X), nan=0, posinf=0, neginf=0), -50, 50).astype(np.float32)
            seq = np.stack([Zall[i - L + 1:i + 1] for i in range(N_WARMUP + L - 1, N_WARMUP + L - 1 + N_WINDOWS)])
            with torch.no_grad():
                model(torch.from_numpy(seq))
        else:
            model.predict_proba(Z)
        bt.append((perf_counter_ns() - t) / 1e3 / N_WINDOWS)
    # tracemalloc peak of one inference call (Python/NumPy allocations; PyTorch tensors are NOT traced)
    import tracemalloc
    tracemalloc.start(); tracemalloc.reset_peak()
    step(stream[N_WARMUP])
    tm_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    per_rep = lat.mean(axis=1)
    out = {"name": name, "patient_id": pid, "representation": rep, "feature_group": group,
           "horizon_min": int(Htag[1:]), "model": m, "stream_recording": rid, "n_features": X.shape[1],
           "import_ms": import_ms, "load_ms": load_ms, "n_timed_calls": int(lat.size),
           "latency_us_mean": float(lat.mean()), "latency_us_median": float(np.median(lat)),
           "latency_us_sd": float(lat.std(ddof=1)), "latency_us_p95": float(np.percentile(lat, 95)),
           "latency_us_min": float(lat.min()), "latency_us_sd_between_repeats": float(per_rep.std(ddof=1)),
           "batch_us_per_window_median": float(np.median(bt)),
           "tracemalloc_peak_kb_one_call": tm_peak / 1024,
           "rss_mb_start": r0[0], "rss_mb_after_imports_data": r_import[0], "rss_mb_after_load": r_load[0],
           "rss_mb_after_inference": r_inf[0], "peak_ws_mb_after_load": r_load[1], "peak_ws_mb_after_inference": r_inf[1],
           "model_load_rss_delta_mb": r_load[0] - r_import[0],
           "inference_peak_increase_mb": max(0.0, r_inf[1] - r_load[1])}
    print("RESULT " + json.dumps(out), flush=True)


def run_subprocess(args):
    env = dict(os.environ, **SINGLE_THREAD_ENV)
    res = subprocess.run([sys.executable, __file__] + args, env=env, capture_output=True, text=True,
                         cwd=str(tp.PROJECT_ROOT))
    for line in res.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:]), ""
    return None, (res.stderr or res.stdout)[-2000:]


def stage_infer(patients, horizons):
    tm = pd.concat([pd.read_csv(f) for f in (OUT2 / "trained_models.csv", OUT2 / "trained_models_channel_subsets.csv")
                    if f.exists()], ignore_index=True)
    tm = tm[(tm.status == "ok") & tm.patient_id.isin(patients) & tm.horizon_min.isin(horizons)]
    rows, fails = [], []
    for _, r in tm.iterrows():
        name = f"{r.patient_id}__{r.representation}__{r.feature_group}__H{r.horizon_min}__{r.model}"
        res, err = run_subprocess(["_infer", name])
        if res is None:
            fails.append({"name": name, "error": err}); log(f"infer FAILED {name}: {err[-300:]}")
            continue
        rows.append(res)
        log(f"infer {name}: median {res['latency_us_median']:.0f} us, load {res['load_ms']:.1f} ms")
    f = OUT2 / "inference_latency_raw.csv"
    if rows:
        pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
    if fails:
        pd.DataFrame(fails).to_csv(OUT2 / "inference_failures.csv", mode="a", index=False,
                                   header=not (OUT2 / "inference_failures.csv").exists())
    log(f"infer finished: {len(rows)} ok, {len(fails)} failed")


# ---------------------------------------------------------------------------
# Stage: features
# ---------------------------------------------------------------------------
def time_features(epochs):
    """TIME group only (std, var, rms): same formulas as cp.compute_features."""
    E, C, N = epochs.shape
    cw = np.stack([np.std(epochs, axis=-1), np.var(epochs, axis=-1), np.sqrt(np.mean(epochs ** 2, axis=-1))], axis=-1)
    flat = epochs.reshape(E, C * N)
    avg = np.stack([np.std(flat, axis=1), np.var(flat, axis=1), np.sqrt(np.mean(flat ** 2, axis=1))], axis=-1)
    return cw, avg


def spec_features(epochs, sfreq):
    """SPEC group only (11 spectral features): same formulas as cp.compute_features."""
    from scipy.signal import welch
    E, C, N = epochs.shape
    freqs, psd = welch(epochs, fs=sfreq, nperseg=min(N, int(2 * sfreq)), axis=-1)
    bp = {}
    for name, (lo, hi) in cp.BANDS.items():
        m = (freqs >= lo) & (freqs <= hi)
        bp[name] = np.trapezoid(psd[..., m], freqs[m], axis=-1)
    m = (freqs >= cp.ENTROPY_BAND[0]) & (freqs <= cp.ENTROPY_BAND[1])
    pb = np.maximum(psd[..., m], cp.EPS)
    p = pb / pb.sum(axis=-1, keepdims=True)
    ent = -np.sum(p * np.log(p), axis=-1) / np.log(p.shape[-1])

    def derived(d, t, a, b):
        tot = d + t + a + b + cp.EPS
        return d / tot, t / tot, a / tot, b / tot, t / (a + cp.EPS), d / (b + cp.EPS)
    d, t, a, b = bp["delta"], bp["theta"], bp["alpha"], bp["beta"]
    cw = np.stack([d, t, a, b, *derived(d, t, a, b), ent], axis=-1)
    dm, tm_, am, bm = d.mean(1), t.mean(1), a.mean(1), b.mean(1)
    avg = np.stack([dm, tm_, am, bm, *derived(dm, tm_, am, bm), ent.mean(1)], axis=-1)
    return cw, avg


FEATURE_FUNCS = {"ALL": lambda e, s: cp.compute_features(e, s), "TIME": lambda e, s: time_features(e),
                 "SPEC": lambda e, s: spec_features(e, s)}


def sample_recordings():
    """One recording per included patient: the first loaded recording (rec_order) whose
    checkpoint exists. Deterministic, independent of labels and results."""
    index = cp.load_corpus_index(cp.META_DIR)
    out = []
    for pid in included_patients():
        rt = cp.patient_recording_table(index, pid)
        ep = pd.read_parquet((rtx.HISTORICAL_KFOLD_OUT / "cache") / f"{pid}_epochs.parquet", columns=["recording_id"])
        loaded = set(ep["recording_id"])
        r = rt[rt["recording_id"].isin(loaded)].iloc[0]
        out.append((pid, r["recording_id"], r["edf_name"]))
    return out


def features_worker(pid, rid, edf_path):
    """Fresh single-threaded process: load + filter one EDF per channel subset, then time
    per-window feature extraction for each subset and group."""
    import tracemalloc
    from time import perf_counter
    import mne
    rows = []
    ckpt = pd.read_parquet(cp.checkpoint_paths(tp.CKPT_DIR, pid, rid)[0])
    runtime = list(mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR").ch_names)
    # warm-up: the first filter call of a process carries one-time setup cost (~14-30 ms per
    # window amortised, measured); it must not be attributed to the first timed channel subset
    w = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    w.pick([runtime[0]]); w.load_data(verbose="ERROR")
    w.filter(l_freq=cp.FILTER_LOW_HZ, h_freq=cp.FILTER_HIGH_HZ, verbose="ERROR")
    del w
    raw_names = {ch: ch.replace("_", "-") for ch in tp.CHANNELS}
    for k, subset in CHANNEL_SUBSETS.items():
        cmap = cp.resolve_runtime_channels(runtime, [raw_names[c] for c in subset])
        picks = list(cmap.values())
        t0 = perf_counter()
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
        raw.pick(picks); raw.load_data(verbose="ERROR")
        t_load = perf_counter() - t0
        tracemalloc.start(); tracemalloc.reset_peak()
        t0 = perf_counter()
        raw.filter(l_freq=cp.FILTER_LOW_HZ, h_freq=cp.FILTER_HIGH_HZ, verbose="ERROR")
        t_filt = perf_counter() - t0
        filt_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        data = raw.get_data(picks=picks)
        sf = float(raw.info["sfreq"]); win = int(round(cp.EPOCH_SEC * sf)); E = data.shape[1] // win
        view = data[:, :E * win].reshape(len(picks), E, win).transpose(1, 0, 2)
        # validation: per-window features equal the stored checkpoint features
        cw, av = cp.compute_features(np.ascontiguousarray(view[:5]), sf)
        ref = ckpt.loc[:4, cw_columns(subset)].to_numpy().reshape(5, k, 14)
        val_err = float(np.max(np.abs(cw - ref) / (np.abs(ref) + 1e-30)))
        if k == 18:
            ref_avg = ckpt.loc[:4, [f"avg__{f}" for f in cp.FEATURES]].to_numpy()
            val_err = max(val_err, float(np.max(np.abs(av - ref_avg) / (np.abs(ref_avg) + 1e-30))))
        for g in ("TIME", "SPEC"):                    # group-only functions reproduce compute_features
            cwg, avg_ = FEATURE_FUNCS[g](np.ascontiguousarray(view[:5]), sf)
            idx = [cp.FEATURES.index(f) for f in tp.FEATURE_GROUPS[g]]
            assert np.allclose(cwg, cw[..., idx], rtol=1e-12, atol=0) and np.allclose(avg_, av[:, idx], rtol=1e-12, atol=0)
        nwin = min(FEAT_WINDOWS_PER_REC, E)
        for g, fn in FEATURE_FUNCS.items():
            for i in range(10):                       # warm-up
                fn(np.ascontiguousarray(view[i:i + 1]), sf)
            lat = np.empty((FEAT_REPEATS, nwin))
            for r in range(FEAT_REPEATS):
                for i in range(nwin):
                    w = np.ascontiguousarray(view[i:i + 1])     # one 30-s window (1, k, 7680)
                    t = perf_counter(); fn(w, sf); lat[r, i] = (perf_counter() - t) * 1e3
            tracemalloc.start(); tracemalloc.reset_peak()
            fn(np.ascontiguousarray(view[0:1]), sf)
            fpeak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            rows.append({"patient_id": pid, "recording_id": rid, "n_channels": k, "feature_group": g,
                         "n_features_cw": k * len(tp.FEATURE_GROUPS[g]), "n_features_avg": len(tp.FEATURE_GROUPS[g]),
                         "n_windows_recording": E, "n_timed_calls": int(lat.size),
                         "feat_ms_mean": float(lat.mean()), "feat_ms_median": float(np.median(lat)),
                         "feat_ms_sd": float(lat.std(ddof=1)), "feat_ms_p95": float(np.percentile(lat, 95)),
                         "feat_ms_sd_between_repeats": float(lat.mean(axis=1).std(ddof=1)),
                         "feat_tracemalloc_peak_kb": fpeak / 1024,
                         "edf_load_s_recording": t_load, "filter_s_recording": t_filt,
                         "edf_load_ms_per_window": t_load / E * 1e3, "filter_ms_per_window": t_filt / E * 1e3,
                         "filter_tracemalloc_peak_mb": filt_peak / 2**20, "validation_max_rel_err": val_err})
        del raw, data, view
    print("RESULT " + json.dumps(rows), flush=True)


def stage_features():
    import shutil
    import tempfile
    src = Path(os.environ.get("CHBMIT_EDF_DIR", str(cp.EDF_DIR)))
    tmp = Path(tempfile.mkdtemp(prefix="eeg_bench_"))     # local disk copy: load time not dominated by the WSL share
    rows = []
    try:
        for pid, rid, edf in sample_recordings():
            local = tmp / edf
            shutil.copy2(src / edf, local)
            res, err = run_subprocess(["_features", pid, rid, str(local)])
            if res is None:
                log(f"features FAILED {pid} {rid}: {err[-500:]}")
                continue
            rows += res
            log(f"features {pid} {rid}: ok (validation max rel err {max(r['validation_max_rel_err'] for r in res):.1e})")
            local.unlink()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    pd.DataFrame(rows).to_csv(OUT2 / "feature_extraction_raw.csv", index=False)
    log(f"features finished: {len(rows)} rows")


# ---------------------------------------------------------------------------
# Stage: ablation (channel-wise subsets; identical folds/labels/test epochs)
# ---------------------------------------------------------------------------
def stage_ablation(patients, models, subsets):
    pdir = OUT2 / "predictions_channel_ablation"
    pdir.mkdir(parents=True, exist_ok=True)
    fails = []
    for pid in patients:
        ep = load_cache(pid)
        K = int(ep["fold"].max()) + 1
        for k in subsets:
            f_out = pdir / f"ablation__{pid}__CW{k}__ALL__{'-'.join(models)}.parquet"
            if f_out.exists():
                log(f"ablation skip existing {f_out.name}"); continue
            cols = cw_columns(CHANNEL_SUBSETS[k])
            parts, t0 = [], time.time()
            for H in tp.HORIZONS:
                for fold in range(K):
                    try:
                        res, why = rtx.run_fold(ep, fold, H, f"CW{k}", "ALL", models, cols)
                    except Exception as ex:
                        res, why = [], f"{type(ex).__name__}: {ex}"
                    if why:
                        fails.append({"patient_id": pid, "n_channels": k, "horizon_min": H, "fold": fold,
                                      "models": "-".join(models), "reason": why})
                        log(f"ablation FOLD NOT EVALUATED {pid} CW{k} H={H} k={fold}: {why}")
                    parts += res
            if parts:
                pd.concat(parts, ignore_index=True).to_parquet(f_out, index=False)
            log(f"ablation {pid} CW{k} {models}: {len(parts)} model-fold predictions ({time.time() - t0:.0f}s)")
    if fails:
        f = OUT2 / "ablation_failed_folds.csv"
        pd.DataFrame(fails).to_csv(f, mode="a", header=not f.exists(), index=False)


# ---------------------------------------------------------------------------
# Stage: report
# ---------------------------------------------------------------------------
def hardware_software():
    import psutil
    info = {"os": platform.platform(), "python": sys.version.split()[0], "machine": platform.machine(),
            "cpu": platform.processor(), "logical_cpus": psutil.cpu_count(), "physical_cores": psutil.cpu_count(logical=False),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1)}
    try:
        info["cpu"] = subprocess.run(["powershell", "-NoProfile", "-Command",
                                      "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True,
                                     timeout=30).stdout.strip() or info["cpu"]
    except Exception:
        pass
    for mod in ("numpy", "scipy", "sklearn", "torch", "mne", "pandas"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = "n/a"
    info["threads_for_timing"] = "1 (OMP/MKL/OpenBLAS=1, torch.set_num_threads(1), RF n_jobs=1)"
    return info


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_infer":
        infer_worker(sys.argv[2]); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "_features":
        features_worker(*sys.argv[2:5]); sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "infer", "features", "ablation", "report"])
    ap.add_argument("--patients", default=None)
    ap.add_argument("--horizons", default="5,15,30")
    ap.add_argument("--models", default="LR,RF")
    ap.add_argument("--subsets", default="18,12,6,3,1")
    ap.add_argument("--train-subsets", action="store_true", help="train stage: CW<k> channel subsets instead of main")
    a = ap.parse_args()
    pats = a.patients.split(",") if a.patients else included_patients()
    if a.stage == "train":
        stage_train(pats, [int(k) for k in a.subsets.split(",")] if a.train_subsets else None,
                    [int(h) for h in a.horizons.split(",")])
    elif a.stage == "infer":
        stage_infer(pats, [int(h) for h in a.horizons.split(",")])
    elif a.stage == "features":
        stage_features()
    elif a.stage == "ablation":
        stage_ablation(pats, a.models.split(","), [int(k) for k in a.subsets.split(",")])
    else:
        import resource_report
        resource_report.main()
