"""
DIAGNOSTIC ONLY (added 2026-11-01): TCN inner-validation loss at a finer granularity than epochs.

It does NOT change the agreed training policy in run_thesis_experiments.py; it reuses its
building blocks unchanged (inner_splits, scale_train_only, sequences, _TCNRun: same architecture,
Adam lr, batch, BCEWithLogits + pos_weight, seeds). For each outer LOSO fold and each inner LOSO
fold (outer TRAIN only) one TCN is trained for a fixed budget of DIAG_EPOCHS epochs, and the inner
VALIDATION loss (and inner-validation ROC-AUC) is recorded every DIAG_EVERY optimizer steps,
at every epoch end, and before the first step (untrained reference).
The outer TEST fold is never used: no outer-test row enters any computation here.
Training is identical with or without the extra evaluations (eval under no_grad, the model has no
dropout/batch-norm, and no random numbers are drawn), so the epoch-end points equal the
epoch-level curve of the agreed procedure (checked against an earlier smoke run if given).

  python src/tcn_step_diagnostic.py --cases chb06:AVG,chb02:CW,chb02:AVG [--cache DIR] [--compare RUN_DIR]
Output: a NEW folder outputs/internal_data/diagnostics/tcn_step_validation_<stamp>/.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import run_thesis_experiments as rte
import thesis_pipeline as tp

DIAG_EVERY = 5         # optimizer steps between validation checks (= 320 sequences at batch 64), fixed a priori
DIAG_EPOCHS = 8        # fixed budget per inner model (the agreed procedure stopped at epochs 7-11 in the smoke run)


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def trace_inner(run, Xva, yva, n_epochs=DIAG_EPOCHS, every=DIAG_EVERY):
    """Train `run` exactly like _TCNRun.train_epoch for n_epochs, evaluating along the way."""
    torch = run.torch
    Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva.astype(np.float32))
    n = len(run.Xt)
    spe = math.ceil(n / rte.TCN_BATCH)
    t_eval = 0.0
    rows = []

    def evaluate(step, epoch_float, kind, train_loss):
        nonlocal t_eval
        t0 = time.perf_counter()
        run.model.eval()
        with torch.no_grad():
            logit = run.model(Xv)
            vl = run.loss_fn(logit, yv).item()
        a = auc(yva, logit.numpy())
        run.model.train()
        t_eval += time.perf_counter() - t0
        rows.append({"step": step, "epoch_float": epoch_float, "kind": kind, "val_loss": vl, "val_auc": a,
                     "train_loss_running": train_loss})

    evaluate(0, 0.0, "init", np.nan)
    step, t_train = 0, 0.0
    for e in range(1, n_epochs + 1):
        run.model.train()
        perm = torch.randperm(n, generator=run.g)
        tot, seen = 0.0, 0
        for bi, s in enumerate(range(0, n, rte.TCN_BATCH)):
            t0 = time.perf_counter()
            b = perm[s:s + rte.TCN_BATCH]
            run.opt.zero_grad(); loss = run.loss_fn(run.model(run.Xt[b]), run.yt[b]); loss.backward(); run.opt.step()
            t_train += time.perf_counter() - t0
            step += 1
            tot += loss.item() * len(b); seen += len(b)
            end = s + rte.TCN_BATCH >= n
            if end:
                evaluate(step, float(e), "epoch_end", tot / seen)
            elif step % every == 0:
                evaluate(step, e - 1 + (bi + 1) / spe, "step", tot / seen)
    return pd.DataFrame(rows), {"steps_per_epoch": spe, "train_sec": t_train, "eval_sec": t_eval,
                                "n_evals": len(rows)}


def diagnose_fold(ep, k, H, rep):
    lab = f"label_h{H}"
    labeled = ep[lab].notna().to_numpy()
    y_all = (ep[lab] == "PREICTAL").astype(int).to_numpy()
    tr = labeled & (ep["fold"] != k).to_numpy()
    te = labeled & (ep["fold"] == k).to_numpy()
    X = ep[tp.feature_columns(rep)].to_numpy(np.float64)
    rec = ep["recording_id"].to_numpy()
    usable, warns, n_groups = rte.inner_splits(ep, tr, y_all)
    curves, meta = [], []
    for j, itr, va in usable:
        assert not (va & te).any() and not (itr & te).any()          # outer TEST never touched
        Xs_i, _ = rte.scale_train_only(X, itr)
        seed_i = rte.SEED + 1000 * (k + 1) + j                          # same seed as the agreed procedure
        run = rte._TCNRun(rte.sequences(Xs_i, rec, np.where(itr)[0]), y_all[itr], X.shape[1], seed_i)
        c, m = trace_inner(run, rte.sequences(Xs_i, rec, np.where(va)[0]), y_all[va])
        c["inner_fold"] = j
        curves.append(c)
        meta.append({"inner_fold": j, "n_inner_train": int(itr.sum()), "n_val": int(va.sum()),
                     "n_val_pre": int(y_all[va].sum()), **m})
    return curves, meta, warns, n_groups


def summarise_fold(curves, meta):
    """Compare the epoch-level selection (agreed procedure) with the step-level diagnostic."""
    C = pd.concat(curves, ignore_index=True)
    ends = C[C.kind == "epoch_end"].pivot(index="epoch_float", columns="inner_fold", values="val_loss")
    mean_ep = ends.mean(axis=1).to_numpy()
    # agreed procedure: patience on the mean epoch-end curve (budget here = DIAG_EPOCHS)
    es = rte.EarlyStopping(rte.TCN_PATIENCE, rte.TCN_MIN_DELTA)
    for e, v in enumerate(mean_ep, 1):
        if es.step(e, v):
            break
    grid = C[(C.step % DIAG_EVERY == 0)].pivot_table(index="step", columns="inner_fold", values="val_loss")
    grid = grid.dropna()                                  # common steps reached by every inner model
    grid_auc = C[(C.step % DIAG_EVERY == 0)].pivot_table(index="step", columns="inner_fold", values="val_auc").loc[grid.index]
    mean_step = grid.mean(axis=1)
    init = float(mean_step.loc[0])
    trained = mean_step.drop(index=0)
    best_step = int(trained.idxmin())
    spe = np.mean([m["steps_per_epoch"] for m in meta])
    in_ep1 = trained[trained.index <= min(m["steps_per_epoch"] for m in meta)]
    per_inner = []
    for j, g in C.groupby("inner_fold"):
        gt = g[g.step > 0]
        b = gt.loc[gt.val_loss.idxmin()]
        per_inner.append({"inner_fold": j, "own_best_step": int(b.step), "own_best_epoch_float": float(b.epoch_float),
                          "own_best_in_epoch1": bool(b.epoch_float <= 1.0),
                          "beats_init": bool(gt.val_loss.min() < g.loc[g.step == 0, "val_loss"].iloc[0]),
                          "val_auc_init": float(g.loc[g.step == 0, "val_auc"].iloc[0]),
                          "val_auc_at_own_best": float(b.val_auc), "val_auc_max": float(gt.val_auc.max()),
                          "val_auc_epoch1_end": float(g[(g.kind == "epoch_end") & (g.epoch_float == 1)].val_auc.iloc[0])})
    pi = pd.DataFrame(per_inner)
    return {
        "n_inner_folds": len(meta), "steps_per_epoch_mean": spe, "mean_val_loss_init": init,
        "epoch_level_best_epoch": es.best_epoch, "epoch_level_mean_curve": [round(v, 4) for v in mean_ep],
        "mean_val_loss_epoch1_end": float(mean_ep[0]),
        "step_level_best_step": best_step, "step_level_best_epoch_equiv": best_step / spe,
        "mean_val_loss_step_best": float(trained.min()),
        "step_best_vs_epoch1_rel_change": float(trained.min() / mean_ep[0] - 1),
        "step_best_within_epoch1": bool(best_step <= min(m["steps_per_epoch"] for m in meta)),
        "min_in_epoch1_step": int(in_ep1.idxmin()) if len(in_ep1) else None,
        "trained_beats_init": bool(trained.min() < init),
        "mean_val_auc_init": float(grid_auc.loc[0].mean()),
        "mean_val_auc_at_step_best": float(grid_auc.loc[best_step].mean()),
        "mean_val_auc_max": float(grid_auc.drop(index=0).mean(axis=1).max()),
        "inner_own_best_in_epoch1": int(pi.own_best_in_epoch1.sum()), "inner_beats_init": int(pi.beats_init.sum()),
        "train_sec": float(sum(m["train_sec"] for m in meta)), "eval_sec": float(sum(m["eval_sec"] for m in meta)),
        "n_evals": int(sum(m["n_evals"] for m in meta)), "n_evals_epoch_level": len(meta) * (DIAG_EPOCHS + 0),
    }, pi, mean_step, grid_auc.mean(axis=1)


def write_report(out: Path):
    """report.md + figure from the CSV/JSON files of one diagnostic folder (inner validation only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = pd.read_json(out / "fold_summary.json")
    I = pd.read_csv(out / "inner_fold_summary.csv")
    C = pd.read_csv(out / "validation_curves_long.csv")
    cfg = json.loads((out / "diagnostic_config.json").read_text(encoding="utf-8"))
    f3 = lambda x: "n/a" if pd.isna(x) else f"{x:.3f}"
    L = ["# TCN diagnostic: inner-validation loss per optimizer step (not a final result)", "",
         f"Created {cfg['created']}. Inner LOSO validation on outer TRAIN only (outer TEST never used). "
         f"Validation every {cfg['every_steps']} optimizer steps (batch {cfg['batch']}), at every epoch end and "
         f"before the first step; fixed budget {cfg['epochs_budget']} epochs per inner model; agreed architecture, "
         f"lr {cfg['lr']}, seeds. Total runtime {cfg['total_sec']:.0f} s.", ""]
    if cfg.get("reproduction_max_abs_diff_vs_epoch_level") is not None:
        L += [f"Reproduction: epoch-end validation losses equal the agreed epoch-level procedure "
              f"(max |diff| = {cfg['reproduction_max_abs_diff_vs_epoch_level']:.2e} over "
              f"{cfg['reproduction_n_inner_curves']} inner curves of the earlier smoke run).", ""]
    L += ["## Per case and horizon (mean curve over inner folds, per outer fold)", "",
          "Loss ratio = mean inner validation loss / the same loss of the untrained model (step 0); < 1 means training "
          "helped on the held-out seizure group.", "",
          "| case | H | outer folds | epoch-level best epochs | step-level best (epochs, median) | step-best inside epoch 1 | "
          "trained < untrained | loss ratio at step-best (median) | loss ratio at end of epoch 1 (median) | "
          "val AUC untrained / step-best / max (median) |", "|---|---|---|---|---|---|---|---|---|---|"]
    S = S[S["n_inner_folds"].notna()] if "n_inner_folds" in S else S
    for (pid, rep, H), g in S.groupby(["patient_id", "representation", "horizon_min"], sort=False):
        L.append(f"| {pid} {rep} | {H} | {len(g)} | {', '.join(str(int(x)) for x in g.epoch_level_best_epoch)} | "
                 f"{g.step_level_best_epoch_equiv.median():.2f} (range {g.step_level_best_epoch_equiv.min():.2f}-"
                 f"{g.step_level_best_epoch_equiv.max():.2f}) | {int(g.step_best_within_epoch1.sum())}/{len(g)} | "
                 f"{int(g.trained_beats_init.sum())}/{len(g)} | "
                 f"{(g.mean_val_loss_step_best / g.mean_val_loss_init).median():.3f} | "
                 f"{(g.mean_val_loss_epoch1_end / g.mean_val_loss_init).median():.3f} | "
                 f"{g.mean_val_auc_init.median():.3f} / {g.mean_val_auc_at_step_best.median():.3f} / {g.mean_val_auc_max.median():.3f} |")
    L += ["", "## Individual inner folds", "", "| case | inner models | own best inside epoch 1 | ever below untrained loss | "
          "val AUC untrained (median) | val AUC end of epoch 1 (median) | val AUC max (median) |", "|---|---|---|---|---|---|---|"]
    for (pid, rep), g in I.groupby(["patient_id", "representation"], sort=False):
        L.append(f"| {pid} {rep} | {len(g)} | {int(g.own_best_in_epoch1.sum())} | {int(g.beats_init.sum())} | "
                 f"{g.val_auc_init.median():.3f} | {g.val_auc_epoch1_end.median():.3f} | {g.val_auc_max.median():.3f} |")
    L += ["", "## Runtime cost of step-level validation", "",
          "| case | train s | validation s (every 5 steps) | validation calls | calls at epoch level | extra cost vs training |",
          "|---|---|---|---|---|---|"]
    for (pid, rep), g in S.groupby(["patient_id", "representation"], sort=False):
        tr_s, ev_s, n_ev, n_ep = g.train_sec.sum(), g.eval_sec.sum(), g.n_evals.sum(), g.n_evals_epoch_level.sum()
        per = ev_s / n_ev
        L.append(f"| {pid} {rep} | {tr_s:.0f} | {ev_s:.0f} | {int(n_ev)} | {int(n_ep)} | "
                 f"{100 * (ev_s - per * n_ep) / tr_s:+.0f}% |")
    # figure: rows = cases, columns = loss ratio / AUC, lines = outer folds at H = 15
    cases = list(dict.fromkeys(zip(C.patient_id, C.representation)))
    fig, axes = plt.subplots(len(cases), 2, figsize=(9, 2.6 * len(cases)), squeeze=False)
    for i, (pid, rep) in enumerate(cases):
        g = C[(C.patient_id == pid) & (C.representation == rep) & (C.horizon_min == 15) & (C.step % cfg["every_steps"] == 0)]
        spe = S[(S.patient_id == pid) & (S.representation == rep)].steps_per_epoch_mean.mean()
        for k, gk in g.groupby("outer_fold"):
            m = gk.pivot_table(index="step", columns="inner_fold", values="val_loss").dropna()
            a = gk.pivot_table(index="step", columns="inner_fold", values="val_auc").loc[m.index]
            r = m.mean(axis=1) / m.mean(axis=1).loc[0]
            axes[i][0].plot(m.index / spe, r, color="#2a78d6", lw=1.2, alpha=0.7)
            axes[i][1].plot(m.index / spe, a.mean(axis=1), color="#2a78d6", lw=1.2, alpha=0.7)
        for j, (yref, lab) in enumerate([(1.0, "loss / untrained loss"), (0.5, "inner validation ROC-AUC")]):
            ax = axes[i][j]
            ax.axhline(yref, color="#52514e", lw=0.8, ls="--")
            for e in range(1, cfg["epochs_budget"] + 1):
                ax.axvline(e, color="#e4e3df", lw=0.6, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7, colors="#52514e")
            ax.set_title(f"{pid} {rep}, H=15: {lab}", fontsize=8, color="#0b0b0b")
            if i == len(cases) - 1:
                ax.set_xlabel(f"training progress (epochs; validation every {cfg['every_steps']} optimizer steps)", fontsize=7)
        axes[i][0].set_yscale("log")
    fig.suptitle("Each line = one outer fold (mean over its inner folds). Dashed: untrained model / chance.", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "validation_vs_steps_H15.png", dpi=150)
    plt.close(fig)
    L += ["", "![validation vs steps](validation_vs_steps_H15.png)", "",
          "Files: fold_summary.csv/json, inner_fold_summary.csv, validation_curves_long.csv (every checkpoint), "
          "diagnostic_config.json.", ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="chb06:AVG,chb02:CW,chb02:AVG")
    ap.add_argument("--cache", default=str(rte.HISTORICAL_LOSO_PRELIM_OUT / "cache"), help="read-only epoch cache")
    ap.add_argument("--compare", default=None, help="earlier smoke run folder with tcn_training/*.json (reproduction check)")
    ap.add_argument("--report", default=None, help="only (re)write report.md for an existing diagnostic folder")
    a = ap.parse_args()
    if a.report:
        write_report(Path(a.report)); return Path(a.report)
    out = rte.OUT / "diagnostics" / f"tcn_step_validation_{datetime.now():%Y%m%d_%H%M}"
    out.mkdir(parents=True, exist_ok=False)
    import torch
    torch.set_num_threads(max(1, (__import__("os").cpu_count() or 2) - 1))
    rows, inner_rows, curve_rows = [], [], []
    t_all = time.time()
    for case in a.cases.split(","):
        pid, rep = case.split(":")
        ep = pd.read_parquet(Path(a.cache) / f"{pid}_epochs.parquet").sort_values(["rec_order", "epoch_idx"]).reset_index(drop=True)
        K = int(ep["fold"].max()) + 1
        for H in tp.HORIZONS:
            for k in range(K):
                t0 = time.time()
                curves, meta, warns, n_groups = diagnose_fold(ep, k, H, rep)
                if not curves:
                    rows.append({"patient_id": pid, "representation": rep, "horizon_min": H, "outer_fold": k,
                                 "note": "no usable inner fold: " + " | ".join(warns)})
                    continue
                s, pi, mstep, mauc = summarise_fold(curves, meta)
                rows.append({"patient_id": pid, "representation": rep, "horizon_min": H, "outer_fold": k,
                             "n_seizure_groups_outer_train": n_groups, **s, "wall_sec": time.time() - t0,
                             "warnings": " | ".join(warns)})
                for _, x in pi.iterrows():
                    inner_rows.append({"patient_id": pid, "representation": rep, "horizon_min": H, "outer_fold": k, **x.to_dict()})
                for c in curves:
                    c = c.assign(patient_id=pid, representation=rep, horizon_min=H, outer_fold=k)
                    curve_rows.append(c)
                print(f"{pid} {rep} H{H} k{k}: epoch-level best {s['epoch_level_best_epoch']}, step-level best step "
                      f"{s['step_level_best_step']} (~{s['step_level_best_epoch_equiv']:.2f} ep), "
                      f"rel {s['step_best_vs_epoch1_rel_change']:+.3f}, beats init {s['trained_beats_init']} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    S = pd.DataFrame(rows)
    S.drop(columns=["epoch_level_mean_curve"]).to_csv(out / "fold_summary.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(out / "inner_fold_summary.csv", index=False)
    pd.concat(curve_rows, ignore_index=True).to_csv(out / "validation_curves_long.csv", index=False)
    (out / "fold_summary.json").write_text(S.to_json(orient="records", indent=1), encoding="utf-8")
    meta = {"created": rte.now(), "cases": a.cases, "cache_read_only": a.cache, "every_steps": DIAG_EVERY,
            "epochs_budget": DIAG_EPOCHS, "batch": rte.TCN_BATCH, "lr": rte.TCN_LR, "patience": rte.TCN_PATIENCE,
            "total_sec": time.time() - t_all, "outer_test_used": False}
    if a.compare:   # reproduction: epoch-end points must equal the agreed procedure's epoch-level curve
        diffs = []
        for f in Path(a.compare, "tcn_training").glob("*.json"):
            for r in json.loads(f.read_text(encoding="utf-8")):
                C = pd.concat(curve_rows, ignore_index=True)
                for inf in r["inner_folds"]:
                    sel = C[(C.patient_id == r["patient_id"]) & (C.representation == r["representation"]) &
                            (C.horizon_min == r["horizon_min"]) & (C.outer_fold == r["outer_fold"]) &
                            (C.inner_fold == inf["val_outer_fold"]) & (C.kind == "epoch_end")].sort_values("step")
                    n = min(len(sel), len(inf["val_loss"]))
                    if n:
                        diffs.append(float(np.max(np.abs(sel.val_loss.to_numpy()[:n] - np.array(inf["val_loss"][:n])))))
        meta["reproduction_max_abs_diff_vs_epoch_level"] = max(diffs) if diffs else None
        meta["reproduction_n_inner_curves"] = len(diffs)
    (out / "diagnostic_config.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    write_report(out)
    print("OUT", out)
    return out


if __name__ == "__main__":
    main()
