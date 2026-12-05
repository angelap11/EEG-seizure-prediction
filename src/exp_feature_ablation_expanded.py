"""
E2 spectral feature ablation (LR, RF) for the EXPANDED 18-case cohort (run B), added 2026-11-14.

Why a separate driver: src/exp_feature_ablation.py (run A, 13 patients) cannot be pointed at run B safely.
  * BASE_OUT = rte.OUT is bound at import time (follows EEG_RESULTS_ROOT, so that part would work), but
  * fig_dir() and write_report() write to rte.OUTPUTS/results/figures/improvements/ and
    rte.OUTPUTS/IMPROVEMENTS/FEATURE_ABLATION.md, i.e. they would OVERWRITE the run-A report and figures,
  * and the report/figure text hard-codes "13 patients".
This driver leaves exp_feature_ablation.py unchanged and reuses its run() and evaluate() functions
(same runner rte.run_models -> run_fold: train-only StandardScaler, fixed LR/RF hyperparameters,
threshold 0.5, same feature groups) with all paths redirected:

  read-only : outputs/expanded_cohort_baseline/internal_data/   (run-B caches, folds, ALL predictions, inventory)
  read-only : outputs/internal_data/experiments/feature_ablation/predictions/  (run-A ablation predictions)
  written   : outputs/expanded_cohort_feature_ablation/          (everything produced here)

Reuse rule: a run-A ablation prediction file is COPIED (never moved) only if the patient's run-A epoch
cache is identical to the run-B cache (every column, every row, NaN-aware) and its seizure-inventory
rows are identical. Missing (patient, representation, group) files are then computed by rte.run_models
(resume logic skips the copied files). `--reproduce DIR` recomputes the reused patients into DIR and
compares the probabilities with the run-A files (verification of the reuse; nothing in outputs/ is used).

  python src/exp_feature_ablation_expanded.py                 # reuse + run missing + evaluate + tables
  python src/exp_feature_ablation_expanded.py --reproduce D   # reproduction check of the reused run-A files
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import exp_feature_ablation as fa
import results_audit as ra
import run_thesis_experiments as rte
import thesis_pipeline as tp

BASE = rte.OUTPUTS / "expanded_cohort_baseline" / "internal_data"            # run B, read-only
RUN_A = rte.OUTPUTS / "internal_data"                                         # run A, read-only
RUN_A_ABL = RUN_A / "experiments" / "feature_ablation"                        # run A ablation, read-only
ROOT = rte.OUTPUTS / "expanded_cohort_feature_ablation"
E = ROOT / "internal_data"
GROUPS, MODELS, REPS, HS = fa.GROUPS, fa.MODELS, fa.REPS, fa.HS
TOP = ["TIME", "SPEC", "ALL"]
THESIS_PAIRS = [("SPEC", "TIME"), ("ALL", "SPEC"), ("ALL", "TIME")]          # A - B
THESIS_METRICS = ["roc_auc", "auc_pr", "auc_pr_lift", "balanced_accuracy", "recall", "specificity", "f1",
                  "mcc", "seizure_sensitivity", "sens_minus_chance", "fa_per_hour"]
PRIMARY_THESIS = ["roc_auc", "auc_pr"]
SAME_SUBJECT_DROP = "chb21"                                                   # chb21 = second session of chb01's subject


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def frames_identical(a: pd.DataFrame, b: pd.DataFrame) -> tuple[bool, list[str]]:
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return False, ["columns/shape"]
    bad = []
    for c in a.columns:
        x, y = a[c].reset_index(drop=True), b[c].reset_index(drop=True)
        eq = (np.array_equal(x.to_numpy(), y.to_numpy(), equal_nan=True) if x.dtype.kind in "fc"
              else x.astype(str).equals(y.astype(str)))
        if not eq:
            bad.append(c)
    return not bad, bad


def compatibility():
    """Per run-A patient: run-A cache == run-B cache and identical seizure-inventory rows."""
    pa = pd.read_csv(RUN_A / "dataset_summary.csv").query("status == 'included'").patient_id.tolist()
    pb = pd.read_csv(BASE / "dataset_summary.csv").query("status == 'included'").patient_id.tolist()
    ia, ib = pd.read_csv(RUN_A / "seizure_inventory.csv"), pd.read_csv(BASE / "seizure_inventory.csv")
    rows = []
    for p in pa:
        a = pd.read_parquet(RUN_A / "cache" / f"{p}_epochs.parquet")
        b = pd.read_parquet(BASE / "cache" / f"{p}_epochs.parquet")
        ok_c, bad = frames_identical(a, b)
        ok_i, _ = frames_identical(ia[ia.patient_id == p].reset_index(drop=True), ib[ib.patient_id == p].reset_index(drop=True))
        rows.append({"patient_id": p, "in_run_B": p in pb, "n_epochs": len(a), "n_columns": a.shape[1],
                     "cache_identical": ok_c, "differing_columns": ";".join(bad), "inventory_identical": ok_i,
                     "compatible": (p in pb) and ok_c and ok_i})
    return pd.DataFrame(rows)


def reuse(comp: pd.DataFrame):
    """Copy run-A ablation prediction files of compatible patients (sha256 recorded); never overwrites."""
    (E / "predictions").mkdir(parents=True, exist_ok=True)
    ok = set(comp.loc[comp.compatible, "patient_id"])
    rows = []
    for src in sorted((RUN_A_ABL / "predictions").glob("ablation__*.parquet")):
        pid = src.name.split("__")[1]
        if pid not in ok:
            continue
        dst = E / "predictions" / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        rows.append({"file": src.name, "patient_id": pid, "source": src.relative_to(tp.PROJECT_ROOT).as_posix(),
                     "sha256_source": sha256(src), "sha256_copy": sha256(dst)})
    m = pd.DataFrame(rows)
    m["identical_copy"] = m.sha256_source == m.sha256_copy
    return m


def reproduce(out_dir: Path, comp: pd.DataFrame):
    """Recompute the reused patients into out_dir (outside outputs/) and compare with the run-A files."""
    out_dir = Path(out_dir).resolve()
    if rte.OUTPUTS.resolve() in out_dir.parents or out_dir == rte.OUTPUTS.resolve():
        raise SystemExit("reproduction directory must lie outside outputs/")
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    shutil.copy2(BASE / "dataset_summary.csv", out_dir / "dataset_summary.csv")
    rte.OUT, rte.CACHE = out_dir, BASE / "cache"
    pats = comp.loc[comp.compatible, "patient_id"].tolist()
    t0 = time.time()
    for pid in pats:
        fa.check_ram()
        rte.run_models([pid], MODELS, REPS, GROUPS, "ablation")
    rte.OUT, rte.CACHE = BASE, BASE / "cache"
    key = ["patient_id", "model", "representation", "feature_group", "horizon_min", "recording_id", "epoch_idx"]
    rows = []
    for f in sorted((out_dir / "predictions").glob("ablation__*.parquet")):
        a = pd.read_parquet(RUN_A_ABL / "predictions" / f.name)
        b = pd.read_parquet(f)
        m = a.merge(b, on=key, how="outer", suffixes=("_A", "_new"), indicator=True)
        both = m._merge == "both"
        d = (m.loc[both, "y_prob_A"] - m.loc[both, "y_prob_new"]).abs()
        rows.append({"file": f.name, "n_runA": len(a), "n_new": len(b), "n_matched": int(both.sum()),
                     "same_fold": bool((m.loc[both, "fold_A"] == m.loc[both, "fold_new"]).all()),
                     "same_label": bool((m.loc[both, "y_true_A"] == m.loc[both, "y_true_new"]).all()),
                     "max_abs_prob_diff": float(d.max()), "n_pred_label_changes": int((m.loc[both, "y_pred_A"] != m.loc[both, "y_pred_new"]).sum())})
    r = pd.DataFrame(rows)
    return r, time.time() - t0


def thesis_stats(pt: pd.DataFrame, drop: str | None = None) -> pd.DataFrame:
    """TIME / SPEC / ALL pairwise tests per configuration; Holm family = one metric x 36 tests
    (3 pairs x 2 models x 2 representations x 3 horizons)."""
    q = pt[pt.group.isin(TOP)]
    if drop:
        q = q[q.patient_id != drop]
    st = []
    for a, b in THESIS_PAIRS:
        for metric in THESIS_METRICS:
            st += ra.paired(q[q.group.isin([a, b])], f"{a}_vs_{b}", ["model", "representation", "horizon_min"],
                            f"group=='{a}'", f"group=='{b}'", metric, a, b)
    S = pd.DataFrame(st)
    S["p_holm_thesis36"] = np.nan
    for _, idx in S.groupby("metric").groups.items():
        S.loc[idx, "p_holm_thesis36"] = ra.holm(S.loc[idx, "p_wilcoxon"])
    S["p_holm_within_pair12"] = np.nan
    for _, idx in S.groupby(["family", "metric"]).groups.items():
        S.loc[idx, "p_holm_within_pair12"] = ra.holm(S.loc[idx, "p_wilcoxon"])
    S["cohort"] = "18 cases" if not drop else f"17 subjects (without {drop})"
    return S


def summary(pt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (g, m, r, H), q in pt.groupby(["group", "model", "representation", "horizon_min"]):
        row = {"group": g, "model": m, "representation": r, "horizon_min": H, "n_patients": q.patient_id.nunique(),
               "n_features": int(q.n_features.iloc[0])}
        for k in THESIS_METRICS:
            row[f"{k}_mean"], row[f"{k}_sd"] = q[k].mean(), q[k].std(ddof=1)
            row[f"{k}_n"] = int(q[k].notna().sum())
        row["roc_auc_min"], row["roc_auc_max"] = q.roc_auc.min(), q.roc_auc.max()
        row["n_roc_auc_below_0_5"] = int((q.roc_auc < 0.5).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def baseline_fingerprint() -> dict:
    """sha256 of every run-B baseline prediction file and run-A ablation file (before/after comparison)."""
    fs = sorted((BASE / "predictions").glob("*.parquet")) + sorted((RUN_A_ABL / "predictions").glob("*.parquet")) + \
        [RUN_A_ABL / n for n in ("patient_metrics.csv", "pooled_metrics.csv", "statistical_tests.csv", "meta.json")] + \
        [rte.OUTPUTS / "IMPROVEMENTS" / "FEATURE_ABLATION.md"]
    return {f.relative_to(tp.PROJECT_ROOT).as_posix(): sha256(f) for f in fs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reproduce", default=None, help="directory OUTSIDE outputs/ for the run-A reproduction check")
    a = ap.parse_args()
    rte.guard_historical()
    fa.check_ram()
    comp = compatibility()
    print(comp.to_string(index=False))
    if a.reproduce:
        r, sec = reproduce(Path(a.reproduce), comp)
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "validation").mkdir(exist_ok=True)
        r.to_csv(ROOT / "validation" / "reproduction_runA_reused_files.csv", index=False)
        print(r.describe(include="all").to_string())
        print(json.dumps({"files": len(r), "max_abs_prob_diff": float(r.max_abs_prob_diff.max()),
                          "label_changes": int(r.n_pred_label_changes.sum()), "runtime_sec": round(sec, 1)}))
        return
    if not comp.compatible.all():
        print("WARNING: incompatible run-A patients are NOT reused and will be recomputed:",
              comp.loc[~comp.compatible, "patient_id"].tolist())
    E.mkdir(parents=True, exist_ok=True)
    (ROOT / "validation").mkdir(exist_ok=True)
    fp_before = baseline_fingerprint()
    comp.to_csv(ROOT / "validation" / "compatibility_runA_vs_runB.csv", index=False)
    man = reuse(comp)
    man.to_csv(ROOT / "validation" / "reused_runA_files.csv", index=False)
    if not man.identical_copy.all():
        raise SystemExit("copy of a run-A file is not identical; stopping")
    # redirect the unchanged E2 code: baseline = run B (read-only), output = E
    fa.BASE_OUT = BASE
    fa.exp_dir = lambda: E
    run_sec = fa.run()
    A, pt, pooled, S, cov = fa.evaluate(E)
    ff = E / "failed_folds.csv"
    n_inc = int((pd.read_csv(E / "dataset_summary.csv").status == "included").sum())
    ST = pd.concat([thesis_stats(pt), thesis_stats(pt, SAME_SUBJECT_DROP)], ignore_index=True)
    SM = summary(pt)
    fp_after = baseline_fingerprint()
    changed = [k for k in fp_before if fp_before[k] != fp_after.get(k)]
    new_files = sorted({f.name.split("__")[1] for f in (E / "predictions").glob("ablation__*.parquet")} -
                       set(man.patient_id))
    meta = {"created": rte.now(), "script": "src/exp_feature_ablation_expanded.py", "run_sec_this_session": round(run_sec, 1),
            "n_included_cases": n_inc, "n_reused_patients": int(man.patient_id.nunique()), "n_reused_files": len(man),
            "patients_computed_here": new_files,
            "n_prediction_files": len(list((E / "predictions").glob("ablation__*.parquet"))),
            "n_expected_files": n_inc * len(REPS) * len(GROUPS),
            "failed_folds": len(pd.read_csv(ff)) if ff.exists() else 0, "coverage_ok": bool(cov.ok.all()),
            "n_tests_vs_ALL": int(S.p_wilcoxon.notna().sum()), "n_significant_vs_ALL_primary": int(S.significant.sum()),
            "protected_files_checked": len(fp_before), "protected_files_changed": changed}
    pt.to_csv(E / "patient_metrics.csv", index=False)
    pooled.to_csv(E / "pooled_metrics.csv", index=False)
    S.to_csv(E / "statistical_tests_vs_ALL.csv", index=False)
    ST.to_csv(E / "statistical_tests_TIME_SPEC_ALL.csv", index=False)
    SM.to_csv(E / "summary_mean_sd.csv", index=False)
    cov.to_csv(E / "coverage_vs_ALL.csv", index=False)
    pd.Series(fp_before).rename("sha256").to_csv(ROOT / "validation" / "protected_files_sha256.csv", index_label="file")
    (E / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))
    if changed or not cov.ok.all() or meta["failed_folds"] or meta["n_prediction_files"] != meta["n_expected_files"]:
        sys.exit("VALIDATION FAILED (see meta.json)")


if __name__ == "__main__":
    main()
