"""
Expanded-cohort support (added 2026-11-07). NEW cohort analysis next to the frozen 13-patient baseline.

Stages (run from the project root with the Windows venv):
  python src/expanded_cohort.py header-check   # EDF-header vs summary clock times (all local EDFs)
  python src/expanded_cohort.py plan           # processing sub-plan of the missing recordings of the target cases
  python src/expanded_cohort.py manifest       # fixed inclusion manifest from eligibility criteria only
  python src/expanded_cohort.py compare        # old-patient folds / labels / predictions vs the baseline

Nothing here trains a model or changes labeling / split rules. Outputs go to
outputs/expanded_cohort_baseline/ (validation/, inclusion_manifest.csv); the baseline outputs/internal_data
and the report tree are only READ.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chbmit_pipeline as cp  # noqa: E402
import thesis_pipeline as tp  # noqa: E402

ROOT = tp.PROJECT_ROOT
BASE = ROOT / "outputs" / "internal_data"                 # frozen 13-patient baseline (read-only)
EXP_ROOT = ROOT / "outputs" / "expanded_cohort_baseline"
EXP = EXP_ROOT / "internal_data"
VAL = EXP_ROOT / "validation"
BASELINE_PATIENTS = ["chb01", "chb02", "chb03", "chb04", "chb05", "chb06", "chb07", "chb08", "chb09",
                     "chb10", "chb12", "chb13", "chb14"]
TARGET_NEW = ["chb15", "chb18", "chb21", "chb23", "chb24"]
SUBJECT_OF = {"chb21": "S01"}          # PhysioNet CHB-MIT description: chb21 = chb01 recorded 1.5 years later


def subject_id(pid: str) -> str:
    return SUBJECT_OF.get(pid, f"S{int(pid[3:5]):02d}")


def header_check():
    """For every local, readable EDF of a case WITH summary clock times: header time-of-day must equal the
    summary start clock (mod 24 h, |diff| <= 1 s). Also lists the header timeline of cases without clocks."""
    index = cp.load_corpus_index(cp.META_DIR)
    rows = []
    for pid in index["patients"]:
        summ = {f["edf_name"]: f for f in index["summaries"][pid]["files"]}
        for rec in index["records"]:
            p, fn = rec.split("/")
            if p != pid:
                continue
            path = cp.EDF_DIR / fn
            row = {"patient_id": pid, "edf_name": fn, "local": path.exists()}
            if not path.exists():
                rows.append(row); continue
            try:
                h = cp.edf_header_start(path)
            except Exception as e:  # recorded, never skipped silently
                row.update(header_ok=False, error=f"{type(e).__name__}: {e}"); rows.append(row); continue
            row.update(header_ok=True, header_start=str(h["start"]), header_duration_sec=h["duration_sec"])
            f = summ.get(fn)
            if f is not None and f["start_clock"] is not None:
                sc = cp._hms_to_sec(f["start_clock"]) % 86400.0
                d = (h["time_of_day_sec"] - sc + 43200.0) % 86400.0 - 43200.0
                row.update(summary_start_clock=f["start_clock"], diff_sec=d, consistent=abs(d) <= 1.0)
            rows.append(row)
    df = pd.DataFrame(rows)
    VAL.mkdir(parents=True, exist_ok=True)
    df.to_csv(VAL / "edf_header_consistency.csv", index=False)
    cmp_ = df[df.get("consistent").notna()] if "consistent" in df else df.iloc[0:0]
    print(f"local EDFs {int(df['local'].sum())}/{len(df)}; header unreadable {int((df.get('header_ok') == False).sum())}; "
          f"with summary clock {len(cmp_)}: consistent {int(cmp_['consistent'].astype(bool).sum())}, "
          f"max |diff| {cmp_['diff_sec'].abs().max() if len(cmp_) else float('nan')} s")
    for pid in index["patients"]:
        if not cp.summary_has_clock_times(index, pid):
            try:
                tl = cp.edf_header_timeline(index, pid, cp.EDF_DIR)
                tl.to_csv(VAL / f"edf_header_timeline_{pid}.csv", index=False)
                g = tl["gap_before_sec"].dropna()
                print(f"{pid}: no summary clocks; header timeline {len(tl)} files, span "
                      f"{(tl.abs_end_sec.max() - tl.abs_start_sec.min()) / 3600:.2f} h, gaps min {g.min():.0f} "
                      f"max {g.max():.0f} s, gaps > 60 s: {int((g > cp.CONTIGUITY_GAP_TOLERANCE_SEC).sum())}")
            except Exception as e:
                print(f"{pid}: header timeline NOT usable: {type(e).__name__}: {e}")
    return df


def plan():
    """Sub-plan = rows of the existing processing plan for the target cases whose checkpoint is missing."""
    pl = pd.read_csv(tp.V1_DIR / "processing_plan.csv")
    sub = pl[pl["patient_id"].isin(TARGET_NEW)].copy()
    sub["has_ckpt"] = [all(p.exists() for p in cp.checkpoint_paths(tp.CKPT_DIR, r.patient_id, r.recording_id))
                       for r in sub.itertuples()]
    todo = sub[~sub["has_ckpt"]].drop(columns="has_ckpt")
    VAL.mkdir(parents=True, exist_ok=True)
    out = VAL / "processing_subplan_20261107.csv"
    if out.exists():          # the executed sub-plan is provenance: never overwrite it
        out = VAL / f"processing_subplan_check_{pd.Timestamp.now():%Y%m%d_%H%M%S}.csv"
    todo.to_csv(out, index=False)
    print(sub.groupby("patient_id")["has_ckpt"].agg(["size", "sum"]).rename(columns={"size": "planned", "sum": "checkpointed"}))
    print(f"to process: {len(todo)} -> {out}")


def manifest():
    """Fixed inclusion manifest from the EXPANDED prepare's dataset_summary (eligibility only: processing
    complete, >= 3 seizure groups at H5, >= 1 h INTERICTAL). Written BEFORE any model is run."""
    ds = pd.read_csv(EXP / "dataset_summary.csv")
    ds["subject_id"] = ds["patient_id"].map(subject_id)
    ds["in_original_baseline"] = ds["patient_id"].isin(BASELINE_PATIENTS)
    ds["cohort_role"] = np.where(ds["status"] == "included",
                                 np.where(ds["in_original_baseline"], "baseline_patient", "new_patient"), "excluded")
    ds["same_subject_as"] = ds["patient_id"].map({"chb21": "chb01", "chb01": "chb21"}).fillna("")
    ds["criteria"] = (f"processing complete; >= {tp.MIN_SEIZURE_UNITS} seizure groups at H5; "
                      f">= {cp.MIN_INTERICTAL_HOURS} h INTERICTAL (unchanged rules)")
    cols = ["patient_id", "subject_id", "same_subject_as", "status", "reason", "cohort_role", "in_original_baseline",
            "processing_complete", "n_planned", "n_checkpointed", "n_recordings_loaded", "timeline_source",
            "n_units", "n_seizure_units_h5", "n_folds", "n_seizures_annotated", "n_seizures_with_preictal_h5",
            "n_seizures_with_preictal_h30", "interictal_hours", "recorded_hours", "criteria"]
    m = ds[[c for c in cols if c in ds.columns]]
    m.to_csv(EXP_ROOT / "inclusion_manifest.csv", index=False)
    inc = m[m["status"] == "included"]
    print(m[["patient_id", "subject_id", "status", "reason", "n_folds", "interictal_hours"]].to_string(index=False))
    print(f"INCLUDED cases {len(inc)}, unique subjects {inc['subject_id'].nunique()}, folds {int(inc['n_folds'].sum())}")


def compare():
    """Old patients: identical labels, units, folds (cache) and predictions vs the baseline."""
    rows = []
    for pid in BASELINE_PATIENTS:
        a = pd.read_parquet(BASE / "cache" / f"{pid}_epochs.parquet")
        b = pd.read_parquet(EXP / "cache" / f"{pid}_epochs.parquet")
        key = ["recording_id", "epoch_idx"]
        a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
        same_rows = len(a) == len(b) and (a[key].values == b[key].values).all()
        r = {"patient_id": pid, "same_epochs": bool(same_rows)}
        if same_rows:
            for c in ["fold", "unit_id", "target_seizure_id"] + [f"label_h{H}" for H in tp.HORIZONS]:
                r[f"same_{c}"] = bool(a[c].fillna("NA").astype(str).equals(b[c].fillna("NA").astype(str)))
            fc = tp.feature_columns("CW") + tp.feature_columns("AVG")
            r["max_abs_feature_diff"] = float(np.nanmax(np.abs(a[fc].to_numpy(float) - b[fc].to_numpy(float))))
        for rep in ("AVG", "CW"):
            fa = BASE / "predictions" / f"main__{pid}__{rep}__ALL__LR-RF-TCN.parquet"
            fb = EXP / "predictions" / f"main__{pid}__{rep}__ALL__LR-RF-TCN.parquet"
            if not fb.exists():
                continue
            pa, pb = pd.read_parquet(fa), pd.read_parquet(fb)
            k = ["model", "horizon_min", "fold", "recording_id", "epoch_idx"]
            m = pa.merge(pb, on=k, suffixes=("_a", "_b"), how="outer", indicator=True)
            for mod in ("LR", "RF", "TCN"):
                mm = m[m["model"] == mod]
                r[f"{rep}_{mod}_rows_matched"] = bool((mm["_merge"] == "both").all())
                r[f"{rep}_{mod}_max_abs_prob_diff"] = float((mm["y_prob_a"] - mm["y_prob_b"]).abs().max())
                r[f"{rep}_{mod}_n_pred_changed"] = int((mm["y_pred_a"] != mm["y_pred_b"]).sum())
        rows.append(r)
    df = pd.DataFrame(rows)
    VAL.mkdir(parents=True, exist_ok=True)
    df.to_csv(VAL / "baseline_patients_consistency.csv", index=False)
    print(df.T.to_string())


def summary():
    """Aggregate comparison: original 13-patient baseline vs expanded cohort (all cases, unique subjects
    without chb21, new patients only). Patient-level macro means (each patient weighs equally)."""
    keys = ["model", "representation", "horizon_min"]
    met = ["roc_auc", "auc_pr", "auc_pr_lift", "balanced_accuracy", "recall", "specificity"]
    sm = ["seizure_sensitivity", "chance_sensitivity", "fa_per_hour"]
    def load(d):
        m = pd.read_csv(d / "model_metrics.csv"); s = pd.read_csv(d / "seizure_metrics.csv")
        m, s = m[m.feature_group == "ALL"], s[s.feature_group == "ALL"]
        x = m.merge(s[["patient_id"] + keys + sm + ["n_seizures", "n_predicted", "n_false_alarms", "interictal_hours"]],
                    on=["patient_id"] + keys)
        x["sens_minus_chance"] = x["seizure_sensitivity"] - x["chance_sensitivity"]
        return x
    o, e = load(BASE), load(EXP)
    scopes = {"original_13": o, "expanded_18": e, "expanded_17_subjects_excl_chb21": e[e.patient_id != "chb21"],
              "new_5_only": e[~e.patient_id.isin(BASELINE_PATIENTS)]}
    rows = []
    for name, x in scopes.items():
        g = x.groupby(keys)
        a = g[met + sm + ["sens_minus_chance"]].mean().add_suffix("_mean")
        a["roc_auc_sd"] = g["roc_auc"].std()
        a["n_patients"] = g["patient_id"].nunique()
        a["n_auc_below_0.5"] = g["roc_auc"].apply(lambda v: int((v < 0.5).sum()))
        a[["n_seizures", "n_predicted", "n_false_alarms", "interictal_hours"]] = g[["n_seizures", "n_predicted", "n_false_alarms", "interictal_hours"]].sum()
        rows.append(a.reset_index().assign(scope=name))
    T = pd.concat(rows, ignore_index=True)
    T.to_csv(EXP_ROOT / "aggregate_original_vs_expanded.csv", index=False)
    e.to_csv(EXP_ROOT / "patient_level_metrics_expanded.csv", index=False)
    # Wilcoxon CW vs AVG and model pairs on the expanded cohort (all cases and unique subjects)
    from scipy.stats import wilcoxon
    import thesis_report as trp
    tests = []
    for scope, x in (("expanded_18", e), ("expanded_17_subjects", e[e.patient_id != "chb21"])):
        for (mod, H), g in x.groupby(["model", "horizon_min"]):
            for metric in ("roc_auc", "auc_pr", "sens_minus_chance", "fa_per_hour"):
                A = g[g.representation == "CW"].set_index("patient_id")[metric]
                B = g[g.representation == "AVG"].set_index("patient_id")[metric]
                j = A.dropna().index.intersection(B.dropna().index); d = A[j] - B[j]
                tests.append({"scope": scope, "comparison": "CW_vs_AVG", "model": mod, "horizon_min": H, "metric": metric,
                              "n": len(j), "mean_diff": d.mean(), "n_higher": int((d > 0).sum()),
                              "p": wilcoxon(A[j], B[j]).pvalue if (d != 0).any() else np.nan})
        for (rep, H), g in x.groupby(["representation", "horizon_min"]):
            for a_, b_ in (("RF", "LR"), ("TCN", "LR"), ("TCN", "RF")):
                for metric in ("roc_auc", "auc_pr"):
                    A = g[g.model == a_].set_index("patient_id")[metric]; B = g[g.model == b_].set_index("patient_id")[metric]
                    j = A.dropna().index.intersection(B.dropna().index); d = A[j] - B[j]
                    tests.append({"scope": scope, "comparison": f"{a_}_vs_{b_}", "representation": rep, "horizon_min": H,
                                  "metric": metric, "n": len(j), "mean_diff": d.mean(), "n_higher": int((d > 0).sum()),
                                  "p": wilcoxon(A[j], B[j]).pvalue if (d != 0).any() else np.nan})
    S = pd.DataFrame(tests)
    S["p_holm"] = np.nan
    for _, idx in S.groupby(["scope", "comparison", "metric"]).groups.items():
        S.loc[idx, "p_holm"] = trp.holm(S.loc[idx, "p"].to_numpy())
    S.to_csv(EXP_ROOT / "statistical_tests_expanded.csv", index=False)
    pd.set_option("display.width", 250)
    show = T[["scope", "model", "representation", "horizon_min", "n_patients", "roc_auc_mean", "roc_auc_sd", "auc_pr_mean",
              "auc_pr_lift_mean", "seizure_sensitivity_mean", "chance_sensitivity_mean", "sens_minus_chance_mean",
              "fa_per_hour_mean", "n_auc_below_0.5"]]
    print(show.round(3).to_string(index=False))
    print(S[S.p_holm < 0.05].round(4).to_string(index=False))


if __name__ == "__main__":
    {"header-check": header_check, "plan": plan, "manifest": manifest, "compare": compare,
     "summary": summary}[sys.argv[1]]()
