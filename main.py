"""
PyCharm entry point for the final CHB-MIT LOSO experiments (added 2026-11-01).

Thin wrapper: it puts src/ on the import path and forwards the arguments unchanged to
src/run_thesis_experiments.py (the actual runner). No logic of its own.

  python main.py                 # = python main.py paths  (safe: prints where results go, runs nothing)
  python main.py paths
  python main.py preflight       # read-only checks before the full grid (also shows resume state)
  python main.py prepare [--patients chb01,chb02]
  python main.py models  --models LR,RF,TCN --reps AVG,CW [--patients ...] [--tag smoke]
  python main.py report          # tables/figures -> outputs/internal_data, report.md -> 18 folders

In PyCharm: Run > Edit Configurations > Script path = main.py, Parameters = e.g. "report",
Working directory = the project root.
"""
import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))


def show_paths():
    import run_thesis_experiments as rte
    import thesis_pipeline as tp
    print(f"project root            : {tp.PROJECT_ROOT}")
    print(f"machine-readable results: {rte.OUT}")
    print(f"historical (read-only)  : {', '.join(str(p) for p in rte.PROTECTED_OUTS)}")
    print("per-model report.md folders:")
    for rep in rte.FINAL_REP_DIRS:
        for H in tp.HORIZONS:
            for m in rte.FINAL_MODELS:
                d = rte.final_dir(rep, H, m)
                state = "report.md present" if (d / "report.md").exists() else ("exists" if d.is_dir() else "MISSING")
                print(f"  {rep:3s} H={H:2d} {m:3s} -> {d.relative_to(tp.PROJECT_ROOT)}  [{state}]")
    print("\nUsage: python main.py {prepare|models|report} [options]   (see src/run_thesis_experiments.py)")


def preflight(tag="main"):
    """Read-only checks before the full grid (writes nothing). Exit code 1 if any check fails."""
    import os
    import shutil
    import numpy as np
    import chbmit_pipeline as cp
    import run_thesis_experiments as rte
    import thesis_pipeline as tp
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    try:
        import psutil
        vm = psutil.virtual_memory()
        check("RAM", vm.available > 1.5 * 2**30,
              f"{vm.available / 2**30:.1f} GB available of {vm.total / 2**30:.1f} GB (measured peak of the largest fold: 0.9 GB)")
    except ImportError:
        print("[INFO] psutil not installed: RAM not checked")
    free = shutil.disk_usage(tp.PROJECT_ROOT).free
    check("disk", free > 3 * 2**30, f"{free / 2**30:.1f} GB free (grid needs ~0.5 GB)")
    import torch
    print(f"[INFO] torch {torch.__version__}, CUDA used: {torch.cuda.is_available()} (CPU training)")
    dirs = [rte.final_dir(r, H, m) for r in rte.FINAL_REP_DIRS for H in tp.HORIZONS for m in rte.FINAL_MODELS]
    check("18 report folders exist and are writable", len(set(dirs)) == 18 and all(d.is_dir() and os.access(d, os.W_OK) for d in dirs))
    foreign = [d for d in dirs if (d / "report.md").exists()]
    print(f"[INFO] report.md already present in {len(foreign)}/18 folders (regenerated only if written by final_reports.py)")
    check("internal_data writable", rte.OUT.is_dir() and os.access(rte.OUT, os.W_OK), str(rte.OUT))
    preds = sorted((rte.OUT / "predictions").glob(f"{tag}__*.parquet")) if (rte.OUT / "predictions").exists() else []
    cache = (rte.OUT / "dataset_summary.csv").exists()
    if preds:
        print(f"[INFO] RESUME: {len(preds)} completed '{tag}' prediction file(s) will be skipped; run 'models' again (not 'prepare')")
    else:
        print(f"[INFO] fresh start: run 'prepare' first ({'cache already present' if cache else 'no cache yet'})")
    check("historical folders are protected", all(p.resolve() != rte.OUT.resolve() for p in rte.PROTECTED_OUTS))
    check("TCN policy (max 40 epochs, patience 6, min_delta 1e-4)",
          (rte.TCN_MAX_EPOCHS, rte.TCN_PATIENCE, rte.TCN_MIN_DELTA) == (40, 6, 1e-4))
    lr, rf = rte.make_model("LR").get_params(), rte.make_model("RF").get_params()
    check("LR/RF parameters unchanged",
          (lr["C"], lr["class_weight"], lr["max_iter"], rf["n_estimators"], rf["min_samples_leaf"], rf["class_weight"])
          == (1.0, "balanced", 2000, 100, 2, "balanced"))
    lab, rea = tp.label_epochs([0, 0, 0], [0.0, 270.0, 300.0], [np.nan] * 3, [7200.0] * 3, [7200.0] * 3, 5)
    check("PREICTAL boundary 0 <= dt_next < H active", list(lab) == ["PREICTAL", "PREICTAL", None])
    check("FA refractory gap tolerance 60 s", cp.CONTIGUITY_GAP_TOLERANCE_SEC == 60.0)
    check("complete/incomplete sensitivity available", "seizure_sensitivity_complete" in tp.seizure_metrics(
        __import__("pandas").DataFrame({"recording_id": ["r"], "epoch_idx": [0], "t_start_sec": [0.0], "y_true": [1],
                                        "y_pred": [1], "target_seizure_id": ["s"]}), 5, complete={"s"}))
    print("PREFLIGHT:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "preflight":
        sys.exit(0 if preflight() else 1)
    if len(sys.argv) < 2 or sys.argv[1] == "paths":
        show_paths()
    else:
        sys.argv[0] = str(SRC / "run_thesis_experiments.py")
        runpy.run_path(sys.argv[0], run_name="__main__")
