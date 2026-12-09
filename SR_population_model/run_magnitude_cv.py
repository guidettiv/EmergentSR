#!/usr/bin/env python
"""
run_magnitude_cv.py -- the magnitude + CV arm on every front, in both settings.

Variant magnitude_cv (code/emergentSR/ablation_variants.py, prune_magnitude_cv): the proposal of
magnitude (the smallest |theta| below tau = 0.01 max|theta|, one coefficient at a time) judged by
the predictive gate of the CV-gated variants (the CV risk may rise by at most beta of the current
one). A rejected coefficient is skipped and the next smallest one below tau is tried. Everything
else (starting fit, folds, seed, refits, time limit) is that of operon_ablation.py, so every row
pairs with the five-variant runs of the same front and setting.

Tasks: one per (system, setting, dataset)
    cv       pruning on the training data of the search: all nine datasets
    holdout  pruning on the gate set <dataset>_gate.csv, for the datasets that have one
             (six Friedman, CPU small)
Results:  results/<system>/ablation_magnitude_cv_beta<beta>/           (cv)
          results/<system>/ablation_holdout_magnitude_cv_beta<beta>/   (holdout)
Finished rows (row_<i>.pkl) are skipped, so a rerun resumes.

Cluster, Operon (submit from code/SR_population_model/):
    sbatch magnitude_cv_launch.sh                    all 16 Operon tasks
Terminal:
    python run_magnitude_cv.py --list                 the task list of both systems
    python run_magnitude_cv.py --system pysr          every PySR task, in sequence
    python run_magnitude_cv.py --system operon --task 3
Notebook, PySR:
    import sys; sys.path.insert(0, "<repo>/code/SR_population_model")
    from run_magnitude_cv import run
    run("pysr")                                                           # both settings, all fronts
    run("pysr", gates=["holdout"], datasets=["friedman_sigma-0.5"], max_rows=3)   # quick check
Options: beta (default 0.1), timeout_h (per-expression limit, default 12 h), n_jobs (default: all cores).
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from paths import train_file  # noqa: E402

DATASETS = ["friedman_sigma-0.5", "friedman_sigma-1.0", "friedman_sigma-13.6",
            "friedman_additive_n-50_sigma-1.0", "friedman_additive_n-100_sigma-1.0",
            "friedman_additive_n-1000_sigma-1.0", "227_cpu_small", "547_no2", "690_visualizing_galaxy"]
SYSTEMS = ["operon", "pysr"]
GATES = ["cv", "holdout"]
VARIANT = "magnitude_cv"
TIMEOUT_H = 12.0


def has_gate(dataset):
    return train_file(dataset).with_name(f"{dataset}_gate.csv").exists()


def tasks(system, gates=GATES, datasets=None):
    """Task list of one system: the search-data setting first, then the gate sets."""
    return [(system, g, ds) for g in gates for ds in (datasets or DATASETS)
            if g == "cv" or has_gate(ds)]


def run_task(system, gate, dataset, beta=0.1, timeout_h=TIMEOUT_H, max_rows=0, n_jobs=None, results_dir=None):
    """One front in one setting (operon_ablation.main with --variants magnitude_cv)."""
    import operon_ablation as oa
    argv = [dataset] + ([str(max_rows)] if max_rows else []) + [
        "--system", system, "--gate", gate, "--variants", VARIANT,
        "--beta", str(beta), "--timeout-h", str(timeout_h)]
    if results_dir:
        argv += ["--results-dir", str(results_dir)]
    old = os.environ.get("SLURM_CPUS_PER_TASK")
    if n_jobs:
        os.environ["SLURM_CPUS_PER_TASK"] = str(n_jobs)   # operon_ablation reads its worker count here
    try:
        oa.main(argv, system=system)
    finally:
        if n_jobs:
            if old is None:
                os.environ.pop("SLURM_CPUS_PER_TASK", None)
            else:
                os.environ["SLURM_CPUS_PER_TASK"] = old


def run(system="pysr", gates=GATES, datasets=None, beta=0.1, timeout_h=TIMEOUT_H, max_rows=0, n_jobs=None):
    """Every task of one system in sequence (a failed task is reported and skipped)."""
    todo = tasks(system, gates, datasets)
    for k, (s, g, ds) in enumerate(todo, 1):
        print(f"\n===== {k}/{len(todo)}: {s} {g} {ds} =====", flush=True)
        try:
            run_task(s, g, ds, beta=beta, timeout_h=timeout_h, max_rows=max_rows, n_jobs=n_jobs)
        except Exception as e:
            print(f"[{s} {g} {ds}] failed: {e!r}; continuing", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="magnitude + CV arm on every front (see module docstring)")
    ap.add_argument("--system", choices=SYSTEMS)
    ap.add_argument("--task", type=int, default=None,
                    help="index in the task list of --system (default: SLURM_ARRAY_TASK_ID if set, else all)")
    ap.add_argument("--gates", nargs="+", choices=GATES, default=GATES)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--timeout-h", type=float, default=TIMEOUT_H)
    ap.add_argument("--max-rows", type=int, default=0, help="only the first rows of each front (quick check)")
    ap.add_argument("--list", action="store_true", help="print the task list and exit")
    a = ap.parse_args()
    if a.list:
        for s in ([a.system] if a.system else SYSTEMS):
            for i, (_, g, ds) in enumerate(tasks(s, a.gates, a.datasets)):
                print(f"{s:6s} task {i:2d}: {g:7s} {ds}")
        sys.exit(0)
    if a.system is None:
        ap.error("--system is required (or --list)")
    if a.task is None and os.environ.get("SLURM_ARRAY_TASK_ID"):
        a.task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if a.task is not None:
        s, g, ds = tasks(a.system, a.gates, a.datasets)[a.task]
        print(f"[task {a.task}] {s} {g} {ds}", flush=True)
        run_task(s, g, ds, beta=a.beta, timeout_h=a.timeout_h, max_rows=a.max_rows)
    else:
        run(a.system, a.gates, a.datasets, beta=a.beta, timeout_h=a.timeout_h, max_rows=a.max_rows)
