"""
operon_experiment.py
====================

Data wiring and run configuration shared by operon_ablation.py: population table,
training files, Friedman test sets (``in_test_cache``), ``make_config`` (the FGP
hyperparameters of the paper) and the per-expression setup.

Run directly, it applies FGP alone to the Operon Friedman fronts:
    python operon_experiment.py <shard_id> <n_shards>
n_jobs = $SLURM_CPUS_PER_TASK (fallback: all cores); one single-threaded worker per
expression. Results: results/operon/main_run/<dataset>/row_<i>.pkl (resumable).
"""

import os
# ---- single-thread everything BEFORE importing numpy / joblib ----
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_v] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")   # headless, in case any plot path fires

import sys
import time
import socket
import signal
import pickle
import traceback
from contextlib import contextmanager

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # <root>/code
from emergentSR.emergent import *
from emergentSR.operon_formatting import *
from paths import POP, RESULTS, TEST_CACHE, population_file, available_datasets


@contextmanager
def in_test_cache():
    """emergentSR's Friedman test-set generators write a .csv.gz to the working directory:
    run them inside SR_population_model/_generated_test_sets/ instead of wherever we are."""
    TEST_CACHE.mkdir(parents=True, exist_ok=True)
    here = os.getcwd()
    os.chdir(TEST_CACHE)
    try:
        yield
    finally:
        os.chdir(here)


# ============================================================
# Paths and population table
# ============================================================
DATA_DIR = str(POP) + "/"                                   # <dataset>_train.csv / _test.csv
RESULTS_DIR = str(RESULTS / "operon" / "main_run") + "/"

# one population file per dataset: SR_population_model/operon/<dataset>/expressions.txt
runs = pd.concat([read_sr_population_file(population_file("operon", d))
                  for d in available_datasets("operon")], ignore_index=True)
groups_dict = runs.groupby("filename").groups
files_column = list(groups_dict.keys())
dataset_name = [el.split("/")[0] for el in files_column]
files_name = [el + "_train.csv" for el in dataset_name]
data_dict = {d: {"file": f, "col": c} for d, f, c in zip(dataset_name, files_name, files_column)}

dataset_list = [
    "friedman_sigma-0.5",
    "friedman_sigma-1.0",
    "friedman_sigma-13.6",
    "friedman_additive_n-1000_sigma-1.0",
    "friedman_additive_n-100_sigma-1.0",
    "friedman_additive_n-50_sigma-1.0",
]


def bic_from_MSE(mse, n, p):
    return n * (1.0 + np.log(2 * np.pi * mse)) + len(p) * np.log(n)


def make_config():
    """All run hyperparameters in one place (identical to the serial script)."""
    return dict(
        criterion="CV",
        second_crit="BIC",
        seed=42,
        init_loc=0.0,
        init_scale=0.1,
        def_bounds=[(-1e8, 1e8)],   # used by CV refit and the pruning modes
        snr_sq=16,
        lambda_threshold=-10,
        lambda_gap_threshold=25.0,
        beta=0.1,
        cv_equiv_k=2,
        n_starts=30,
        maxiter=5000,
        cancel_removable=False,   # opt-in: cancel removable singularities created by a saturation
        # per-equation wall-clock budget (seconds); on breach the row is saved
        # with NaN entries and the sweep continues. Set to 0 to disable.
        per_equation_timeout_s=4 * 3600,
    )


# ============================================================
# One pruning task (one population expression)
# ============================================================
def prune_one(expr_str, mse_train, mse_test, train, test, true_model_kind, cfg):
    """Prune a single expression; return a results dict. Pure (no printing)."""
    np.random.seed(cfg["seed"])

    x, y, model_sym, xs, params, f_true, y_true, model_func, init_map = (
        create_friedman_operon_model_from_string(
            dataset=train, expr_str=expr_str, n_features=10, y_col="target",
            reparametrize_constants=True, const_prefix="C",
            true_model_kind=true_model_kind, simplify_before_extraction=False,
        )
    )
    old_complexity = count_sympy_nodes(model_sym)
    old_bic = bic_from_MSE(mse_train, train.shape[0], params)

    guess_init = init_from_map(params, init_map)
    theta_mle, sigma_noise, model_func, jac_funcs, diag = compute_lambdify_and_mle_estimates(
        model_sym=model_sym, params=params, xs=xs, x=x, y=y,
        def_bounds=cfg["def_bounds"],             # same range as CV and pruning (was (-100, 100): clipped constants > 100)
        init_loc=0.0, init_scale=0.1, guess_init=guess_init,
        n_starts=cfg["n_starts"], maxiter=cfg["maxiter"], return_diagnostics=True,
    )

    # Baseline CV risk of the current model
    guess_init_cur = [float(t) for t in theta_mle] if isinstance(theta_mle, np.ndarray) else None
    current_cv_mse, _ = kfold_cv_mse_for_sympy_model(
        model_sym=model_sym, params=params, xs=xs, x=x, y=y,
        def_bounds=cfg["def_bounds"], init_loc=cfg["init_loc"], init_scale=cfg["init_scale"],
        guess_init=guess_init_cur, return_se=True, verbose=False,
    )
    crit_original = current_cv_mse
    secondary_crit_original = old_bic   # matches serial script (BIC baseline)

    df = compute_eigenvecs_eigenvals_and_alignment(
        params, jac_funcs, theta_mle, x, y, sigma_noise, model_func
    ).sort_values(by="ln(lambda)")

    node_states = None
    new_model_sym, new_params = model_sym, params
    criterion_value, second_crit_value = crit_original, secondary_crit_original

    def _mode(model, prm, mode):
        return remove_and_recalibrate_sloppy_parameters(
            model, prm, model_func, jac_funcs, theta_mle, xs, x, y, sigma_noise, df,
            cfg["def_bounds"], cfg["init_loc"], cfg["init_scale"], cfg["beta"],
            cfg["criterion"], criterion_value, cfg["second_crit"], second_crit_value,
            node_states, snr_sq=cfg["snr_sq"], cv_equiv_k=cfg["cv_equiv_k"],
            lambda_threshold=cfg["lambda_threshold"],
            lambda_gap_threshold=cfg["lambda_gap_threshold"],
            cancel_removable=cfg["cancel_removable"],
            pruning_mode=mode, verbose=False, plot=False, history=None,
        )

    effectiveness = True
    while effectiveness:
        eff_total = 0
        for mode in ("unidentifiability",
                      "zero_compatibility", "infinity_compatibility", "signed_identifiability"):
            (new_model_sym, new_params, model_func, theta_mle, sigma_noise,
             jac_funcs, df, criterion_value, second_crit_value, eff) = _mode(
                new_model_sym, new_params, mode)
            eff_total += eff
        effectiveness = bool(eff_total)

    # emergent MSE predictions
    X_test=test[[f'x{i}' for i in range(1,11)]].values
    xtest = [X_test[:, i] for i in range(X_test.shape[1])]
    call_args = tuple(theta_mle) + tuple(xtest)
    yhat = model_func(*call_args)
    new_mse_test=np.mean((yhat-test['target'])**2)

    call_args = tuple(theta_mle) + tuple(x)
    yhat = model_func(*call_args)
    new_mse_train=np.mean((yhat-y)**2)

    return {
        "old_cv": crit_original,
        "old_mse_train": mse_train,
        "old_mse_test": mse_test,
        "old_bic": old_bic,
        "old_model": model_sym,
        "old_complexity": old_complexity,
        "new_cv": criterion_value,
        "new_mse_train": new_mse_train,
        "new_mse_test": new_mse_test,
        "new_bic": second_crit_value,
        "new_model": new_model_sym,
        "new_complexity": count_sympy_nodes(new_model_sym),
        "status": "ok",
    }


# ============================================================
# Per-equation wall-clock timeout (SIGALRM; Unix, worker main thread)
# ============================================================
class _EquationTimeout(BaseException):
    """Raised when an equation exceeds its wall-clock budget. Subclasses
    BaseException so inner ``except Exception`` handlers do not swallow it."""


@contextmanager
def _time_limit(seconds):
    """Raise _EquationTimeout after `seconds`. No-op if the budget is falsy or
    signals are unavailable here (e.g. not the main thread on this platform)."""
    usable = bool(seconds) and seconds > 0 and hasattr(signal, "SIGALRM")
    old = None
    if usable:
        def _handler(signum, frame):
            raise _EquationTimeout(f"exceeded {seconds:.0f}s wall-clock budget")
        try:
            old = signal.signal(signal.SIGALRM, _handler)
            signal.setitimer(signal.ITIMER_REAL, float(seconds))
        except (ValueError, OSError):
            usable = False
    try:
        yield
    finally:
        if usable:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old is not None:
                signal.signal(signal.SIGALRM, old)


def _nan_result(expr_str, reason):
    """Same schema as prune_one's return dict, filled with NaN/None."""
    return {
        "old_cv": np.nan, "old_mse_train": np.nan, "old_mse_test": np.nan,
        "old_bic": np.nan, "old_model": None, "old_complexity": np.nan,
        "new_cv": np.nan, "new_mse_train": np.nan, "new_mse_test": np.nan,
        "new_bic": np.nan, "new_model": None, "new_complexity": np.nan,
        "status": reason, "expression": expr_str,
    }


def _run_and_save(idx, expr_str, mse_train, mse_test, out_fp, train, test, true_model_kind, cfg):
    """Wrapper: run one task under a per-equation wall-clock budget, persist its
    own pickle (NaN-filled on timeout/error), never raise -> the sweep proceeds
    to the next equation and the row counts as done (resumable)."""
    try:
        with _time_limit(cfg.get("per_equation_timeout_s", 0)):
            res = prune_one(expr_str, mse_train, mse_test, train, test, true_model_kind, cfg)
    except _EquationTimeout:
        print('Equation timeout', out_fp)
        res = _nan_result(expr_str, "timeout")
    except Exception as e:
        res = _nan_result(expr_str, "error")
        res["error"] = repr(e)
        res["traceback"] = traceback.format_exc()
    with open(out_fp, "wb") as fh:
        pickle.dump(res, fh)
    return idx, res.get("status", "error")


# ============================================================
# One dataset = parallel sweep over its population rows
# ============================================================
def run_dataset(dataset, n_jobs, cfg):
    if "friedman_additive" in dataset:
        true_model_kind = "additive"
    elif "friedman" in dataset:
        true_model_kind = "standard"
    else:
        true_model_kind = None

    train = pd.read_csv(DATA_DIR + data_dict[dataset]["file"])
    if 'additive' in dataset:
        with in_test_cache():
            test=generate_friedman_nonlin_additive_test(n=1000, noiselvl=0)
    else:
        with in_test_cache():
            test=generate_friedman_test(n=1000, noiselvl=0)

    population = (runs.loc[runs["filename"] == data_dict[dataset]["col"]]
                  .sort_values(by="MSE_train", ascending=False).reset_index())

    outdir = os.path.join(RESULTS_DIR, dataset)
    os.makedirs(outdir, exist_ok=True)

    # Build task list, skipping rows already computed (resumable).
    tasks = []
    for i, row in population.iterrows():
        fp = os.path.join(outdir, f"row_{i}.pkl")
        if os.path.exists(fp):
            continue
        try:
            train_mse, test_mse = compute_operon_original_train_test_mse(row, train, test)
        except Exception as e:
            res = {"status": "error", "error": repr(e),
                "traceback": traceback.format_exc(),
                "expression": row["expression"]}
            with open(fp, "wb") as fh:
                pickle.dump(res, fh)
            continue
        tasks.append((i, row["expression"], train_mse, test_mse, fp))

    print(f"  [{dataset}] {len(population)} rows, {len(tasks)} to run, n_jobs={n_jobs}", flush=True)

    if tasks:
        Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_run_and_save)(i, expr, train_mse, test_mse, fp, train, test, true_model_kind, cfg)
            for (i, expr, train_mse, test_mse, fp) in tasks
        )

    # Aggregate per-row pickles into one dict (and a tidy DataFrame).
    results = {}
    for i, row in population.iterrows():
        fp = os.path.join(outdir, f"row_{i}.pkl")
        if os.path.exists(fp):
            with open(fp, "rb") as fh:
                results[i] = pickle.load(fh)

    with open(os.path.join(RESULTS_DIR, f"results_{dataset}.pkl"), "wb") as fh:
        pickle.dump(results, fh)

    n_err = sum(1 for r in results.values() if r.get("status") != "ok")
    print(f"  [{dataset}] aggregated {len(results)} rows ({n_err} errors)", flush=True)


# ============================================================
# Entry point: shard the datasets across nodes
# ============================================================
if __name__ == "__main__":
    shard = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    n_shards = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    cfg = make_config()
    my_datasets = dataset_list[shard::n_shards]

    print(f"[shard {shard}/{n_shards}] host={socket.gethostname()} "
          f"n_jobs={n_jobs} datasets={my_datasets}", flush=True)

    for ds in my_datasets:
        t0 = time.time()
        run_dataset(ds, n_jobs, cfg)
        print(f"[shard {shard}] {ds} done in {time.time() - t0:.0f}s", flush=True)
