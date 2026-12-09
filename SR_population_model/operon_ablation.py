"""
operon_ablation.py
==================

FGP and the four comparison operators on the SR Pareto fronts (one front per SR system
and dataset). For every expression of a front the starting model is fitted once and then
pruned by each operator from that same starting point:

    full         FGP: four Fisher modes looped, CV gate + BIC tie-break
    sloppy_only  smallest-eigenvalue direction only
    zero_only    zero moves only, every parameter eligible
    magnitude    smallest |theta| below 0.01 max|theta|, no test
    no_cv_bic    FGP modes and screens, BIC acceptance (dBIC < 3)

Usage
-----
    python operon_ablation.py <dataset> [max_rows] [--beta B]     # one Operon front
    python pysr_ablation.py <dataset> [max_rows] [--beta B]       # one PySR front
    python operon_ablation.py <shard_id> <n_shards>               # all fronts of a system, sharded
    bash ablation_launch.sh <task | group>                         # every front (see the launcher)

Options
    --system operon|pysr  fronts: code/SR_population_model/<system>/<dataset>/expressions.txt
    --datasets ...        datasets (shard mode); aliases: friedman, real, all
    --beta B              CV tolerance of FGP and of the CV-gated operators (default 0.1)
    --gate cv|holdout     prune on the training data (default) or on <dataset>_gate.csv
                          (hold-out setting; env GATE)
    --variants V ...      operators to run (default: the five above; magnitude_cv only on
                          request, see run_magnitude_cv.py)
    --results-dir DIR     default results/<system>/ablation_beta<B>/ (cv) or
                          results/<system>/ablation_holdout_beta<B>/ (holdout)
    --timeout-h H         per-expression time limit in hours (env EQ_TIMEOUT_H)
    --expressions FILE    read the fronts from one combined file
    --format operon|pysr  expression parser (default: the system's own)

Data (code/SR_population_model/)
    Friedman: <dataset>_train.csv; test set = noiseless 1000-point sample (seed 24),
    generated on first use into _generated_test_sets/.
    PMLB: <dataset>_train.csv, <dataset>_test.csv (code/SR_run/prepare_real_data.py).
    Hold-out setting: <dataset>_gate.csv (code/SR_run/make_gate_sets.py).

Outputs (results folder)
    <dataset>/row_<i>.pkl             one per expression; finished rows are skipped on a rerun
    results_ablation_<dataset>.pkl
    ablation_tidy_<dataset>.csv       one row per (expression, operator)
    ablation_summary_<dataset>.csv
"""

import os
# ---- single-thread everything BEFORE importing numpy / joblib ----
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_v] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import ast
import re
import sys
import time
import socket
import signal
import pickle
import argparse
import traceback
import io as _io
import shutil as _shutil
import threading as _threading
from collections import Counter as _Counter, deque as _deque
from contextlib import contextmanager, redirect_stdout as _redirect_stdout, redirect_stderr as _redirect_stderr

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # <root>/code
from emergentSR.emergent import *
from emergentSR.operon_formatting import *
from emergentSR.ablation_variants import ABLATION_VARIANTS


# Reuse the parent script's data wiring and per-model setup verbatim.
from operon_experiment import (
    DATA_DIR, RESULTS_DIR, runs, data_dict, dataset_list,
    bic_from_MSE, make_config as _make_base_config, in_test_cache,
)
from paths import population_file, available_datasets, train_file, test_file, results_dir as _default_results_dir


SYSTEM = "operon"
ABL_RESULTS_DIR = None            # set by configure(); default results/<system>/ablation_beta<beta>/
EXPRESSIONS_FILE = "code/SR_population_model/operon/<dataset>/expressions.txt"

# datasets of the paper
FRIEDMAN_DATASETS = [
    "friedman_sigma-0.5", "friedman_sigma-1.0", "friedman_sigma-13.6",
    "friedman_additive_n-50_sigma-1.0", "friedman_additive_n-100_sigma-1.0",
    "friedman_additive_n-1000_sigma-1.0",
]
REAL_DATASETS = ["227_cpu_small", "547_no2", "690_visualizing_galaxy"]
DATASET_ALIASES = {"friedman": FRIEDMAN_DATASETS, "real": REAL_DATASETS, "all": FRIEDMAN_DATASETS + REAL_DATASETS}


def load_population(expressions_file=None, system=None):
    """Population table + dataset -> {train file, front id}. One front per dataset.

    Default: every SR_population_model/<system>/<dataset>/expressions.txt of `system`;
    `expressions_file`: one combined file instead."""
    if expressions_file is None:
        system = system or SYSTEM
        runs_ = pd.concat([read_sr_population_file(population_file(system, d))
                           for d in available_datasets(system)], ignore_index=True)
        expressions_file = f"code/SR_population_model/{system}/<dataset>/expressions.txt"
    else:
        runs_ = read_sr_population_file(expressions_file)
    fronts = sorted(runs_["filename"].unique())
    datasets_ = [f.split("/")[0] for f in fronts]
    dup = sorted({d for d in datasets_ if datasets_.count(d) > 1})
    if dup:
        raise ValueError(f"{expressions_file}: several fronts for {dup}; keep one front per dataset")
    return runs_, {d: {"file": d + "_train.csv", "col": f} for d, f in zip(datasets_, fronts)}


def configure(system=None, expressions_file=None, results_dir=None):
    """Select the SR system / population file / output folder (main process only)."""
    global runs, data_dict, EXPRESSIONS_FILE, ABL_RESULTS_DIR, SYSTEM
    if system is not None:
        SYSTEM = system
    runs, data_dict = load_population(expressions_file, SYSTEM)
    EXPRESSIONS_FILE = expressions_file or f"code/SR_population_model/{SYSTEM}/<dataset>/expressions.txt"
    if results_dir is not None:
        ABL_RESULTS_DIR = str(results_dir)

# full method + the four variants, in table order
VARIANTS = ["full", "sloppy_only", "zero_only", "magnitude", "no_cv_bic"]
BASELINES = ["sloppy_only", "zero_only", "magnitude", "no_cv_bic"]  # compared vs full
# variants run only when asked for (--variants / env VARIANTS); results go to a separate folder
EXTRA_VARIANTS = ["magnitude_cv"]


def gate_file(dataset):
    """Hold-out gate set of a population, written by code/SR_run/make_gate_sets.py."""
    return train_file(dataset).with_name(f"{dataset}_gate.csv")


def make_config():
    """Base config + ablation-specific knobs (variant defaults are documented in
    ablation_variants.py). Everything the variants share with the full method is
    inherited so the ablation changes exactly one thing at a time."""
    cfg = _make_base_config()
    cfg.update(
        ident_threshold=0.01,
        selection_tol=1e-2,
        # magnitude (naive floor) knobs
        magnitude_frac=0.01,      # tau = frac * scale(|theta|)
        magnitude_scale="max",    # "max" or "std"
        # no-CV / BIC-only knob
        bic_accept_band=3.0,      # accept while dBIC < 3
        # per-equation wall-clock budget (seconds) shared across the 5 variants;
        # on breach the row is saved with NaN entries and the sweep continues.
        # Set to 0 to disable.
        per_equation_timeout_s= 4 * 3600,
        # expression -> model: "operon" = operon_formatting parser (as in the paper),
        # "pysr" = formula kept as PySR wrote it (see _model_from_pysr_string)
        expr_format="operon",
        # set per dataset by run_dataset; these values reproduce the Friedman runs
        x_cols=[f"x{i}" for i in range(1, 11)],
        variable_assumption="nonnegative",
        # data the pruning works on: "cv" = the training data of the SR search (as in the paper);
        # "holdout" = <dataset>_gate.csv, data not used by the search, in place of the training
        # data for every step (fit, Fisher screening, CV, BIC) and every variant; test data unchanged
        gate="cv",
        # variants run on every expression (default: the five of the paper). Carried in cfg,
        # not in the module global, because the joblib workers re-import this module.
        variants=list(VARIANTS),
    )
    return cfg


# ============================================================
# Per-equation wall-clock timeout (SIGALRM; Unix, worker main thread)
# ============================================================
class _EquationTimeout(BaseException):
    """Raised when an equation exceeds its wall-clock budget. Subclasses
    BaseException (not Exception) so inner ``except Exception`` handlers -- in
    the pruning code and the per-variant loop -- do NOT swallow it."""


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


def _nan_variant(reason):
    return dict(status=reason, n_removed=np.nan, final_nparams=np.nan,
                final_complexity=np.nan, new_cv=np.nan, new_bic=np.nan,
                new_mse_train=np.nan, new_mse_test=np.nan,
                fired=dict(total=0, zero=0, one=0, inf=0, signed_ident=0),
                model=None, walltime_s=np.nan)


def _nan_result(expr_str, reason, names=None):
    return dict(status=reason, expression=expr_str,
                old_cv=np.nan, old_bic=np.nan, old_mse_train=np.nan,
                old_mse_test=np.nan, old_complexity=np.nan, start_nparams=np.nan,
                old_model=None,
                variants={name: _nan_variant(reason) for name in (names or VARIANTS)})


# ============================================================
# Move-firing tally from a pruning history
# ============================================================
def _tally_moves(history):
    t = dict(total=0, zero=0, one=0, inf=0, signed_ident=0,
             mode_unident=0, mode_infinity=0, mode_zero=0, mode_signed=0)
    if not history:
        return t
    for h in history:
        if h.get("action") != "removed":
            continue
        t["total"] += 1
        b = str(h.get("boundary") or "")
        if b == "zero":
            t["zero"] += 1
        elif b == "one":
            t["one"] += 1
        elif b in ("+inf", "-inf"):
            t["inf"] += 1
        elif "=" in b:
            t["signed_ident"] += 1
        m = h.get("pruning_mode") or ""
        t["mode_unident"] += (m == "unidentifiability")
        t["mode_infinity"] += (m == "infinity_compatibility")
        t["mode_zero"] += (m == "zero_compatibility")
        t["mode_signed"] += (m == "signed_identifiability")
    return t


# ============================================================
# Shared per-expression setup (fit once) + the full method
# ============================================================
class _FloatsToParams(ast.NodeTransformer):
    """Replace every decimal literal (with its sign, if negated) by a parameter name
    C0, C1, ... in reading order; integers (e.g. the exponent of PySR's square) stay."""

    def __init__(self):
        self.values = []

    def _param(self, value):
        self.values.append(float(value))
        return ast.Name(f"C{len(self.values) - 1}", ast.Load())

    def visit_UnaryOp(self, node):
        if (isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant)
                and isinstance(node.operand.value, float)):
            return self._param(-node.operand.value)
        self.generic_visit(node)
        return node

    def visit_Constant(self, node):
        return self._param(node.value) if isinstance(node.value, float) else node


def _model_from_pysr_string(dataset, expr_str, x_cols, variable_assumption, true_model_kind):
    """PySR formula kept as written: each decimal constant becomes ONE parameter
    initialised at PySR's value. The constants are replaced by symbols before SymPy
    evaluates the string, so SymPy cannot distribute a constant over a sum
    (3.28*(X1 + X2) -> 3.28*X1 + 3.28*X2, i.e. one PySR constant -> two free
    parameters), as it does when numbers are parsed. Same return tuple as
    create_model_from_string."""
    tr = _FloatsToParams()
    tree = ast.fix_missing_locations(tr.visit(ast.parse(expr_str.strip(), mode="eval")))
    assumption = {"real": dict(real=True), "nonnegative": dict(nonnegative=True),
                  "positive": dict(positive=True)}[variable_assumption]
    xs = [sp.Symbol(c, **assumption) for c in x_cols]
    params = [sp.Symbol(f"C{i}", real=True) for i in range(len(tr.values))]
    symbols = {**{f"X{i + 1}": s for i, s in enumerate(xs)}, **{str(p): p for p in params}}
    model_sym = parse_operon_expression(ast.unparse(tree), x_symbols=symbols)
    init_map = {p: v for p, v in zip(params, tr.values) if p in model_sym.free_symbols}
    params = [p for p in params if p in init_map]
    x, y = extract_xy_from_dataset(dataset, x_cols=x_cols, y_col="target")
    model_func = sp.lambdify(tuple(params) + tuple(xs), model_sym, modules=LAMBDA_MODULES)
    f_true = y_true = None
    if true_model_kind is not None:
        f_true = friedman_true_model(true_model_kind, xs)
        y_true = np.asarray(sp.lambdify(tuple(xs), f_true, modules=LAMBDA_MODULES)(*x), dtype=float)
    return x, y, model_sym, xs, params, f_true, y_true, model_func, init_map


def _build_model(train, expr_str, true_model_kind, cfg):
    x_cols = list(cfg["x_cols"])
    if cfg.get("expr_format", "operon") == "pysr":
        return _model_from_pysr_string(train, expr_str, x_cols, cfg["variable_assumption"], true_model_kind)
    # identical to create_friedman_operon_model_from_string(..., n_features=10) when
    # x_cols = x1..x10 and the assumption is nonnegative (the Friedman runs)
    return create_model_from_string(
        dataset=train, expr_str=expr_str, x_cols=x_cols, y_col="target",
        expr_var_names=[f"X{i}" for i in range(1, len(x_cols) + 1)],
        reparametrize_constants=True, const_prefix="C",
        variable_assumption=cfg["variable_assumption"],
        true_model_kind=true_model_kind, simplify_before_extraction=False,
    )


def _setup_start(expr_str, train, test, true_model_kind, cfg):
    """Fit the starting model once; return the shared starting state + test arrays."""
    np.random.seed(cfg["seed"])
    x, y, model_sym, xs, params, f_true, y_true, model_func, init_map = (
        _build_model(train, expr_str, true_model_kind, cfg)
    )
    guess_init = init_from_map(params, init_map)
    theta_mle, sigma_noise, model_func, jac_funcs, _diag = compute_lambdify_and_mle_estimates(
        model_sym=model_sym, params=params, xs=xs, x=x, y=y,
        # same range as CV and the pruning refits; a hard-coded (-100, 100) clipped every
        # constant above 100 (e.g. the intercept ~1590 of the galaxy data) in the starting fit
        def_bounds=cfg["def_bounds"], init_loc=0.0, init_scale=0.1, guess_init=guess_init,
        n_starts=cfg["n_starts"], maxiter=cfg["maxiter"], return_diagnostics=True,
    )

    guess_cur = [float(t) for t in theta_mle] if isinstance(theta_mle, np.ndarray) else None
    current_cv_mse, _ = kfold_cv_mse_for_sympy_model(
        model_sym=model_sym, params=params, xs=xs, x=x, y=y,
        def_bounds=cfg["def_bounds"], init_loc=cfg["init_loc"], init_scale=cfg["init_scale"],
        guess_init=guess_cur, return_se=True, verbose=False,
    )
    df = compute_eigenvecs_eigenvals_and_alignment(
        params, jac_funcs, theta_mle, x, y, sigma_noise, model_func
    ).sort_values(by="ln(lambda)")

    # test-design arrays and baseline (refit) train/test MSE, shared by all variants
    X_test = test[list(cfg["x_cols"])].values
    xtest = [X_test[:, i] for i in range(X_test.shape[1])]
    y_test = test["target"].values
    base_train = float(np.mean((model_func(*(tuple(theta_mle) + tuple(x))) - y) ** 2))
    base_test = float(np.mean((model_func(*(tuple(theta_mle) + tuple(xtest))) - y_test) ** 2))

    return dict(
        model_sym=model_sym, params=params, model_func=model_func,
        jac_funcs=jac_funcs, theta=theta_mle, sigma=sigma_noise, df=df,
        xs=xs, x=x, y=y, xtest=xtest, y_test=y_test,
        cv=current_cv_mse, bic=bic_from_MSE(base_train, len(y), params),
        base_train=base_train, base_test=base_test,
    )


def _run_full(st0, cfg, history):
    """The complete method: loop the four Fisher modes to convergence.
    Mirrors operon_experiment.prune_one exactly, but writes to ``history``."""
    st = dict(model_sym=st0["model_sym"], params=list(st0["params"]),
              model_func=st0["model_func"], jac_funcs=st0["jac_funcs"],
              theta=np.array(st0["theta"], dtype=float), sigma=st0["sigma"],
              df=st0["df"].copy(), cv=st0["cv"], bic=st0["bic"])

    def _mode(mode):
        return remove_and_recalibrate_sloppy_parameters(
            st["model_sym"], st["params"], st["model_func"], st["jac_funcs"], st["theta"],
            st0["xs"], st0["x"], st0["y"], st["sigma"], st["df"],
            cfg["def_bounds"], cfg["init_loc"], cfg["init_scale"], cfg["beta"],
            cfg["criterion"], st["cv"], cfg["second_crit"], st["bic"],
            None, snr_sq=cfg["snr_sq"], cv_equiv_k=cfg["cv_equiv_k"],
            lambda_threshold=cfg["lambda_threshold"],
            lambda_gap_threshold=cfg["lambda_gap_threshold"],
            cancel_removable=cfg["cancel_removable"],
            pruning_mode=mode, verbose=False, plot=False, history=history,
        )

    effectiveness = True
    while effectiveness:
        eff_total = 0
        for mode in ("unidentifiability",  "zero_compatibility",
                     "infinity_compatibility",
                     "signed_identifiability"):
            (ms, pr, mf, th, sg, jf, df, cv, bic, eff) = _mode(mode)
            st.update(model_sym=ms, params=pr, model_func=mf, theta=th,
                      sigma=sg, jac_funcs=jf, df=df, cv=cv, bic=bic)
            eff_total += eff
        effectiveness = bool(eff_total)

    return (st["model_sym"], st["params"], st["model_func"], st["theta"],
            st["sigma"], st["jac_funcs"], st["df"], st["cv"], st["bic"],
            len(st0["params"]) - len(st["params"]))


def _run_variant(name, st0, cfg, history):
    """Run one variant from the shared starting state. A single unified kwargs
    bundle is passed to every variant; each absorbs the extras it does not use
    via **kwargs, so dispatch is uniform."""
    if name == "full":
        return _run_full(st0, cfg, history)

    fn = ABLATION_VARIANTS[name]
    return fn(
        st0["model_sym"], list(st0["params"]), st0["model_func"], st0["jac_funcs"],
        np.array(st0["theta"], dtype=float),
        xs=st0["xs"], x=st0["x"], y=st0["y"], sigma_noise=st0["sigma"],
        df=st0["df"].copy(), def_bounds=cfg["def_bounds"],
        init_loc=cfg["init_loc"], init_scale=cfg["init_scale"],
        beta=cfg["beta"], criterion=cfg["criterion"],
        criterion_value=st0["cv"], second_crit=cfg["second_crit"],
        second_crit_value=st0["bic"], node_states=None, history=history, verbose=False,
        # unified extras (absorbed by **kwargs where unused):
        snr_sq=cfg["snr_sq"], cv_equiv_k=cfg["cv_equiv_k"],
        ident_threshold=cfg["ident_threshold"], selection_tol=cfg["selection_tol"],
        cancel_removable=cfg["cancel_removable"],
        magnitude_frac=cfg["magnitude_frac"], scale=cfg["magnitude_scale"],
        bic_accept_band=cfg["bic_accept_band"],
        # no_cv_bic mimics the full method's staged modes: it needs the SAME
        # eigenvalue masks (other variants absorb these via **kwargs)
        lambda_threshold=cfg["lambda_threshold"],
        lambda_gap_threshold=cfg["lambda_gap_threshold"],
    )


def _variant_metrics(st0, out_tuple, history):
    """Compute the comparable metrics for one finished variant run."""
    (ms, pr, mf, th, sg, jf, df, cv, bic, nrem) = out_tuple
    call_tr = tuple(th) + tuple(st0["x"])
    call_te = tuple(th) + tuple(st0["xtest"])
    mse_tr = float(np.mean((mf(*call_tr) - st0["y"]) ** 2))
    mse_te = float(np.mean((mf(*call_te) - st0["y_test"]) ** 2))
    return dict(
        n_removed=int(nrem),
        final_nparams=len(pr),
        final_complexity=int(count_sympy_nodes(ms)),
        new_cv=float(cv) if cv is not None else np.nan,
        new_bic=float(bic) if bic is not None else np.nan,
        new_mse_train=mse_tr,
        new_mse_test=mse_te,
        fired=_tally_moves(history),
        model=str(ms),
    )


# ============================================================
# One expression = full + all four variants from a shared start
# ============================================================
def prune_one_ablation(expr_str, train, test, true_model_kind, cfg):
    timeout_s = float(cfg.get("per_equation_timeout_s", 0) or 0)
    deadline = (time.time() + timeout_s) if timeout_s > 0 else None

    # ---- initial fit (setup) under the full budget ----
    try:
        with _time_limit(timeout_s):
            st0 = _setup_start(expr_str, train, test, true_model_kind, cfg)
    except _EquationTimeout as e:
        r = _nan_result(expr_str, "timeout", cfg.get("variants"))
        r["error"] = f"setup {e}"
        return r

    out = dict(
        status="ok", expression=expr_str, beta=cfg["beta"],
        old_cv=float(st0["cv"]), old_bic=float(st0["bic"]),
        old_mse_train=st0["base_train"], old_mse_test=st0["base_test"],
        old_complexity=int(count_sympy_nodes(st0["model_sym"])),
        start_nparams=len(st0["params"]), old_model=str(st0["model_sym"]),
        variants={},
    )
    # ---- variants share the REMAINING budget; finished ones are kept ----
    for name in cfg.get("variants", VARIANTS):
        remaining = (deadline - time.time()) if deadline is not None else None
        if deadline is not None and remaining <= 0:
            out["variants"][name] = _nan_variant("timeout")
            out["status"] = "timeout"
            continue
        t0 = time.time()
        history = init_pruning_history()
        # same random stream for every variant: its random restarts must not depend
        # on how many draws the variants run before it happened to make
        np.random.seed(cfg["seed"])
        try:
            with _time_limit(remaining):
                res = _run_variant(name, st0, cfg, history)
            m = _variant_metrics(st0, res, history)
            m["status"] = "ok"
        except _EquationTimeout:
            m = _nan_variant("timeout")
            out["status"] = "timeout"
        except Exception as e:
            m = dict(status="error", error=repr(e),
                     traceback=traceback.format_exc())
        m["walltime_s"] = round(time.time() - t0, 2)
        out["variants"][name] = m
    return out


def _run_and_save(idx, expr_str, out_fp, train, test, true_model_kind, cfg):
    """Never raises: always persists a pickle so the row counts as done
    (resumable) and the sweep proceeds to the next equation.
    Returns (row index, status, seconds, messages) for the progress display;
    whatever the pruning code prints is captured and returned as messages so
    that it does not break the progress bar."""
    t_start = time.time()
    buf = _io.StringIO()
    with _redirect_stdout(buf), _redirect_stderr(buf):
        try:
            res = prune_one_ablation(expr_str, train, test, true_model_kind, cfg)
        except _EquationTimeout:
            res = _nan_result(expr_str, "timeout", cfg.get("variants"))
            print('Equation timeout', out_fp)
        except ValueError as e:
            # e.g. PySR's bare 'X13': nothing to fit, hence nothing to prune
            res = _nan_result(expr_str, "no_params" if "No parameters to fit" in str(e) else "error",
                              cfg.get("variants"))
            res["error"] = repr(e)
            res["traceback"] = traceback.format_exc()
        except Exception as e:
            res = _nan_result(expr_str, "error", cfg.get("variants"))
            res["error"] = repr(e)
            res["traceback"] = traceback.format_exc()
        with open(out_fp, "wb") as fh:
            pickle.dump(res, fh)
    return idx, res.get("status", "error"), time.time() - t_start, _compact_messages(buf.getvalue())


def _compact_messages(text, max_lines=5, max_chars=160):
    """Unique non-empty lines with repeat counts, e.g. 'infinities appearing (x3)'."""
    counts = _Counter(ln.strip() for ln in text.splitlines() if ln.strip())
    out = [(ln[:max_chars] + (f" (x{n})" if n > 1 else "")) for ln, n in list(counts.items())[:max_lines]]
    if len(counts) > max_lines:
        out.append(f"... {len(counts) - max_lines} more distinct lines")
    return out


# ============================================================
# Progress display (display only: results are unaffected)
# ============================================================
_FLOAT_RE = re.compile(r"(?<![\w.])(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?"
                       r"|(?<![\w.])\d+[eE][+-]?\d+")

# Typical pruning time (seconds on one cluster core, all five variants) against the
# number of parameters: medians of the Operon Friedman runs in results_ablation/.
# Used only for the time-left estimate, rescaled on the fly to this machine.
_TYPICAL_P = (0, 1, 3, 5, 7, 9, 11.5, 14.5, 18, 22.5, 27.5, 35, 50)
_TYPICAL_S = (0.3, 0.3, 1.7, 5, 25, 73, 253, 753, 2628, 4246, 7309, 11112, 48282)


def _n_constants(expr_str):
    """Float literals in the expression: the number of parameters for PySR
    strings, a close proxy for Operon strings."""
    return len(_FLOAT_RE.findall(str(expr_str)))


def _typical_seconds(n_params):
    return float(np.exp(np.interp(n_params, _TYPICAL_P, np.log(_TYPICAL_S))))


def _hms(seconds):
    s = int(max(seconds, 0))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


class _Progress:
    """Progress over the expressions of one population.

    Terminal: one bar redrawn in place every second (the clock keeps moving
    while a long expression runs); messages printed by the pruning code appear
    above it. Log file (e.g. SLURM .out): one line per finished expression.

    Time left: each expression gets the typical runtime for its number of
    parameters (_TYPICAL_S), rescaled by how fast this machine ran the last
    few expressions.
    Rows run from the simplest to the most complex, so a count-based estimate
    would be far too optimistic. It is a rough guide, refined as rows finish."""

    def __init__(self, label, expected, n_jobs, stream=None):
        self.label, self.expected = label, dict(expected)
        self.n_jobs = max(int(n_jobs), 1)
        self.stream = stream or sys.stdout
        self.total = len(self.expected)
        self.remaining = dict(self.expected)
        self.done, self.counts = 0, {}
        # speed of this machine relative to _TYPICAL_S, from the most recent rows (the
        # most similar to those still to run), shrunk towards 1 while little is known
        self.recent = _deque(maxlen=max(5, 2 * self.n_jobs))
        self.prior_weight = 0.02 * sum(self.expected.values())
        self.t0 = time.time()
        self.eta, self.t_eta = self._estimate(), self.t0
        print(f"  [{label}] expected time ~{_hms(self.eta)} with {self.n_jobs} workers at cluster "
              f"speed (corrected for this machine as rows finish)", file=self.stream, flush=True)
        try:
            self.tty = self.stream.isatty()
        except Exception:
            self.tty = False
        self._lock = _threading.Lock()
        self._stop = _threading.Event()
        self._thread = None
        if self.tty:
            self._draw()
            self._thread = _threading.Thread(target=self._tick, daemon=True)
            self._thread.start()

    def _estimate(self):
        if not self.remaining:
            return 0.0
        sec = sum(s for s, _ in self.recent)
        exp = sum(e for _, e in self.recent)
        speed = (sec + self.prior_weight) / (exp + self.prior_weight)
        rem = self.remaining.values()
        return speed * max(sum(rem) / self.n_jobs, max(rem))

    def _left(self):
        if not self.remaining:
            return "0:00:00"
        left = self.eta - (time.time() - self.t_eta)
        return "~" + _hms(left) if left >= 1 else "any moment"

    def _issues(self):
        bad = {k: v for k, v in self.counts.items() if k != "ok"}
        return "  " + " ".join(f"{k} {v}" for k, v in sorted(bad.items())) if bad else ""

    def _draw(self, final=False):
        width = 22
        filled = int(width * self.done / max(self.total, 1))
        bar = "█" * filled + "░" * (width - filled)
        line = (f"  {self.label} |{bar}| {self.done}/{self.total} "
                f"{100 * self.done / max(self.total, 1):3.0f}%  "
                f"elapsed {_hms(time.time() - self.t0)}  left {self._left()}{self._issues()}")
        cols = _shutil.get_terminal_size((120, 20)).columns
        self.stream.write("\r" + line[:max(cols - 1, 20)] + "\033[K" + ("\n" if final else ""))
        self.stream.flush()

    def _tick(self):
        while not self._stop.wait(1.0):
            with self._lock:
                self._draw()

    def update(self, idx, status, seconds, messages=()):
        with self._lock:
            self.done += 1
            self.recent.append((seconds, self.remaining.pop(idx, 0.0)))
            self.counts[status] = self.counts.get(status, 0) + 1
            self.eta, self.t_eta = self._estimate(), time.time()
            if self.tty:
                for msg in messages:
                    self.stream.write(f"\r\033[K    row {idx}: {msg}\n")
                self._draw()
            else:
                print(f"  [{self.label}] {self.done}/{self.total} "
                      f"({100 * self.done / max(self.total, 1):.0f}%)  row {idx} {status} "
                      f"in {_hms(seconds)}  elapsed {_hms(time.time() - self.t0)}  "
                      f"left {self._left()}{self._issues()}", file=self.stream, flush=True)
                for msg in messages:
                    print(f"    row {idx}: {msg}", file=self.stream, flush=True)

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        with self._lock:
            if self.tty:
                self._draw(final=True)
            summary = ", ".join(f"{k} {v}" for k, v in sorted(self.counts.items())) or "nothing run"
            print(f"  [{self.label}] {self.done}/{self.total} expressions in "
                  f"{_hms(time.time() - self.t0)} ({summary})", file=self.stream, flush=True)


def _parallel_as_completed(n_jobs, jobs):
    """Run joblib jobs, yielding results as they finish (joblib >= 1.4), in
    submission order (joblib 1.3), or all at the end (older joblib)."""
    for kw in ({"return_as": "generator_unordered"}, {"return_as": "generator"}, {}):
        try:
            par = Parallel(n_jobs=n_jobs, backend="loky", **kw)
        except (TypeError, ValueError):
            continue
        return par(jobs)


def _run_tasks(tasks, dataset, n_jobs, train, test, true_model_kind, cfg):
    expected = {i: _typical_seconds(_n_constants(expr)) for (i, expr, _) in tasks}
    jobs = [delayed(_run_and_save)(i, expr, fp, train, test, true_model_kind, cfg)
            for (i, expr, fp) in tasks]
    progress = _Progress(dataset, expected, n_jobs=min(n_jobs, len(tasks)))
    try:
        for idx, status, seconds, messages in _parallel_as_completed(n_jobs, jobs):
            progress.update(idx, status, seconds, messages)
    finally:
        progress.close()


# ============================================================
# One dataset: parallel sweep over population rows
# ============================================================
def run_dataset(dataset, n_jobs, cfg, max_rows=0):
    if "friedman_additive" in dataset:
        true_model_kind = "additive"
    elif "friedman" in dataset:
        true_model_kind = "standard"
    else:
        true_model_kind = None

    train = pd.read_csv(train_file(dataset))
    if cfg.get("gate", "cv") == "holdout":
        if not os.path.exists(gate_file(dataset)):
            raise FileNotFoundError(f"{gate_file(dataset)} missing: make it with code/SR_run/make_gate_sets.py")
        train = pd.read_csv(gate_file(dataset))

    if true_model_kind is None:          # real data: stored held-out split
        test = pd.read_csv(test_file(dataset))
    elif "additive" in dataset:
        with in_test_cache():
            test = generate_friedman_nonlin_additive_test(n=1000, noiselvl=0)
    else:
        with in_test_cache():
            test = generate_friedman_test(n=1000, noiselvl=0)

    # inputs x1..xk; nonnegative symbols only if every train and test value is >= 0
    x_cols = sorted((c for c in train.columns if re.fullmatch(r"x\d+", c)), key=lambda c: int(c[1:]))
    nonneg = bool((train[x_cols] >= 0).all().all() and (test[x_cols] >= 0).all().all())
    cfg = dict(cfg, x_cols=x_cols, variable_assumption="nonnegative" if nonneg else "real")

    population = (runs.loc[runs["filename"] == data_dict[dataset]["col"]]
                  .sort_values(by="MSE_train", ascending=False).reset_index())
    if max_rows and max_rows > 0:
        population = population.iloc[:max_rows]

    outdir = os.path.join(ABL_RESULTS_DIR, dataset)
    os.makedirs(outdir, exist_ok=True)

    tasks = []
    for i, row in population.iterrows():
        fp = os.path.join(outdir, f"row_{i}.pkl")
        if os.path.exists(fp):
            continue
        tasks.append((i, row["expression"], fp))

    print(f"  [{dataset}] {len(population)} rows, {len(tasks)} to run, "
          f"variants {cfg.get('variants', VARIANTS)}, n_jobs={n_jobs}, inputs={len(x_cols)} "
          f"({cfg['variable_assumption']}), format={cfg['expr_format']}, "
          f"from {EXPRESSIONS_FILE}, beta={cfg['beta']}, pruning data="
          f"{'training set' if cfg.get('gate', 'cv') == 'cv' else gate_file(dataset).name}", flush=True)

    if tasks:
        _run_tasks(tasks, dataset, n_jobs, train, test, true_model_kind, cfg)

    results = {}
    for i, row in population.iterrows():
        fp = os.path.join(outdir, f"row_{i}.pkl")
        if os.path.exists(fp):
            with open(fp, "rb") as fh:
                results[i] = pickle.load(fh)

    with open(os.path.join(ABL_RESULTS_DIR, f"results_ablation_{dataset}.pkl"), "wb") as fh:
        pickle.dump(results, fh)

    betas = sorted({r["beta"] for r in results.values() if r.get("beta") is not None})
    if betas and betas != [cfg["beta"]]:
        print(f"  WARNING [{dataset}] {outdir} holds rows computed with beta={betas}, current beta="
              f"{cfg['beta']}: use a separate --results-dir per beta", flush=True)

    # front-level flags carried into the tidy table (e.g. 'unstable' from run_sr_fronts.py)
    for col in ("unstable",):
        if col in population.columns:
            for i, r in results.items():
                r[col] = bool(population.loc[i, col])

    summarize_ablation(results, dataset, cfg.get("variants"))
    by_status = _Counter(r.get("status", "error") for r in results.values())
    print(f"  [{dataset}] aggregated {len(results)} rows ("
          + ", ".join(f"{k} {v}" for k, v in sorted(by_status.items())) + ")", flush=True)
    return results


# ============================================================
# Aggregation: tidy table + paired Wilcoxon + firing rates
# ============================================================
def _tidy_rows(results, dataset, names=None):
    """One row per (equation x variant). Timed-out / errored equations and
    variants are emitted with NaN metrics (and a 'status' column) rather than
    dropped, so every attempted equation is represented."""
    def _num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return np.nan

    rows = []
    for idx, r in results.items():
        oc = _num(r.get("old_complexity"))
        ocv = _num(r.get("old_cv"))
        omt = _num(r.get("old_mse_test"))
        base = dict(dataset=dataset, row=idx, unstable=r.get("unstable", np.nan),
                    beta=r.get("beta", np.nan),
                    old_cv=ocv, old_bic=_num(r.get("old_bic")),
                    old_mse_train=_num(r.get("old_mse_train")), old_mse_test=omt,
                    old_complexity=oc, start_nparams=_num(r.get("start_nparams")))
        variants = r.get("variants", {}) or {}
        for name in (names or VARIANTS):
            m = variants.get(name, {})
            ok = (m.get("status") == "ok")
            f = m.get("fired", {}) if ok else {}
            fc = _num(m.get("final_complexity")) if ok else np.nan
            ncv = _num(m.get("new_cv")) if ok else np.nan
            nmt = _num(m.get("new_mse_test")) if ok else np.nan
            rows.append(dict(
                base, variant=name,
                status=m.get("status", r.get("status", "missing")),
                n_removed=_num(m.get("n_removed")) if ok else np.nan,
                final_nparams=_num(m.get("final_nparams")) if ok else np.nan,
                final_complexity=fc, new_cv=ncv,
                new_bic=_num(m.get("new_bic")) if ok else np.nan,
                new_mse_train=_num(m.get("new_mse_train")) if ok else np.nan,
                new_mse_test=nmt, walltime_s=_num(m.get("walltime_s")),
                fired_zero=f.get("zero", np.nan), fired_one=f.get("one", np.nan),
                fired_inf=f.get("inf", np.nan), fired_signed=f.get("signed_ident", np.nan),
                d_complexity=(fc - oc) if (ok and np.isfinite(fc) and np.isfinite(oc)) else np.nan,
                d_cv=(ncv - ocv) if (ok and np.isfinite(ncv) and np.isfinite(ocv)) else np.nan,
                d_mse_test=(nmt - omt) if (ok and np.isfinite(nmt) and np.isfinite(omt)) else np.nan,
                model=m.get("model") if ok else None,
            ))
    return pd.DataFrame(rows)


def _paired_wilcoxon(tidy, metric):
    """For each baseline variant, Wilcoxon signed-rank on (variant - full) paired
    over rows present in both. Returns a list of summary dicts."""
    try:
        from scipy.stats import wilcoxon
    except Exception:
        wilcoxon = None
    out = []
    full = tidy[tidy.variant == "full"].set_index("row")[metric]
    for name in [v for v in BASELINES + EXTRA_VARIANTS if v in set(tidy.variant)]:
        v = tidy[tidy.variant == name].set_index("row")[metric]
        common = full.index.intersection(v.index)
        if len(common) == 0:
            continue
        diff = (v.loc[common] - full.loc[common]).astype(float).dropna()
        med = float(np.median(diff)) if len(diff) else np.nan
        p = np.nan
        if wilcoxon is not None and len(diff) >= 1 and np.any(diff != 0):
            try:
                p = float(wilcoxon(diff, zero_method="wilcox",
                                   alternative="two-sided").pvalue)
            except Exception:
                p = np.nan
        out.append(dict(metric=metric, variant=name, n_pairs=int(len(diff)),
                        median_diff_vs_full=med, wilcoxon_p=p))
    return out


def summarize_ablation(results, dataset, names=None):
    tidy = _tidy_rows(results, dataset, names)
    if tidy.empty:
        print(f"  [{dataset}] no successful rows to summarise.", flush=True)
        return tidy, None

    tidy_fp = os.path.join(ABL_RESULTS_DIR, f"ablation_tidy_{dataset}.csv")
    tidy.to_csv(tidy_fp, index=False)

    # ---- per-variant central tendencies ----
    agg = (tidy.groupby("variant")
           .agg(n=("row", "count"),
                med_final_complexity=("final_complexity", "median"),
                med_n_removed=("n_removed", "median"),
                med_new_cv=("new_cv", "median"),
                med_new_mse_test=("new_mse_test", "median"),
                med_walltime_s=("walltime_s", "median"))
           .reindex(names or VARIANTS))

    # ---- firing rates of the FULL method over the population ----
    full_rows = tidy[tidy.variant == "full"]
    n_full = len(full_rows)
    firing = {}
    if n_full:
        firing = dict(
            n_expressions=n_full,
            frac_fired_zero=float((full_rows.fired_zero > 0).mean()),
            frac_fired_one=float((full_rows.fired_one > 0).mean()),
            frac_fired_inf=float((full_rows.fired_inf > 0).mean()),
            frac_fired_signed=float((full_rows.fired_signed > 0).mean()),
        )

    # ---- paired Wilcoxon vs full, on three metrics ----
    stats_rows = []
    for metric in ("final_complexity", "new_mse_test", "new_cv"):
        stats_rows.extend(_paired_wilcoxon(tidy, metric))
    stats = pd.DataFrame(stats_rows)
    stats_fp = os.path.join(ABL_RESULTS_DIR, f"ablation_summary_{dataset}.csv")
    stats.to_csv(stats_fp, index=False)

    # ---- console report ----
    print(f"\n===== ABLATION SUMMARY: {dataset} =====", flush=True)
    print("Per-variant medians:\n", agg.round(4).to_string(), flush=True)
    if firing:
        print("\nFull-method per-move firing rate over the population "
              f"(n={firing['n_expressions']}):", flush=True)
        print(f"  zero={firing['frac_fired_zero']:.2f}  one={firing['frac_fired_one']:.2f}  "
              f"inf={firing['frac_fired_inf']:.2f}  signed-ident={firing['frac_fired_signed']:.2f}",
              flush=True)
    print("\nPaired Wilcoxon (variant - full), two-sided:\n",
          stats.round(4).to_string(index=False), flush=True)
    print(f"\nSaved: {tidy_fp}\n       {stats_fp}\n", flush=True)
    return tidy, stats


# ============================================================
# Entry point
# ============================================================
def main(argv=None, expressions=None, results_dir=None, datasets=None, expr_format=None, system="operon"):
    """Positional usage as before (<dataset> [max_rows] | <shard_id> [n_shards]); the keyword
    arguments are the defaults of the optional flags (pysr_ablation.py passes its own)."""
    ap = argparse.ArgumentParser(description="Paired ablation on SR populations (see module docstring).")
    ap.add_argument("arg1", nargs="?", default="0", help="dataset name, or shard id")
    ap.add_argument("arg2", nargs="?", default=None, help="max_rows (dataset mode) or n_shards (shard mode)")
    ap.add_argument("--system", choices=["operon", "pysr"], default=system)
    ap.add_argument("--expressions", default=expressions)
    ap.add_argument("--results-dir", default=results_dir)
    ap.add_argument("--datasets", nargs="+", default=datasets)
    ap.add_argument("--format", dest="expr_format", choices=["operon", "pysr"], default=expr_format,
                    help="default: the system's own format")
    ap.add_argument("--beta", type=float, default=None,
                    help="CV acceptance tolerance (default: make_config, i.e. 0.1 as in the paper)")
    ap.add_argument("--gate", choices=["cv", "holdout"], default=os.environ.get("GATE", "cv"),
                    help="prune on the training data (cv, default) or on the hold-out gate set <dataset>_gate.csv "
                         "(holdout; env GATE; default results folder ablation_holdout_beta<beta>)")
    ap.add_argument("--variants", nargs="+", choices=VARIANTS + EXTRA_VARIANTS,
                    default=os.environ.get("VARIANTS", "").replace(",", " ").split() or None,
                    help="variants to run (env VARIANTS; default: the five of the paper). Any other set "
                         "writes to its own folder, e.g. ablation_magnitude_cv_beta<beta>")
    ap.add_argument("--timeout-h", type=float,
                    default=float(os.environ["EQ_TIMEOUT_H"]) if os.environ.get("EQ_TIMEOUT_H") else None,
                    help="per-expression time limit in hours for all variants together "
                         "(env EQ_TIMEOUT_H; default: make_config per_equation_timeout_s)")
    a = ap.parse_args(argv)

    cfg = dict(make_config(), expr_format=a.expr_format or a.system, gate=a.gate)
    if a.beta is not None:
        cfg["beta"] = a.beta
    if a.variants:
        cfg["variants"] = list(a.variants)
    if a.timeout_h is not None:
        cfg["per_equation_timeout_s"] = 3600 * a.timeout_h
    kind = "ablation" if a.gate == "cv" else "ablation_holdout"
    if cfg["variants"] != list(VARIANTS):
        kind += "_" + "_".join(cfg["variants"])      # e.g. ablation_magnitude_cv, ablation_holdout_magnitude_cv
    configure(a.system, a.expressions,
              a.results_dir or _default_results_dir(a.system, kind, cfg["beta"]))
    default_ds = [d for d in DATASET_ALIASES["all"] if d in data_dict]
    active = default_ds if a.datasets is None else [
        x for d in a.datasets for x in DATASET_ALIASES.get(d, [d])]

    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    os.makedirs(ABL_RESULTS_DIR, exist_ok=True)
    print(f"[{a.system}] populations from {EXPRESSIONS_FILE} -> results in {ABL_RESULTS_DIR}", flush=True)

    if a.arg1 in active or a.arg1 in data_dict:
        # single-dataset mode: python operon_ablation.py <dataset> [max_rows]
        max_rows = int(a.arg2) if a.arg2 is not None else 0
        my_datasets = [a.arg1]
        print(f"[single] host={socket.gethostname()} n_jobs={n_jobs} "
              f"dataset={a.arg1} max_rows={max_rows or 'all'}", flush=True)
        for ds in my_datasets:
            t0 = time.time()
            run_dataset(ds, n_jobs, cfg, max_rows=max_rows)
            print(f"[single] {ds} done in {time.time() - t0:.0f}s", flush=True)
    else:
        # shard mode: python operon_ablation.py <shard_id> <n_shards>
        shard = int(a.arg1)
        n_shards = int(a.arg2) if a.arg2 is not None else 4
        missing = [d for d in active if d not in data_dict]
        if missing:
            raise ValueError(f"not in {EXPRESSIONS_FILE}: {missing}")
        my_datasets = active[shard::n_shards]
        print(f"[shard {shard}/{n_shards}] host={socket.gethostname()} "
              f"n_jobs={n_jobs} datasets={my_datasets}", flush=True)
        for ds in my_datasets:
            t0 = time.time()
            run_dataset(ds, n_jobs, cfg)
            print(f"[shard {shard}] {ds} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
