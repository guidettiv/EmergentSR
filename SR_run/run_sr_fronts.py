#!/usr/bin/env python
"""
run_sr_fronts.py -- symbolic-regression Pareto fronts for the FGP population study.

Two backends write one population file per dataset,
code/SR_population_model/<backend>/<dataset>/expressions.txt (filename, MSE_train,
MSE_test, expression, then bookkeeping columns), which the pruning runners read:

  operon : pyoperon, NSGA-II on (Gaussian NLL with known sigma, length), see OPERON_CFG.
  pysr   : PySR, same primitive set and node limit, see PYSR_CFG.

Data
  train : <data-dir>/<dataset>_train.csv.
  test  : Friedman: the noiseless 1000-point test set used by operon_ablation.py
          (generate_friedman*_test(n=1000, noiselvl=0), numpy seed 24), rebuilt
          in memory and cross-checked against emergentSR.operon_formatting when
          that package is importable; MSE_test is the noiseless test MSE.
          Real data: <data-dir>/<dataset>_test.csv (75/25 split written by
          prepare_real_data.py); MSE_test is the held-out (noisy) test MSE.
  Columns x1..xk + target; expressions use X1..Xk.

Datasets
  default : friedman_sigma-{0.5, 1.0, 13.6}, friedman_additive_n-{50, 100, 1000}_sigma-1.0
  real    : 227_cpu_small, 547_no2, 690_visualizing_galaxy   (--datasets real)

Usage (from any folder)
  python run_sr_fronts.py --backend pysr --smoke        # quick install check
  python run_sr_fronts.py --backend pysr                # six datasets, seed 1
  python run_sr_fronts.py --backend operon --seeds 2 3  # new Operon runs
  python run_sr_fronts.py --backend pysr --datasets friedman_sigma-1.0 --seeds 1 2 3
  python prepare_real_data.py && python run_sr_fronts.py --backend operon --datasets real
  python run_sr_fronts.py --backend pysr --datasets <...> real --reexport OLD_RUNS_DIR --redo
                                                        # rebuild fronts from saved PySR runs, no new search
From Python / Jupyter:
  from run_sr_fronts import run;  run("pysr", seeds=[1])

Output
  code/SR_population_model/<backend>/<dataset>/expressions.txt
                                     the population: one row per front member;
                                     filename = "<dataset>/<backend>_seed<k>.csv"
                                     (the pruning runners expect ONE front per dataset)
  code/SR_population_model/<backend>/_runs/  (or --out-dir)
      <backend>_runs/                raw per-run output (PySR hall of fame, Operon front)
      run_log_<backend>.jsonl        settings, package versions, wall time, export checks
  --smoke writes everything under <out-dir>/smoke/ instead, populations included.
Finished (dataset, seed) pairs are skipped on a re-run, so an interrupted batch resumes.

Requirements
  operon : pip install pyoperon==0.6.2   (tested; macOS wheels need Apple silicon, macOS >= 14)
  pysr   : pip install pysr               (first import downloads Julia: needs internet, a few minutes)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import platform
import re
import sys
import tempfile
import time
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # <root>/code
from paths import POP
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

# ============================================================
# Settings
# ============================================================
DEFAULT_DATASETS = [
    "friedman_sigma-1.0",
    "friedman_sigma-0.5",
    "friedman_sigma-13.6",
    "friedman_additive_n-50_sigma-1.0",
    "friedman_additive_n-100_sigma-1.0",
    "friedman_additive_n-1000_sigma-1.0",
]
REAL_DATASETS = ["227_cpu_small", "547_no2", "690_visualizing_galaxy"]  # prepared by prepare_real_data.py
N_FEATURES = 10                                       # Friedman generators
XCOLS = [f"x{i}" for i in range(1, N_FEATURES + 1)]   # Friedman dataset columns
TEST_N, TEST_SEED = 1000, 24                          # as in operon_ablation.py
REAL_SIGMA = 1.0  # real data: sigma unknown. The Gaussian NLL is affine in the SSE and NSGA-II is
                  # invariant to positive affine maps of an objective, so the Operon front does not depend on it.

# Function set {+, -, *, /, x^2, sin, cos, exp, log|x|, sqrt|x|, |x|^y}; terminals {var, param, var*param}
# (Operon variable leaves carry a coefficient, so var*param is a single node).
OPERON_CFG = dict(
    allowed_symbols="add,sub,mul,div,square,sin,cos,exp,logabs,sqrtabs,powabs,constant,variable",
    objectives=["gauss", "length"],      # NLL with sigma = true noise sd, and node count -> NSGA-II
    population_size=1000,
    pool_size=1000,
    generations=200,
    max_evaluations=10**12,              # pyoperon default (1e6) would stop before 200 generations
    max_length=100,
    max_depth=1000,                      # only the length limit applies (pyoperon default depth: 10)
    tournament_size=2,                   # binary tournament on Pareto rank + crowding distance
    crossover_probability=0.9,
    mutation_probability=0.1,            # node mutation for the remaining individuals
    mutation=None,                       # None = all pyoperon mutation operators, equal weights
    optimizer="lm",
    optimizer_iterations=10,             # Levenberg-Marquardt iterations per individual
    add_model_scale_term=False,          # export the front exactly as evolved (no linear scaling)
    add_model_intercept_term=False,
)
OPERON_FORMAT_DIGITS = 12                # pyoperon's own front strings round constants to 6 decimals

PYSR_CFG = dict(
    binary_operators=["+", "-", "*", "/", "powabs(x, y) = abs(x)^y"],
    unary_operators=["square", "sin", "cos", "exp", "logabs(x) = log(abs(x))", "sqrtabs(x) = sqrt(abs(x))"],
    extra_sympy_mappings={
        "powabs": lambda x, y: sp.Abs(x) ** y,
        "logabs": lambda x: sp.log(sp.Abs(x)),
        "sqrtabs": lambda x: sp.sqrt(sp.Abs(x)),
    },
    maxsize=100,                         # same nominal node limit as Operon (PySR counts c*x as 3 nodes)
    niterations=1000,                    # all datasets, as in the paper
    elementwise_loss="L2DistLoss()",     # MSE: same ranking as the Gaussian NLL with known sigma
    precision=64,                        # float32 lets PySR fit noise through rounding (e.g. cos of 1e12):
                                         # such formulas do not reproduce in float64, where FGP works
    model_selection="best",              # irrelevant here: the whole front is exported
)

SMOKE_OPERON = dict(population_size=100, pool_size=100, generations=5)
SMOKE_PYSR = dict(niterations=2, maxsize=20, populations=4)


# ============================================================
# Data
# ============================================================
def dataset_info(name: str):
    """Return (kind, sigma): Friedman names carry sigma (friedman_additive_n-50_sigma-1.0);
    any other name is a real dataset with a stored test split."""
    m = re.search(r"sigma-([0-9.]+)", name)
    if m is None:
        return "real", REAL_SIGMA
    kind = "additive" if "additive" in name else "standard"
    return kind, float(m.group(1))


def find_data_dir(explicit: str | None) -> Path:
    """Data shared by every system: code/SR_population_model/ unless --data-dir is given."""
    return Path(explicit) if explicit else POP


def load_split(data_dir: Path, name: str, part: str = "train"):
    """Columns x1..xk + target; k is read from the file."""
    df = pd.read_csv(data_dir / f"{name}_{part}.csv")
    cols = sorted((c for c in df.columns if re.fullmatch(r"x\d+", c)), key=lambda c: int(c[1:]))
    return df[cols].to_numpy(float), df["target"].to_numpy(float)


def xnames(k: int):
    """Variable names inside expressions (X1..Xk, as in expressions.txt)."""
    return [f"X{i}" for i in range(1, k + 1)]


def friedman_test_set(kind: str, n: int = TEST_N, seed: int = TEST_SEED):
    """Same draws as operon_formatting.generate_friedman*_test(n, noiselvl=0, seed=24)."""
    X = np.random.RandomState(seed).rand(n, N_FEATURES)
    if kind == "additive":
        y = (0.1 * np.exp(4 * X[:, 0]) + 4 / (1 + np.exp(-20 * (X[:, 1] - 0.5)))
             + 3 * X[:, 2] + 2 * X[:, 3] + X[:, 4])
    else:
        y = (10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * np.square(X[:, 2] - 0.5)
             + 10 * X[:, 3] + 5 * X[:, 4])
    return X, y


def check_test_set(kind: str, X: np.ndarray, y: np.ndarray, project_root: Path) -> str:
    """Compare with the library generator (which writes a .csv.gz to cwd, hence the temp dir)."""
    import importlib
    if str(project_root) not in sys.path:   # a script run by path does not see the project folder
        sys.path.insert(0, str(project_root))
    of = None
    for mod in ("emergentSR.operon_formatting",):
        try:
            cand = importlib.import_module(mod)
        except Exception:
            continue
        if hasattr(cand, "generate_friedman_test"):
            of = cand
            break
    if of is None:
        return "skipped (emergentSR generators not importable)"
    gen = of.generate_friedman_nonlin_additive_test if kind == "additive" else of.generate_friedman_test
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            df = gen(n=len(y), noiselvl=0)
        finally:
            os.chdir(cwd)
    if not (np.allclose(df[XCOLS].to_numpy(float), X) and np.allclose(df["target"].to_numpy(float), y)):
        raise RuntimeError(f"rebuilt test set differs from {of.__name__}")
    return f"identical to {of.__name__}"


# ============================================================
# Expression strings: the same parser settings as operon_formatting.parse_operon_expression
# ============================================================
_FUNCS = {"sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "log": sp.log,
          "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs}
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


def parse_expression(s: str, k: int) -> sp.Expr:
    syms = {n: sp.Symbol(n, real=True) for n in xnames(k)}   # real inputs, as in the pruning pipeline
    return parse_expr(s, local_dict={**_FUNCS, **syms}, transformations=_TRANSFORMS, evaluate=True)


PERTURB, UNSTABLE_TOL = 1e-15, 1e-6   # relative input perturbation; relative MSE change flagged as unstable


def compile_string(s: str, k: int):
    return sp.lambdify([sp.Symbol(n, real=True) for n in xnames(k)], parse_expression(s, k),
                       modules=[{"Abs": np.abs}, "numpy"])


def mse(f, X: np.ndarray, y: np.ndarray) -> float:
    with np.errstate(all="ignore"):
        yhat = np.broadcast_to(np.asarray(f(*X.T), dtype=float), y.shape)
        return float(np.mean((yhat - y) ** 2))


def mse_of_string(s: str, X: np.ndarray, y: np.ndarray) -> float:
    return mse(compile_string(s, X.shape[1]), X, y)


# ============================================================
# Backends: each returns (rows, info); rows = [{expression, complexity, loss_mse}]
# ============================================================
def run_operon(X, y, sigma, seed, threads, smoke, raw_path: Path):
    import pyoperon as op
    from pyoperon.sklearn import SymbolicRegressor

    cfg = dict(OPERON_CFG, **(SMOKE_OPERON if smoke else {}))
    reg = SymbolicRegressor(**cfg, uncertainty=[float(sigma)], random_state=int(seed), n_threads=int(threads))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # pyoperon warns whenever uncertainty == [1]
        # float32: pyoperon 0.6.2 fails in FitLeastSquares with float64 targets
        reg.fit(X.astype(np.float32), y.astype(np.float32))

    n = len(y)
    rows = []
    for m in reg.pareto_front_:
        nll = float(m["objective_values"][0])
        rows.append(dict(
            expression=op.InfixFormatter.Format(m["tree"], reg.variables_, OPERON_FORMAT_DIGITS),
            complexity=int(m["length"]),
            # NLL = n/2 log(2 pi sigma^2) + SSE / (2 sigma^2)  ->  MSE
            loss_mse=2 * sigma**2 * (nll - 0.5 * n * np.log(2 * np.pi * sigma**2)) / n,
            nll=nll,
        ))
    pd.DataFrame(rows).to_csv(raw_path.with_suffix(".csv"), index=False)
    info = dict(pyoperon_version=_version("pyoperon"),
                generations=int(reg.stats_["generations"]),
                settings={k: v for k, v in cfg.items()})
    return rows, info


def run_pysr(X, y, seed, smoke, deterministic, timeout, maxsize, raw_dir: Path, run_id: str, niterations=None,
             precision=None):
    from pysr import PySRRegressor

    cfg = dict(PYSR_CFG, **(SMOKE_PYSR if smoke else {}))
    if maxsize is not None:
        cfg["maxsize"] = int(maxsize)
    if niterations is not None:
        cfg["niterations"] = int(niterations)
    if precision is not None:
        cfg["precision"] = int(precision)
    par = dict(parallelism="serial", deterministic=True) if deterministic else dict(parallelism="multithreading")
    model = PySRRegressor(**cfg, **par, random_state=int(seed), timeout_in_seconds=timeout,
                          output_directory=str(raw_dir), run_id=run_id, progress=False, verbosity=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*random_state.*deterministic.*")  # known: multithreading
        warnings.filterwarnings("ignore", message=".*large maxsize.*")                # known: maxsize = 100
        model.fit(X, y, variable_names=xnames(X.shape[1]))

    rows = pysr_rows(model.equations_)
    info = dict(pysr_version=_version("pysr"), run_id=run_id,
                settings={k: v for k, v in {**cfg, **par}.items() if k != "extra_sympy_mappings"})
    return rows, info


class _PySRToInfix(ast.NodeTransformer):
    """Rename PySR's custom operators into the vocabulary of parse_operon_expression, leaving
    every other node (and every constant) exactly as PySR wrote it."""
    PLAIN = {"sin", "cos", "exp"}

    @staticmethod
    def _call(name, *args):
        return ast.Call(func=ast.Name(name, ast.Load()), args=list(args), keywords=[])

    def visit_Call(self, node):
        if node.keywords:
            raise ValueError("keyword arguments in PySR equation")
        a = [self.visit(arg) for arg in node.args]      # the function name itself is checked below
        node.args = a
        f = node.func.id if isinstance(node.func, ast.Name) else None
        if f == "powabs" and len(a) == 2:
            return ast.BinOp(self._call("abs", a[0]), ast.Pow(), a[1])
        if f == "sqrtabs" and len(a) == 1:
            return self._call("sqrt", self._call("abs", a[0]))
        if f == "logabs" and len(a) == 1:
            return self._call("log", self._call("abs", a[0]))
        if f == "square" and len(a) == 1:
            return ast.BinOp(a[0], ast.Pow(), ast.Constant(2))
        if f in self.PLAIN and len(a) == 1:
            return node
        raise ValueError(f"unexpected function {f!r}")

    def visit_Name(self, node):
        if not re.fullmatch(r"X\d+", node.id):
            raise ValueError(f"unexpected name {node.id!r}")
        return node


def pysr_equation_to_infix(eq: str) -> str:
    """PySR equation string (Julia infix, e.g. 'sqrtabs(X1 * -0.5) + powabs(X2, 1.3)') ->
    'sqrt(abs(X1 * -0.5)) + abs(X2) ** 1.3'. No SymPy evaluation, so nothing is expanded
    or distributed and the constants are PySR's own (shortest round-trip repr)."""
    tree = _PySRToInfix().visit(ast.parse(str(eq).strip(), mode="eval"))
    return ast.unparse(ast.fix_missing_locations(tree))


def pysr_rows(eq_df: pd.DataFrame):
    """Rows from PySR's equations_ (columns equation/complexity/loss) or hall_of_fame.csv
    (Equation/Complexity/Loss)."""
    df = eq_df.rename(columns={"Equation": "equation", "Complexity": "complexity", "Loss": "loss"})
    rows = []
    for r in df.itertuples():
        try:
            expr = pysr_equation_to_infix(r.equation)
        except (SyntaxError, ValueError) as err:
            warnings.warn(f"skipped PySR equation at complexity {r.complexity}: {err}")
            continue
        rows.append(dict(expression=expr, complexity=int(r.complexity), loss_mse=float(r.loss)))
    return rows


def pysr_rows_from_saved(src_dir: Path, name: str, seed: int):
    """Latest saved PySR run for (dataset, seed) under <src_dir>/pysr_runs/."""
    runs = sorted(Path(src_dir, "pysr_runs").glob(f"{name}_seed{seed}_*"))
    runs = [r for r in runs if re.fullmatch(rf"{re.escape(name)}_seed{seed}_\d{{8}}-\d{{6}}", r.name)
            and (r / "hall_of_fame.csv").exists()]
    if not runs:
        return None, None
    rows = pysr_rows(pd.read_csv(runs[-1] / "hall_of_fame.csv"))
    return rows, dict(source=str(runs[-1]), pysr_version=_version("pysr"))


def _version(pkg: str) -> str:
    try:
        from importlib.metadata import version
        return version(pkg)
    except Exception:
        return "unknown"


# ============================================================
# Driver
# ============================================================
def run(backend: str, datasets=None, seeds=(1,), data_dir=None, out_dir=None, threads=None,
        smoke=False, deterministic=False, timeout=None, maxsize=None, niterations=None, precision=None,
        check=True, reexport_from=None, redo=False):
    """reexport_from (pysr only): rebuild the fronts from the saved hall_of_fame.csv files of an
    earlier output folder instead of running PySR again."""
    if reexport_from is not None and backend != "pysr":
        raise ValueError("--reexport applies to the pysr backend only")
    if isinstance(datasets, str):
        datasets = [datasets]
    datasets = [x for d in (datasets or DEFAULT_DATASETS) for x in (REAL_DATASETS if d == "real" else [d])]
    if smoke and datasets == DEFAULT_DATASETS:
        datasets = datasets[:1]
    data_dir = find_data_dir(data_dir)
    out = (Path(out_dir) if out_dir else data_dir / backend / "_runs") / ("smoke" if smoke else "")
    raw = out / f"{backend}_runs"
    raw.mkdir(parents=True, exist_ok=True)
    pop_root = (out / "populations") if smoke else (data_dir / backend)
    log_file = out / f"run_log_{backend}.jsonl"
    threads = threads or os.cpu_count() or 1

    def pop_file(name):
        return pop_root / name / "expressions.txt"

    done = set()
    for name in datasets:
        fp = pop_file(name)
        if not fp.exists():
            continue
        old = pd.read_csv(fp)
        if redo:   # drop the requested (dataset, seed) fronts, keep a timestamped backup in _runs/
            tags = {f"{name}/{backend}_seed{s}.csv" for s in seeds}
            hit = old.filename.isin(tags)
            if hit.any():
                bak = out / f"{name}_expressions.txt.bak-{time.strftime('%Y%m%d-%H%M%S')}"
                old.to_csv(bak, index=False)
                old = old[~hit]
                old.to_csv(fp, index=False)
                print(f"[{backend}] --redo: removed {int(hit.sum())} rows of {name}; previous file saved as {bak}")
        done |= set(old.filename)

    for name in datasets:
        real = dataset_info(name)[0] == "real"
        for f in [f"{name}_train.csv"] + ([f"{name}_test.csv"] if real else []):
            if not (data_dir / f).exists():
                hint = "  (run prepare_real_data.py first)" if real else ""
                raise FileNotFoundError(f"{data_dir / f}{hint}")
    print(f"[{backend}] data: {data_dir.resolve()}  ->  {pop_root.resolve()}/<dataset>/expressions.txt")

    for name in datasets:
        kind, sigma = dataset_info(name)
        X, y = load_split(data_dir, name, "train")
        if kind == "real":   # held-out split; MSE_test is then the noisy test MSE
            Xte, yte = load_split(data_dir, name, "test")
            test_check = "stored split"
        else:                # noiseless Friedman test set, as in the pruning pipeline
            Xte, yte = friedman_test_set(kind)
            test_check = check_test_set(kind, Xte, yte, data_dir.resolve().parent) if check else "not run"

        for seed in seeds:
            tag = f"{name}/{backend}_seed{seed}.csv"
            if tag in done:
                print(f"  skip {tag} (already in {pop_file(name)})")
                continue
            print(f"  run  {tag}  (n={len(y)}, p={X.shape[1]}, sigma={sigma}) ...", flush=True)
            t0 = time.time()
            if backend == "operon":
                rows, info = run_operon(X, y, sigma, seed, threads, smoke, raw / f"{name}_seed{seed}")
            elif reexport_from is not None:
                rows, info = pysr_rows_from_saved(Path(reexport_from), name, seed)
                if rows is None:
                    print(f"       no saved PySR run in {reexport_from}; skipped")
                    continue
            else:
                run_id = f"{name}_seed{seed}_{time.strftime('%Y%m%d-%H%M%S')}"
                rows, info = run_pysr(X, y, seed, smoke, deterministic, timeout, maxsize, raw, run_id,
                                      niterations, precision)
            wall = time.time() - t0

            # MSEs from the exported string, i.e. what the pruning pipeline will parse.
            # perturb_sens: relative change of the training MSE when the inputs move by 1e-15
            # (relative); formulas above UNSTABLE_TOL cannot be evaluated reproducibly.
            out_rows = []
            for r in rows:
                f = compile_string(r["expression"], X.shape[1])
                mtr, mte = mse(f, X, y), mse(f, Xte, yte)
                sens = abs(mse(f, X * (1 + PERTURB), y) - mtr) / mtr if np.isfinite(mtr) and mtr > 0 else np.nan
                rel = (abs(mtr - r["loss_mse"]) / r["loss_mse"]
                       if np.isfinite(mtr) and np.isfinite(r["loss_mse"]) and r["loss_mse"] > 0 else np.nan)
                out_rows.append(dict(filename=tag, MSE_train=mtr, MSE_test=mte, expression=r["expression"],
                                     complexity=r["complexity"], backend_loss_mse=r["loss_mse"],
                                     backend=backend, seed=seed, export_rel_err=rel,
                                     perturb_sens=sens, unstable=bool(sens > UNSTABLE_TOL)))
            df = pd.DataFrame(out_rows).sort_values("complexity")
            fp = pop_file(name)
            fp.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(fp, mode="a", header=not fp.exists(), index=False)

            mismatch = df.export_rel_err > 1e-3
            unexplained = int((mismatch & ~df.unstable).sum())
            if unexplained:
                warnings.warn(f"{tag}: {unexplained} exported strings do not reproduce the backend loss and are "
                              f"not unstable; inspect before pruning")
            max_rel = float(df.export_rel_err.max())
            entry = dict(dataset=name, seed=seed, backend=backend, n_train=len(y), sigma=sigma,
                         front_size=len(df), wall_s=round(wall, 1), export_max_rel_err=max_rel,
                         n_mismatch=int(mismatch.sum()), n_unstable=int(df.unstable.sum()),
                         n_unexplained_mismatch=unexplained,
                         test_set=test_check, smoke=smoke, python=platform.python_version(), **info)
            with open(log_file, "a") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
            print(f"       front {len(df)}  unstable {int(df.unstable.sum())}  "
                  f"mismatch {int(mismatch.sum())} (unexplained {unexplained})  wall {wall:.0f}s  test set: {test_check}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["operon", "pysr"], required=True)
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="default: the six Friedman datasets; 'real' = the three real datasets")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--data-dir", default=None, help="default: code/SR_population_model")
    ap.add_argument("--out-dir", default=None,
                    help="raw runs + log (default: code/SR_population_model/<backend>/_runs)")
    ap.add_argument("--threads", type=int, default=None, help="operon only; PySR uses all cores")
    ap.add_argument("--smoke", action="store_true", help="tiny run on the first dataset, to check the install")
    ap.add_argument("--deterministic", action="store_true", help="pysr only: serial, bit-reproducible, slower")
    ap.add_argument("--timeout", type=int, default=None, help="pysr only: seconds per run")
    ap.add_argument("--maxsize", type=int, default=None, help="pysr only: override maxsize (default 100)")
    ap.add_argument("--niterations", type=int, default=None, help="pysr only: override niterations (default 1000)")
    ap.add_argument("--precision", type=int, choices=[32, 64], default=None,
                    help="pysr only: floating-point precision of the search (default 64)")
    ap.add_argument("--no-check", action="store_true", help="skip the test-set cross-check")
    ap.add_argument("--reexport", default=None, metavar="DIR",
                    help="pysr only: rebuild fronts from DIR/pysr_runs/*/hall_of_fame.csv, no new search")
    ap.add_argument("--redo", action="store_true",
                    help="rerun the requested datasets/seeds even if already in their population file "
                         "(their old rows are removed; a .bak copy is kept in the runs folder)")
    a = ap.parse_args(argv)
    run(a.backend, datasets=a.datasets, seeds=a.seeds, data_dir=a.data_dir, out_dir=a.out_dir,
        threads=a.threads, smoke=a.smoke, deterministic=a.deterministic, timeout=a.timeout,
        maxsize=a.maxsize, niterations=a.niterations, precision=a.precision, check=not a.no_check,
        reexport_from=a.reexport, redo=a.redo)


if __name__ == "__main__":
    main()
