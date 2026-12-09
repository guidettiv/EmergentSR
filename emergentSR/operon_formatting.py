"""
operon_formatting.py
====================

From SR population files to sympy models for the pruning library.

read_sr_population_file
    one population (Pareto front) per file: filename, MSE_train, MSE_test, expression, ...
create_friedman_operon_model_from_string, create_model_from_string
    parse an Operon expression, fold pure-constant arithmetic, rewrite
    exp(c + f(x)) as exp(c) exp(f(x)), and turn every remaining numeric leaf into its
    own parameter (occurrence-wise), initialised at the SR value. Structural numbers
    (|v| in {0, 1, 2, 3, 1/2, 1/3, 2/3}) stay numbers. Inputs are declared nonnegative
    when the data allow it, so that sympy simplifies absolute values of inputs.
generate_friedman_test, generate_friedman_nonlin_additive_test
    noiseless 1000-point Friedman test sets (seed 24).

A negative numeric base raised to a symbolic exponent is left untouched and reported as
a warning (the term is undefined on real data, as in Operon).
"""

import sympy as sp
import pandas as pd
import numpy as np
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)


LAMBDA_MODULES = [{"Abs": np.abs, "abs": np.abs}, "numpy"]


# ============================================================
# 0) Allowed functions + parsing transforms
# ============================================================

ALLOWED_FUNCS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
    "abs": sp.Abs,  # Operon often writes abs(...)
    "sign": sp.sign,
    "pow": sp.Pow,
}

TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


# ============================================================
# 0a) Protected structural values (Bug 3: protect by value, not type)
# ============================================================

# Small integers (structural powers, the +-1 in (...-1)**2, sign flips) plus
# simple rational root exponents that sqrt/cbrt decay into under evalf.
PROTECTED_VALUES = (
    -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0,
    0.5, -0.5,
    1.0 / 3.0, -1.0 / 3.0,
    2.0 / 3.0, -2.0 / 3.0,
)

PROTECT_TOL = 1e-9


def _is_protected_value(num, protected_values=PROTECTED_VALUES, tol=PROTECT_TOL):
    """True if ``num`` is within ``tol`` of any protected structural value."""
    try:
        v = float(num)
    except (TypeError, ValueError):
        return False
    return any(abs(v - pv) < tol for pv in protected_values)


# ============================================================
# 0b) Targeted exponential normalization (Bug 2 / problem 2)
# ============================================================

def _normalize_exponentials(expr: sp.Expr, xs) -> sp.Expr:
    """
    Pull constant additive terms out of every ``exp`` argument:

        exp(const + var)  ->  exp(const) * exp(var)

    ``exp(const)`` with a Float constant auto-evaluates to a number, so the
    constant folds into the surrounding multiplicative coefficient.  This
    removes the redundant additive-inside-exp parameter (only the product of
    the leading coefficient and ``exp(const)`` is identifiable).

    Done as a targeted recursion rather than ``sp.expand`` / ``expand_power_exp``
    so it never distributes ``(...)**2`` style structure and cannot blow up on
    the large nested Operon expressions.

    Only constants additive *at the top level of an exp argument* are pulled;
    arguments that fully contain a variable (e.g. ``C*sin(C*x + x)``) are left
    untouched.
    """
    xset = set(xs)

    def is_var(term):
        return bool(term.free_symbols & xset)

    def rec(e):
        if e.is_Atom:
            return e
        e = e.func(*[rec(a) for a in e.args])
        if e.func is sp.exp:
            arg = e.args[0]
            if arg.is_Add:
                const_part = sp.Add(*[t for t in arg.args if not is_var(t)])
                if const_part != sp.S.Zero:
                    var_part = sp.Add(*[t for t in arg.args if is_var(t)])
                    # exp(const_part) auto-evaluates when const_part is a Float.
                    return sp.exp(const_part) * sp.exp(var_part)
        return e

    return rec(expr)


# ============================================================
# 0c) Numeric-base power rewriting (Bug 1: guard on positive base)
# ============================================================

def _rewrite_numeric_powers_to_exp(expr: sp.Expr, warnings=None) -> sp.Expr:
    """
    Recursively convert ``positive_numeric_base ** symbolic_expr`` to
    ``exp(log(base) * symbolic_expr)``.

    This collapses near-singular parametrizations such as
    ``abs(-654.6) ** ((3693.6 - X1) / 7671.4)`` (two entangled numeric
    constants) into a single log-scale coefficient inside ``exp``, keeping the
    Fisher information matrix well-conditioned.

    Bug 1 fix
    ---------
    The rewrite fires only when ``base.is_positive``.  A *negative* numeric
    base raised to a symbolic exponent would produce a complex ``log`` (e.g.
    ``log(-654.5) = 6.48 + i*pi``).  Such a term is
    already complex / NaN on real data (Operon's ``pow`` returns NaN there), so
    it is left untouched and a warning is recorded instead of corrupting the
    expression with an imaginary part.
    """
    if expr.is_Atom:
        return expr

    new_args = [_rewrite_numeric_powers_to_exp(a, warnings) for a in expr.args]
    expr = expr.func(*new_args)

    if isinstance(expr, sp.Pow):
        base, exponent = expr.args
        if base.is_Number and not exponent.is_Number:
            if base.is_positive:
                inner = sp.simplify(sp.log(base) * exponent).evalf()
                return sp.exp(inner)
            elif base.is_negative:
                msg = (
                    f"negative numeric base {base} raised to a symbolic "
                    f"exponent ({exponent}); left untouched "
                    f"(complex / NaN on real data)."
                )
                if warnings is not None:
                    warnings.append(msg)
                else:
                    print(msg)

    return expr


# ============================================================
# 1) Parse Operon-style expression -> SymPy
# ============================================================

def parse_operon_expression(expr_str: str, x_symbols: dict) -> sp.Expr:
    """
    Parse an Operon-style expression into a SymPy expression.

    ``evaluate=True`` so SymPy immediately simplifies purely-numeric
    sub-expressions such as ``abs(-654.58997) -> 654.58997`` before any further
    processing.

    x_symbols maps names appearing in the expression to SymPy symbols, e.g.
        {"X1": x1, "X2": x2, ...}
    """
    local_dict = {**ALLOWED_FUNCS, **x_symbols}
    return parse_expr(
        expr_str,
        local_dict=local_dict,
        transformations=TRANSFORMS,
        evaluate=True,
    )


# ============================================================
# 2) Dataset -> (x_tuple, y)
# ============================================================

def extract_xy_from_dataset(dataset: pd.DataFrame, x_cols, y_col="target"):
    """Extract x_tuple (one array per input) and target vector y."""
    missing_x = [c for c in x_cols if c not in dataset.columns]
    if missing_x:
        raise ValueError(f"Missing input columns in dataset: {missing_x}")

    if y_col not in dataset.columns:
        raise ValueError(
            f"Target column {y_col!r} not found. "
            f"Available columns are: {list(dataset.columns)}"
        )

    X = dataset[x_cols].to_numpy(dtype=float)
    y = dataset[y_col].to_numpy(dtype=float)

    x_tuple = tuple(X[:, i] for i in range(X.shape[1]))
    return x_tuple, y


# ============================================================
# 3) Occurrence-wise constant -> parameter replacement (Bug 2 + Bug 3)
# ============================================================

def replace_numeric_constants_occurrencewise(
    expr: sp.Expr,
    prefix="C",
    protected_values=PROTECTED_VALUES,
    protect_tol=PROTECT_TOL,
):
    """
    Replace every (non-protected) numeric leaf with its OWN free parameter.

    Identical numeric values appearing in
    different structural slots become *different* parameters.  This avoids
    silently coupling unrelated coefficients (the ``C0*x1 + C0*x2`` artifact)
    and is the correct behaviour for an identifiability / pruning analysis.

    Protection (Bug 3)
    ------------------
    A numeric leaf is left untouched (not parametrized) when its value is within
    ``protect_tol`` of a protected structural value (small integers and simple
    rational root exponents).  After ``evalf`` these are all Floats, so the test
    is by value, not by SymPy type.

    Parameters are numbered ``C0, C1, ...`` in deterministic traversal order.

    Returns
    -------
    new_expr, params, init_map
    """
    counter = {"i": 0}
    params = []
    init_vals = []

    def rec(e):
        # Numeric leaves: Float / Integer / Rational only (not pi, E, I, ...).
        if isinstance(e, (sp.Float, sp.Integer, sp.Rational)):
            if _is_protected_value(e, protected_values, protect_tol):
                return e
            p = sp.Symbol(f"{prefix}{counter['i']}", real=True)
            counter["i"] += 1
            params.append(p)
            init_vals.append(float(e))
            return p
        if e.is_Atom:
            return e
        return e.func(*[rec(a) for a in e.args])

    new_expr = rec(expr)
    init_map = {p: v for p, v in zip(params, init_vals)}
    return new_expr, params, init_map


# ============================================================
# 4) Main create_model_from_string
# ============================================================

def create_model_from_string(
    dataset: pd.DataFrame,
    expr_str: str,
    x_cols=None,
    y_col="target",
    expr_var_names=None,
    reparametrize_constants=True,
    const_prefix="C",
    variable_assumption="nonnegative",
    true_model_kind=None,
    normalize_exponentials=True,
    simplify_before_extraction=True,
    rewrite_numeric_powers=True,
    return_warnings=False,
):
    """
    Build a pruning-compatible SymPy model from an Operon expression string.

    Pre-processing pipeline (in order)
    ----------------------------------
    1. Parse (``evaluate=True``) with the requested variable assumption.
       ``nonnegative`` collapses trivial ``Abs`` / ``sqrt(Abs(...))`` on
       nonnegative-variable interiors.
    2. ``_normalize_exponentials`` (if enabled): pull additive constants out of
       exp arguments so they fold into multiplicative coefficients.
    3. ``simplify().evalf()`` (if enabled): fold all pure-constant arithmetic to
       single floats and tidy algebraic structure.
    4. ``_rewrite_numeric_powers_to_exp`` (if enabled): collapse
       positive-numeric-base symbolic powers into ``exp(log(base)*...)``;
       warn (and skip) on negative bases.
    5. Occurrence-wise constant extraction with value-based protection.

    Returns
    -------
    x_tuple, y, model_sym, xs, params, f_true, y_true, model_func, init_map
        (plus ``warnings`` appended at the end if ``return_warnings=True``)
    """
    if x_cols is None:
        x_cols = [c for c in dataset.columns if c != y_col]
    x_cols = list(x_cols)

    if expr_var_names is None:
        expr_var_names = [f"X{i + 1}" for i in range(len(x_cols))]
    else:
        expr_var_names = list(expr_var_names)

    if len(x_cols) != len(expr_var_names):
        raise ValueError(
            "x_cols and expr_var_names must have the same length. "
            f"Got len(x_cols)={len(x_cols)} and "
            f"len(expr_var_names)={len(expr_var_names)}."
        )

    if variable_assumption == "positive":
        xs = [sp.Symbol(c, positive=True) for c in x_cols]
    elif variable_assumption == "nonnegative":
        xs = [sp.Symbol(c, nonnegative=True) for c in x_cols]
    elif variable_assumption == "real":
        xs = [sp.Symbol(c, real=True) for c in x_cols]
    else:
        raise ValueError(
            "variable_assumption must be one of: "
            "'real', 'positive', 'nonnegative'."
        )

    x_symbols = dict(zip(expr_var_names, xs))
    warnings = []

    # Step 1: parse.
    model_sym = parse_operon_expression(expr_str, x_symbols=x_symbols)

    # Step 2: pull additive constants out of exp arguments.
    if normalize_exponentials:
        model_sym = _normalize_exponentials(model_sym, xs)

    # Step 3: algebraic simplification + numeric folding.
    if simplify_before_extraction:
        model_sym = sp.simplify(model_sym).evalf()

    # Step 4: collapse positive-numeric-base symbolic powers (warn on negative).
    if rewrite_numeric_powers:
        model_sym = _rewrite_numeric_powers_to_exp(model_sym, warnings=warnings)

    params = []
    init_map = {}

    # Step 5: occurrence-wise constant extraction.
    if reparametrize_constants:
        model_sym, params, init_map = replace_numeric_constants_occurrencewise(
            model_sym,
            prefix=const_prefix,
        )

    x_tuple, y = extract_xy_from_dataset(dataset, x_cols=x_cols, y_col=y_col)

    if params:
        model_func = sp.lambdify(
            tuple(params) + tuple(xs), model_sym, modules=LAMBDA_MODULES,
        )
    else:
        model_func = sp.lambdify(tuple(xs), model_sym, modules=LAMBDA_MODULES)

    if true_model_kind is None:
        f_true, y_true = None, None
    else:
        f_true = friedman_true_model(true_model_kind, xs)
        f_true_func = sp.lambdify(tuple(xs), f_true, modules=LAMBDA_MODULES)
        y_true = np.asarray(f_true_func(*x_tuple), dtype=float)

    if warnings:
        for w in warnings:
            print(w)

    result = (x_tuple, y, model_sym, xs, params, f_true, y_true, model_func, init_map)
    if return_warnings:
        return result + (warnings,)
    return result


# ============================================================
# 4b) Convenience wrapper for Friedman / Operon files
# ============================================================

def create_friedman_operon_model_from_string(
    dataset: pd.DataFrame,
    expr_str: str,
    n_features=10,
    y_col="target",
    reparametrize_constants=True,
    const_prefix="C",
    true_model_kind=None,
    variable_assumption="nonnegative",
    normalize_exponentials=True,
    simplify_before_extraction=True,
    rewrite_numeric_powers=True,
    return_warnings=False,
):
    """
    Convenience wrapper for the Friedman files.

    Assumes:
        dataframe columns: x1, x2, ..., x10, target
        expression vars:   X1, X2, ..., X10

    Defaults to ``variable_assumption="nonnegative"`` because the Friedman
    inputs live in [0, 1].
    """
    x_cols = [f"x{i}" for i in range(1, n_features + 1)]
    expr_var_names = [f"X{i}" for i in range(1, n_features + 1)]

    return create_model_from_string(
        dataset=dataset,
        expr_str=expr_str,
        x_cols=x_cols,
        y_col=y_col,
        expr_var_names=expr_var_names,
        reparametrize_constants=reparametrize_constants,
        const_prefix=const_prefix,
        variable_assumption=variable_assumption,
        true_model_kind=true_model_kind,
        normalize_exponentials=normalize_exponentials,
        simplify_before_extraction=simplify_before_extraction,
        rewrite_numeric_powers=rewrite_numeric_powers,
        return_warnings=return_warnings,
    )


# ============================================================
# 5) Robust numeric evaluation + diagnostics
# ============================================================

def robust_eval_lambdified(f, X, theta=None):
    """Evaluate a lambdified function on matrix X; failed entries become NaN."""
    X = np.asarray(X, dtype=float)
    cols = [X[:, j] for j in range(X.shape[1])]

    if theta is None:
        out = f(*cols)
    else:
        out = f(*tuple(theta), *cols)

    arr = np.asarray(out)

    if arr.shape == ():
        return np.full(X.shape[0], float(arr), dtype=float)

    if arr.dtype != object:
        arr = np.asarray(arr, dtype=float)
        if arr.size == 1:
            return np.full(X.shape[0], float(arr.ravel()[0]), dtype=float)
        return arr.ravel()

    y = np.full(arr.shape, np.nan, dtype=float)

    bad = 0
    it = np.nditer(arr, flags=["multi_index", "refs_ok"], op_flags=["readonly"])
    for v in it:
        val = v.item()
        idx = it.multi_index
        try:
            y[idx] = float(val)
        except Exception:
            try:
                y[idx] = float(sp.N(val))
            except Exception as e2:
                bad += 1
                if bad <= 5:
                    print(
                        f"[robust_eval] failed at {idx}: "
                        f"type={type(val)} value={val}\n  err={e2}"
                    )

    if bad > 0:
        print(f"[robust_eval] total failed points: {bad}/{arr.size}")

    if y.size == 1:
        return np.full(X.shape[0], float(y.ravel()[0]), dtype=float)

    return y.ravel()


def eval_model(model_func, x_tuple, params=None, theta=None):
    """Correct calling convention for model_func."""
    if params is None or len(params) == 0:
        return np.asarray(model_func(*x_tuple))
    if theta is None:
        raise ValueError("theta must be provided when params are present.")
    return np.asarray(model_func(*tuple(theta), *x_tuple))


def init_from_map(params, init_map, fallback=np.nan):
    """Return a parameter vector ordered like ``params`` using ``init_map``."""
    return np.array([init_map.get(p, fallback) for p in params], dtype=float)


# ============================================================
# 6) Direct parse without reparametrization (for comparison)
# ============================================================

def parse_direct(expr_str, x_cols, expr_var_names=None, variable_assumption="real"):
    """
    Directly parse an expression without replacing numeric constants.

    Uses ``evaluate=False`` so the parsed expression keeps the original
    structure, making the numeric comparison meaningful.
    """
    x_cols = list(x_cols)

    if expr_var_names is None:
        expr_var_names = x_cols
    else:
        expr_var_names = list(expr_var_names)

    if len(x_cols) != len(expr_var_names):
        raise ValueError("x_cols and expr_var_names must have the same length.")

    if variable_assumption == "positive":
        xs = [sp.Symbol(c, positive=True) for c in x_cols]
    elif variable_assumption == "nonnegative":
        xs = [sp.Symbol(c, nonnegative=True) for c in x_cols]
    elif variable_assumption == "real":
        xs = [sp.Symbol(c, real=True) for c in x_cols]
    else:
        raise ValueError(
            "variable_assumption must be one of: "
            "'real', 'positive', 'nonnegative'."
        )

    x_symbols = dict(zip(expr_var_names, xs))
    local = {**ALLOWED_FUNCS, **x_symbols}

    e = parse_expr(
        expr_str, local_dict=local, transformations=TRANSFORMS, evaluate=False,
    )
    f = sp.lambdify(tuple(xs), e, modules=LAMBDA_MODULES)
    return e, xs, f


def compare_original_vs_mapped(
    dataset: pd.DataFrame,
    x_cols,
    expr_original: str,
    model_sym_mapped: sp.Expr,
    init_map: dict,
    expr_var_names=None,
    y_col="target",
    nrows=50,
):
    """
    Compare the original expression (parsed directly) against the mapped
    expression with constants substituted back from ``init_map``.

    They should agree numerically up to floating-point tolerance on the data
    domain.  Note: this is a *numeric*
    check at the init values; it cannot detect parameter degeneracy on its own.
    The import pipeline removes structural redundancy up front (constant folding,
    exp normalization, occurrence-wise extraction), so any non-identifiability
    that remains is genuine and is left for the pruning stage.
    """
    x_cols = list(x_cols)

    if expr_var_names is None:
        expr_var_names = [f"X{i + 1}" for i in range(len(x_cols))]

    eA, xsA, fA = parse_direct(
        expr_original,
        x_cols=x_cols,
        expr_var_names=expr_var_names,
        variable_assumption="real",
    )

    eB = model_sym_mapped.xreplace(init_map)
    fB = sp.lambdify(tuple(xsA), eB, modules=LAMBDA_MODULES)

    X = dataset[x_cols].to_numpy(float)[:nrows]

    yA = robust_eval_lambdified(fA, X)
    yB = robust_eval_lambdified(fB, X)

    mask = np.isfinite(yA) & np.isfinite(yB)
    print("finite points:", int(mask.sum()), "/", len(mask))

    if mask.any():
        diffs = np.abs(yA[mask] - yB[mask])
        print("max abs diff:", float(np.max(diffs)))
        print("mean abs diff:", float(np.mean(diffs)))
        print(
            "allclose (1e-9):",
            bool(np.allclose(yA[mask], yB[mask], rtol=1e-9, atol=1e-9)),
        )
    else:
        print("No finite points to compare.")

    print("\nStructural check:")
    print("Abs in original parsed:", bool(eA.has(sp.Abs)))
    print("Abs in mapped expr:    ", bool(model_sym_mapped.has(sp.Abs)))

    return {
        "expr_original_sympy": eA,
        "expr_mapped_back": eB,
        "y_original": yA,
        "y_mapped_back": yB,
        "finite_mask": mask,
    }


# ============================================================
# 7) Read SR population file + misc helpers
# ============================================================

def read_sr_population_file(path, **read_csv_kwargs):
    """Read the population/results file (filename, MSE_train, MSE_test, expression)."""
    return pd.read_csv(path, **read_csv_kwargs)


def count_sympy_nodes(expr):
    """Total number of SymPy nodes (expression complexity)."""
    return 1 + sum(count_sympy_nodes(arg) for arg in getattr(expr, "args", ()))


def friedman_true_model(kind, xs):
    """Symbolic true model for the Friedman case studies."""
    if kind in {"additive", "nonlin_additive", "friedman_additive"}:
        return (
            0.1 * sp.exp(4 * xs[0])
            + 4 / (1 + sp.exp(-20 * (xs[1] - 0.5)))
            + 3 * xs[2]
            + 2 * xs[3]
            + xs[4]
        )

    if kind in {"standard", "friedman", "mars_4_3"}:
        return (
            10 * sp.sin(sp.pi * xs[0] * xs[1])
            + 20 * (xs[2] - 0.5) ** 2
            + 10 * xs[3]
            + 5 * xs[4]
        )

    raise ValueError(
        "Unknown Friedman kind. Use one of: "
        "'additive', 'nonlin_additive', 'friedman_additive', "
        "'standard', 'friedman', 'mars_4_3'."
    )




def generate_friedman_nonlin_additive_test(n, noiselvl,suffix='test',seed=24):
    def inner(X, sigma, name_suffix):
        n = X.shape[0]
        # J.H. Friedman, Multivariate adaptive regression splines
        # 4.2 MARS Modeling on Additive Data
        y_clean = (
            0.1 * np.exp(4 * X[:, 0])
            + 4 / (1 + np.exp(-20 * (X[:, 1] - 0.5)))
            + 3 * X[:, 2]
            + 2 * X[:, 3]
            + 1 * X[:, 4]
        )
        y = y_clean + np.random.randn(n) * sigma
       
        df = pd.DataFrame(
            np.concatenate((X, y.reshape(n, -1)), axis=1)
        )
        df.rename(
            columns={
                0: "x1",
                1: "x2",
                2: "x3",
                3: "x4",
                4: "x5",
                5: "x6",
                6: "x7",
                7: "x8",
                8: "x9",
                9: "x10",
                10: "target",
            },
            inplace=True,
        )
   
        df.to_csv(f"friedman_additive_n-{n}_sigma-{sigma}_{name_suffix}.csv.gz", header=True, index=False, compression="gzip")
        return df
    np.random.seed(seed)
    X_test = np.random.rand(n, 10)
    df=inner(X_test, noiselvl, suffix)
    return df

def generate_friedman_test(n,noiselvl,suffix='test',seed=24):
    def inner(X, sigma, name_suffix):
        n = X.shape[0]
        # J.H. Friedman, Multivariate adaptive regression splines
        # 4.3 A simple function in ten variables
        y_clean = (
            10 * np.sin(np.pi * X[:, 0] * X[:, 1])
            + 20 * np.square(X[:, 2] - 0.5)
            + 10 * X[:, 3]
            + 5 * X[:, 4]
        )
        y = y_clean + np.random.randn(n) * sigma
       
        df = pd.DataFrame(
            np.concatenate((X, y.reshape(n, -1)), axis=1)
        )
        df.rename(
            columns={
                0: "x1",
                1: "x2",
                2: "x3",
                3: "x4",
                4: "x5",
                5: "x6",
                6: "x7",
                7: "x8",
                8: "x9",
                9: "x10",
                10: "target",
            },
            inplace=True,
        )
   
        df.to_csv(f"friedman_sigma-{sigma}_{name_suffix}.csv.gz", header=True, index=False, compression="gzip")
        return df
    
    np.random.seed(seed)
    X_test = np.random.rand(n, 10)
    df=inner(X_test, noiselvl, suffix)
    return df

def compute_operon_original_train_test_mse(row,train,test):

    test_df=test.copy()
    train_df=train.copy()
    test_df.columns=[f"X{i}" for i in range(1, 11)]+['Y']
    train_df.columns=[f"X{i}" for i in range(1, 11)]+['Y']

    # Create symbols
    X = sp.symbols("X1:11")  # X1, X2, ..., X10

    # Optional but recommended: make parsing explicit
    local_dict = {f"X{i}": X[i-1] for i in range(1, 11)}

    expr_str = row["expression"].replace("^", "**")

    from sympy.parsing.sympy_parser import T  # T[:11] = all transformations except rationalize (index 11)

    try:
        expr = sp.parse_expr(expr_str, local_dict=local_dict, transformations="all")
        f = sp.lambdify(X, expr, modules=["numpy"])
    except ValueError:
        expr = sp.parse_expr(expr_str, local_dict=local_dict, transformations=T[:11])
        f = sp.lambdify(X, expr, modules=["numpy"])


    # Evaluate on train_df
    y_pred_train = f(*(train_df[f"X{i}"].to_numpy() for i in range(1, 11)))
    y_pred_test = f(*(test_df[f"X{i}"].to_numpy() for i in range(1, 11)))

    train_mse=np.mean((y_pred_train-train_df['Y'])**2)
    test_mse=np.mean((y_pred_test-test_df['Y'])**2)
    return train_mse, test_mse
