"""
motivating_example.py
================

Motivating example. Data: y = c (x1 - x2) + eps, eps ~ N(0, sigma^2), x1, x2 ~ U[a, b]
(c = 1.25). Expression returned by SR:

    f(x1, x2; theta) = theta1 theta2 x1 + theta3 x2 + exp(theta4 x1) / (x1 + theta5)
                       + theta6 log x1 + theta7 / (1 + exp(x2))

Target of the reduction: theta (x1 - x2), one parameter. FGP runs with the configuration
and the method of ablation_case_studies.py (make_case_config, _run_full_cases).

Usage (paths are resolved from this file)
    python motivating_example.py                                   # one run, x ~ U[1, 10], seed 16
    python motivating_example.py --a 10 --b 12 --seed 0            # another domain
    python motivating_example.py --scan --seeds 0-19 --domains 1:10,1:3,10:12   # outcomes over seeds x domains
Outputs (--out, default results/synthetic/motivating_example/)
    motivating_example_summary_row_<tag>.pdf/.png, motivating_example_history_<tag>.pkl   (single run)
    motivating_example_scan.csv  (one row per run, resumable)                        (--scan)
Interactive version: motivating_example.ipynb.
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")

import sys
import re
import time
import pickle
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = str(next(p for p in Path(HERE).resolve().parents if (p / "code" / "paths.py").exists()))
sys.path.insert(0, os.path.join(_ROOT, "code"))               # paths, emergentSR
sys.path.insert(0, os.path.join(_ROOT, "code", "synthetic"))  # ablation_case_studies
from paths import RESULTS                                    # noqa: E402
from emergentSR.emergent import *                            # noqa: E402,F401,F403
from ablation_case_studies import make_case_config, _run_full_cases   # noqa: E402

DEFAULTS = dict(c=1.25, sigma=0.5, a=1.0, b=10.0, seed=16)


# ============================================================
# The motivating model
# ============================================================
def create_motivating_model(n, sigma, a, b, c=1.25):
    """Data and overparameterised expression (np.random must be seeded). Truth: y = c (x1 - x2) + eps."""
    x = [np.random.uniform(a, b, n), np.random.uniform(a, b, n)]
    xs = [sp.Symbol("x1", positive=True), sp.Symbol("x2", positive=True)]
    params = [sp.Symbol(f"theta{i}", real=True) for i in range(1, 8)]          # theta1 ... theta7
    t1, t2, t3, t4, t5, t6, t7 = params
    f_true = sp.Float(c) * (xs[0] - xs[1])
    y_true = c * (x[0] - x[1])
    y = y_true + np.random.normal(0.0, sigma, size=n)
    model_sym = (t1 * t2 * xs[0] + t3 * xs[1] + sp.exp(t4 * xs[0]) / (xs[0] + t5)
                 + t6 * sp.log(xs[0]) + t7 / (1 + sp.exp(xs[1])))
    return x, y, model_sym, xs, params, f_true, y_true


def setup_start(cfg, sigma, a, b, c):
    """Starting fit, CV, BIC and spectrum, exactly as ablation_case_studies._setup_case."""
    np.random.seed(cfg["seed"])
    x, y, model_sym, xs, params, f_true, y_true = create_motivating_model(cfg["n"], sigma, a, b, c)
    theta_mle, sigma_noise, model_func, jac_funcs = compute_lambdify_and_mle_estimates(
        model_sym, params, xs, x, y, cfg["def_bounds"], cfg["init_loc"], cfg["init_scale"],
        n_starts=cfg["n_starts"], maxiter=cfg["maxiter"],
    )
    guess_cur = [float(t) for t in theta_mle] if isinstance(theta_mle, np.ndarray) else None
    cv0, _ = kfold_cv_mse_for_sympy_model(
        model_sym=model_sym, params=params, xs=xs, x=x, y=y,
        def_bounds=cfg["def_bounds"], init_loc=cfg["init_loc"], init_scale=cfg["init_scale"],
        guess_init=guess_cur, return_se=True, verbose=False,
    )
    bic0 = bic_for_sympy_model(params, model_func, theta_mle, x, y, beta=1)
    df = compute_eigenvecs_eigenvals_and_alignment(
        params, jac_funcs, theta_mle, x, y, sigma_noise, model_func
    ).sort_values(by="ln(lambda)")
    return dict(model_sym=model_sym, params=params, model_func=model_func, jac_funcs=jac_funcs,
                theta=theta_mle, sigma=sigma_noise, df=df, xs=xs, x=x, y=y, y_true=y_true,
                f_true=f_true, cv=cv0, bic=bic0)


# ============================================================
# Outcome of one run
# ============================================================
def classify(expr, xs, params_left):
    """'target' = k (x1 - x2) with one parameter; 'linear2' = th_a x1 + th_b x2 (two parameters, no nuisance);
    'linear_plus' = both inputs linear plus nuisance terms; 'other' otherwise."""
    x1, x2 = xs
    rng = np.random.default_rng(0)
    pts = rng.uniform(1.0, 20.0, size=(6, 2))
    pars = [p for p in expr.free_symbols if str(p).startswith("theta")]
    vals = {p: float(v) for p, v in zip(pars, rng.uniform(0.5, 2.0, len(pars)))}
    f = sp.lambdify((x1, x2), expr.subs(vals), "numpy")
    try:
        r = np.array([f(u, v) / (u - v) if abs(u - v) > 1e-3 else np.nan for u, v in pts], float)
        r = r[np.isfinite(r)]
        if len(pars) == 1 and r.size and np.allclose(r, r[0], rtol=1e-9):
            return "target"
    except Exception:
        pass
    has_nuis = expr.has(sp.log) or expr.has(sp.exp)
    try:
        lin = sp.Poly(sp.expand(expr), x1, x2).total_degree() == 1 if not has_nuis else False
    except sp.PolynomialError:
        lin = False
    if lin and len(pars) == 2:
        return "linear2"
    if expr.has(x1) and expr.has(x2) and has_nuis:
        return "linear_plus"
    return "other"


def run_one(sigma=0.5, a=1.0, b=10.0, seed=16, c=1.25, keep=False):
    """Complete FGP on one dataset. Returns a summary dict (and the run objects if keep)."""
    t0 = time.time()
    cfg = make_case_config(seed)
    st0 = setup_start(cfg, sigma, a, b, c)
    history = init_pruning_history()
    record_snapshot(history, stage="init", action="start", removed_param=None, boundary=None,
                    model_sym=st0["model_sym"], params=st0["params"], theta_mle=st0["theta"],
                    sigma_noise=st0["sigma"], df=st0["df"], x=st0["x"], model_func=st0["model_func"],
                    criterion=cfg["criterion"], criterion_value=st0["cv"],
                    second_crit=cfg["second_crit"], second_crit_value=st0["bic"])
    out = _run_full_cases(st0, cfg, history)
    (ms, pr, mf, th, sg, jf, df, cv, bic, nrem) = out
    th0 = {str(p): float(v) for p, v in zip(st0["params"], st0["theta"])}
    moves = [f"{h.get('removed_param')}->{h.get('boundary')}" for h in history[1:]]
    pred = np.broadcast_to(mf(*(tuple(th) + tuple(st0["x"]))), st0["y_true"].shape)
    pred0 = st0["model_func"](*(tuple(st0["theta"]) + tuple(st0["x"])))
    # relative |theta| difference of the two linear coefficients at the start (identification prescreen)
    k1, k3 = th0["theta1"] * th0["theta2"], th0["theta3"]
    res = dict(seed=seed, a=a, b=b, sigma=sigma, c=c, n=cfg["n"],
               outcome=classify(ms, st0["xs"], pr), n_params=len(pr), final=str(ms),
               final_theta=";".join(f"{v:.5g}" for v in np.asarray(th, float)),
               ident_fired=any("=" in str(h.get("boundary")) or "theta" in str(h.get("boundary")) for h in history[1:]),
               moves=" | ".join(moves),
               start_k1=k1, start_k3=k3,
               start_rel_diff_k=abs(abs(k1) - abs(k3)) / max(abs(k1), abs(k3), 1e-300),
               cv0=st0["cv"], cv=float(cv), bic0=st0["bic"], bic=float(bic),
               mse_true0=float(np.mean((pred0 - st0["y_true"]) ** 2)), mse_true=float(np.mean((pred - st0["y_true"]) ** 2)),
               seconds=round(time.time() - t0, 1))
    return (res, st0, out, history) if keep else res


# ============================================================
# Plotting (data and fits | Fisher spectrum | CV and BIC along the reduction)
# ============================================================
def latex_param_label(s, wrap=True):
    if s is None:
        return ""
    s = str(s).strip()
    if s.startswith("$") and s.endswith("$"):
        s = s[1:-1]
    s = s.replace("-->", r"\rightarrow").replace("->", r"\rightarrow")
    for old, new in {"minus_one": "-1", "plus_one": "1", "zero": "0", "one": "1"}.items():
        s = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])", lambda m, new=new: new, s, flags=re.I)
    s = s.replace("+inf", r"\infty").replace("-inf", r"-\infty")
    s = re.sub(r"(?<![A-Za-z0-9_\\])inf(?![A-Za-z0-9_])", r"\\infty", s)
    s = re.sub(r"=\s*(-?)1\s*\*?\s*(?=theta)", r"=\1", s)       # signed identification: theta1=-1theta3 -> theta1=-theta3
    s = re.sub(r"\btheta_?(\d+)\b", r"\\theta_{\1}", s)
    s = re.sub(r"\bx_?(\d+)\b", r"x_{\1}", s)
    return rf"${s}$" if wrap else s


def move_label(snap):
    rp, bd = snap.get("removed_param"), snap.get("boundary")
    if rp is None:
        return ""
    rp_l = latex_param_label(rp, wrap=False)
    if bd is None:
        return rf"${rp_l}$"
    bd_s = str(bd)
    if "=" in bd_s:
        return rf"${latex_param_label(bd_s, wrap=False)}$"
    return rf"${rp_l} \rightarrow {latex_param_label(bd_s, wrap=False)}$"


def latex_formula(expr, xs):
    names = {s: latex_param_label(str(s), wrap=False) for s in expr.free_symbols if str(s).startswith("theta")}
    names.update({x_: rf"x_{{{i}}}" for i, x_ in enumerate(xs, start=1)})
    rhs = sp.latex(expr, symbol_names=names, fold_short_frac=False, mul_symbol=" ")
    return rf"$f(x_{{1}}, x_{{2}};\theta) = {rhs}$"


def plot_spectrum_waterfall(history, ax, alpha=0.35, linewidth=1.2, fontsize=9, max_labels_per_curve=20):
    lines, labels = [], []
    for t, snap in enumerate(history):
        df = snap.get("df")
        if not isinstance(df, pd.DataFrame) or "ln(lambda)" not in df.columns:
            continue
        vals = np.asarray(df["ln(lambda)"], dtype=float)
        idx = np.arange(len(vals))
        lab = f"{t}:" + (" " + move_label(snap) if snap.get("removed_param") is not None else "")
        (ln,) = ax.plot(idx, vals, alpha=alpha, linewidth=linewidth)
        lines.append(ln); labels.append(lab)
        mp = [latex_param_label(p) for p in df["main_param"].astype(str)]
        ii = list(range(len(vals)))
        if len(ii) > max_labels_per_curve:
            ii = [ii[k] for k in np.linspace(0, len(ii) - 1, max_labels_per_curve).astype(int)]
        for i in ii:
            ax.text(idx[i], vals[i], mp[i], fontsize=fontsize, alpha=min(1.0, alpha + 0.2), ha="left", va="bottom")
    ax.set_xlabel(r"mode index $i$"); ax.set_ylabel(r"$\ln(\lambda_i)$"); ax.set_title("Fisher spectrum")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    if lines:
        ax.legend(lines, labels, fontsize=7, frameon=False, loc="best")


def plot_stepwise_cv_bic(history, ax):
    steps = []
    for s in history:
        try:
            cv, bic = float(s.get("criterion_value")), float(s.get("second_crit_value"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(cv) and np.isfinite(bic):
            steps.append((cv, bic, move_label(s)))
    if len(steps) < 2:
        return
    cvs = np.array([t[0] for t in steps]); bics = np.array([t[1] for t in steps]); labs = [t[2] for t in steps]
    xs_ = np.arange(len(cvs)); ax2 = ax.twinx()
    ax.plot(xs_, cvs, marker="o", color="tab:blue", lw=1.5, label="CV MSE")
    ax2.plot(xs_, bics - bics[0], marker="s", color="tab:red", lw=1.5, label=r"BIC $-$ BIC$_0$")
    ax.set_ylabel("CV MSE", color="tab:blue"); ax2.set_ylabel(r"BIC $-$ BIC$_0$", color="tab:red")
    ax.tick_params(axis="y", labelcolor="tab:blue"); ax2.tick_params(axis="y", labelcolor="tab:red")
    ax.set_xticks(xs_); ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=9)
    ax.set_xlabel("pruning move"); ax.set_title("Selection trajectory")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7, frameon=False)


def add_text_below_legend(ax, text, legend, pad_points=10, fontsize=9, bbox_alpha=0.5):
    fig = ax.figure; fig.canvas.draw()
    bb = legend.get_window_extent(renderer=fig.canvas.get_renderer())
    x_ax, y_ax = ax.transAxes.inverted().transform((bb.x0 + 5, bb.y0 - pad_points * fig.dpi / 72.0))
    ax.text(x_ax, y_ax, text, transform=ax.transAxes, ha="left", va="top", fontsize=fontsize,
            bbox=dict(boxstyle="round,pad=0.3", alpha=bbox_alpha, color="#ff7f0e"))


def summary_row(st0, out, history, path, c):
    """Left: data and fits against the true signal c (x1 - x2); centre: Fisher spectrum per step; right: CV, BIC per move."""
    (ms, pr, mf, th, sg, jf, df, cv, bic, nrem) = out
    x, y = st0["x"], st0["y"]
    s_true = st0["y_true"]; o = np.argsort(s_true)
    y_over = st0["model_func"](*(tuple(st0["theta"]) + tuple(x)))
    y_red = np.broadcast_to(mf(*(tuple(th) + tuple(x))), s_true.shape)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    ax1.scatter(s_true[o], y[o], label="Observed data", color="k", s=7, alpha=0.7)
    ax1.plot(s_true[o], y_over[o], label="Overparameterized model", linestyle="--", linewidth=1.8)
    ax1.plot(s_true[o], y_red[o], label="Emergent model", linestyle="-.", linewidth=1.8)
    ax1.set_xlabel(rf"${c:g}\,(x_1-x_2)$"); ax1.set_ylabel(r"$f(x;\theta)$"); ax1.set_title("Model fit")
    ax1.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    leg = ax1.legend(frameon=False, fontsize=8, loc="upper left")
    add_text_below_legend(ax1, latex_formula(ms, st0["xs"]), legend=leg)
    plot_spectrum_waterfall(history, ax2)
    plot_stepwise_cv_bic(history, ax3)
    fig.savefig(path + ".pdf", bbox_inches="tight"); fig.savefig(path + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Single run and scan
# ============================================================
def run(sigma=0.5, a=1.0, b=10.0, seed=16, c=1.25, out_dir=None, tag=None, verbose=True):
    res, st0, out, history = run_one(sigma, a, b, seed, c, keep=True)
    (ms, pr, mf, th, sg, jf, df, cv, bic, nrem) = out
    if verbose:
        print("starting fit:", {str(p): round(float(v), 4) for p, v in zip(st0["params"], st0["theta"])})
        print(st0["df"][["main_param", "ln(lambda)", "zero", "one", "+inf", "-inf"]].round(2).to_string(index=False))
        print("\nmoves:")
        for h in history[1:]:
            print(f"  {h.get('pruning_mode')!s:24s} {h.get('removed_param')!s:>8s} -> {h.get('boundary')!s:12s} "
                  f"CV {h.get('criterion_value'):.4f}  BIC {h.get('second_crit_value'):.2f}")
        print(f"\nfinal: {ms}   theta = {np.round(np.asarray(th, float), 4)}   outcome: {res['outcome']}")
        print(f"CV {res['cv0']:.4f} -> {res['cv']:.4f};  BIC {res['bic0']:.2f} -> {res['bic']:.2f};  "
              f"MSE to truth {res['mse_true0']:.4g} -> {res['mse_true']:.4g}")
    out_dir = out_dir or os.path.join(str(RESULTS), "synthetic", "motivating_example")
    os.makedirs(out_dir, exist_ok=True)
    tag = tag or f"c{c:g}_sigma{sigma:g}_a{a:g}_b{b:g}_seed{seed}"
    summary_row(st0, out, history, os.path.join(out_dir, f"motivating_example_summary_row_{tag}"), c)
    with open(os.path.join(out_dir, f"motivating_example_history_{tag}.pkl"), "wb") as fh:
        pickle.dump(dict(history=history, final_model=str(ms), final_theta=np.asarray(th, float),
                         summary=res), fh)
    return res, st0, out, history


def scan(seeds, domains, sigma=0.5, c=1.25, out_dir=None, time_budget_s=None):
    """One complete FGP run per (domain, seed); rows appended to motivating_example_scan.csv (resumable)."""
    out_dir = out_dir or os.path.join(str(RESULTS), "synthetic", "motivating_example")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "motivating_example_scan.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    t_start = time.time()
    for a, b in domains:
        for seed in seeds:
            if len(done) and ((done.a == a) & (done.b == b) & (done.seed == seed) & (done.sigma == sigma)
                              & (done.c == c)).any():
                continue
            if time_budget_s and time.time() - t_start > time_budget_s:
                return summarize(path)
            try:
                res = run_one(sigma, a, b, seed, c)
            except Exception as exc:                       # record and go on
                res = dict(seed=seed, a=a, b=b, sigma=sigma, c=c, outcome="error", final=repr(exc)[:200])
            done = pd.concat([done, pd.DataFrame([res])], ignore_index=True)
            done.to_csv(path, index=False)
            print(f"[a={a:g} b={b:g} seed={seed}] {res.get('outcome')}  {res.get('final', '')[:80]}  "
                  f"({res.get('seconds', '?')} s)", flush=True)
    return summarize(path)


def summarize(path):
    d = pd.read_csv(path)
    g = d.groupby(["c", "sigma", "a", "b"])
    s = pd.DataFrame({
        "runs": g.size(),
        "target k(x1-x2)": g.outcome.apply(lambda o: int((o == "target").sum())),
        "th_a x1 + th_b x2": g.outcome.apply(lambda o: int((o == "linear2").sum())),
        "linear + nuisance": g.outcome.apply(lambda o: int((o == "linear_plus").sum())),
        "other/error": g.outcome.apply(lambda o: int((~o.isin(["target", "linear2", "linear_plus"])).sum())),
        "identification fired": g.ident_fired.sum().astype(int),
        "start |k1|,|k3| within 1%": g.start_rel_diff_k.apply(lambda v: int((v < 0.01).sum())),
        "median params": g.n_params.median(),
        "median MSE* start": g.mse_true0.median(),
        "median MSE* final": g.mse_true.median(),
    })
    print(s.to_string())
    return s


def _parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            lo, hi = part.split("-"); out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--c", type=float, default=DEFAULTS["c"])
    ap.add_argument("--sigma", type=float, default=DEFAULTS["sigma"])
    ap.add_argument("--a", type=float, default=DEFAULTS["a"])
    ap.add_argument("--b", type=float, default=DEFAULTS["b"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--domains", default="1:10,1:3,10:12")
    ap.add_argument("--time-budget-s", type=float, default=None)
    a = ap.parse_args()
    if a.scan:
        doms = [tuple(float(v) for v in d.split(":")) for d in a.domains.split(",")]
        scan(_parse_seeds(a.seeds), doms, a.sigma, a.c, a.out, a.time_budget_s)
    else:
        run(a.sigma, a.a, a.b, a.seed, a.c, a.out, a.tag)
