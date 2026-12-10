"""Term-level view of irrelevant-input elimination on the Friedman populations (x1..x5 relevant, x6..x10 irrelevant).

Starting expression -> products distributed over sums (sympy expand: mul only, also inside function arguments;
no multinomial, power or log expansion) -> additive terms. Each term is labelled by the inputs it contains:
  pure_rel, pure_irr, const, mixed_sep (a sequence of single moves theta -> 0 or 1 INSIDE the term strips all its
  irrelevant inputs while keeping all its relevant ones and a nonzero term, e.g. |C1 + C2 x3 + C3 x10|^C4),
  mixed_insep (no such sequence, e.g. C x1 x7: the irrelevant input goes only with the whole term).

Input classes (whole expression, moves applied globally, greedy):
  phase 1: repeatedly apply the single move theta -> 0 or 1 that removes the most irrelevant occurrences while every
           relevant input of the expression stays;
  phase 2: greedy single moves that lower the remaining irrelevant occurrences, fewest relevant inputs lost first
           (e.g. deleting C x1 x7 through C -> 0).
  irrelevant input: free (phase 1 removes it, or phase 2 aimed at it alone removes it without losing a relevant input),
                    entangled (phase 2 removes it only at the cost of a relevant input), unreachable (no move removes it).
  relevant input:   protected (survives the removal of every reachable irrelevant input), exposed (does not).
  R* = relevant inputs that survive; 'attainable clean' = final expression has no irrelevant input and keeps R*.
Moves: theta -> 0, 1, +oo, -oo, realised as in FGP (sympy subs; a result that still contains oo, zoo or nan is
discarded), inputs nonnegative and constants real as in the runs. Not included: signed identifications theta_i = +-theta_j.
Moves are applied to the expression as FGP holds it (not expanded); progress is measured on the expanded form, so that
x7 in (C1 x1 + C2 x2) x7 is removable by two moves. Approximate: greedy order.

Usage: python term_classes.py <system> <beta> [population ...]
  reads results/<system>/ablation_beta<beta>/ (tidy CSV and row_<i>.pkl);
  writes results/analysis/inputs/{terms,inputs,exprs}_<system>_beta<beta>.csv (classes of the starting
  expressions are cached in cache_start_<system>.pkl there).
"""
import functools, glob, pickle, re, signal, sys
from pathlib import Path
import numpy as np, pandas as pd, sympy as sp

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "code" / "paths.py").exists())
sys.path.insert(0, str(ROOT / "code"))
from paths import RESULTS, ANALYSIS   # noqa: E402
OUT = ANALYSIS / "inputs"
VARIANTS = ["full", "zero_only", "sloppy_only", "magnitude", "no_cv_bic"]
POPS = ["friedman_sigma-0.5", "friedman_sigma-1.0", "friedman_sigma-13.6", "friedman_additive_n-50_sigma-1.0",
        "friedman_additive_n-100_sigma-1.0", "friedman_additive_n-1000_sigma-1.0"]
TOK = re.compile(r"\bx(\d+)\b")
BAD = (sp.zoo, sp.nan, sp.oo, -sp.oo)
MOVES = (0, 1, sp.oo, -sp.oo)   # as in FGP: subs(theta, value); a result containing oo/zoo/nan is discarded


def ins(e):
    v = {int(s.name[1:]) for s in e.free_symbols if re.fullmatch(r"x\d+", s.name)}
    return {h for h in v if h <= 5}, {h for h in v if h > 5}


def n_irr(e):
    """Irrelevant occurrences, counted on the expanded form (progress measure of the greedy search)."""
    return sum(1 for h in TOK.findall(str(expand(e))) if int(h) > 5)


def pars(e):
    return sorted((s for s in e.free_symbols if s.name.startswith("C")), key=lambda s: s.name)


def ok(e):
    return not (any(e.has(b) for b in BAD) or e.has(sp.AccumBounds))


def parse(expr):
    """Inputs nonnegative (Friedman inputs in [0, 1], variable_assumption of the runs), constants real."""
    e = sp.sympify(str(expr))
    sub = {s: sp.Symbol(s.name, nonnegative=True) if re.fullmatch(r"x\d+", s.name) else sp.Symbol(s.name, real=True)
           for s in e.free_symbols}
    return e.xreplace(sub)


@functools.lru_cache(maxsize=200000)
def expand(e):
    return sp.expand(e, mul=True, multinomial=False, power_exp=False, power_base=False, log=False, deep=True)


def strip(e, keep_rel, require_nonzero):
    """Greedy: single moves theta -> 0/1 that lower the irrelevant occurrences, keep keep_rel (and e != 0)."""
    while n_irr(e) > 0:
        best = None
        for p in pars(e):
            for v in MOVES:
                e2 = e.subs(p, v)
                if not ok(e2) or (require_nonzero and e2 == 0) or not keep_rel <= ins(e2)[0]:
                    continue
                k = n_irr(e2)
                if k < n_irr(e) and (best is None or k < best[0]):
                    best = (k, e2)
        if best is None:
            return e
        e = best[1]
    return e


def occ(e, H):
    return sum(1 for h in TOK.findall(str(expand(e))) if int(h) in H)


def phase2(e, H):
    """Greedy: single moves theta -> 0/1 that lower the occurrences of the inputs in H, fewest relevant inputs lost first."""
    while occ(e, H) > 0:
        R, k0, best = ins(e)[0], occ(e, H), None
        for p in pars(e):
            for v in MOVES:
                e2 = e.subs(p, v)
                if not ok(e2):
                    continue
                k = occ(e2, H)
                if k < k0:
                    key = (len(R - ins(e2)[0]), k)
                    if best is None or key < best[0]:
                        best = (key, e2)
        if best is None:
            return e
        e = best[1]
    return e


def classify_start(expr):
    ex = parse(expr)
    E = expand(ex)
    R0, I0 = ins(ex)
    terms = sp.Add.make_args(E)
    tcls = []
    for t in terms:
        r, i = ins(t)
        if not i:
            tcls.append(("pure_rel" if r else "const", n_irr(t)))
        elif not r:
            tcls.append(("pure_irr", n_irr(t)))
        else:
            tcls.append(("mixed_sep" if n_irr(strip(t, r, True)) == 0 else "mixed_insep", n_irr(t)))
    E1 = strip(ex, R0, False)                          # phase 1 (global, on the expression as FGP holds it): free moves
    Eall = phase2(E1, I0)                              # phase 2: remove the rest at the least relevant cost
    Rstar = ins(Eall)[0]
    I1 = ins(E1)[1]
    cls_irr = {}
    for h in I0:
        if h not in I1:
            cls_irr[h] = "free"
            continue
        Eh = phase2(E1, {h})
        cls_irr[h] = "unreachable" if h in ins(Eh)[1] else ("free" if ins(Eh)[0] >= R0 else "entangled")
    cls_rel = {j: ("protected" if j in Rstar else "exposed") for j in R0}
    return tcls, cls_irr, cls_rel, Rstar


class TO(Exception):
    pass


def _alarm(*_):
    raise TO()


def run(system, beta, pops=None):
    signal.signal(signal.SIGALRM, _alarm)
    terms, inputs, exprs = [], [], []
    base = RESULTS / system / f"ablation_beta{beta:g}"
    for pop in (pops or POPS):
        f = base / f"ablation_tidy_{pop}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        good = d.groupby("row").status.apply(lambda s: (s == "ok").sum() == len(VARIANTS))
        for r in good[good].index:
            m0 = str(pickle.load(open(base / pop / f"row_{r}.pkl", "rb"))["old_model"])
            if not any(int(h) > 5 for h in TOK.findall(m0)):
                continue
            signal.alarm(120)
            try:
                if m0 not in CACHE:
                    CACHE[m0] = classify_start(m0)
                    NEW[0] += 1
                    if NEW[0] % 5 == 0:
                        pickle.dump(CACHE, open(CF[0], "wb"))
                tcls, ci, cr, Rs = CACHE[m0]
                signal.alarm(0)
            except TO:
                exprs.append(dict(population=pop, row=r, status="timeout")); continue
            for c, k in tcls:
                terms.append(dict(population=pop, row=r, cls=c, irr_occ=k))
            fin = d[d.row == r].set_index("variant").model
            for v in VARIANTS:
                R1, I1 = ins(parse(fin[v]))
                for h, c in ci.items():
                    inputs.append(dict(population=pop, row=r, variant=v, kind="irr", input=h, cls=c, gone=h not in I1))
                for j, c in cr.items():
                    inputs.append(dict(population=pop, row=r, variant=v, kind="rel", input=j, cls=c, gone=j not in R1))
                exprs.append(dict(population=pop, row=r, variant=v, status="ok", n_rel0=len(cr), n_exposed=sum(c == "exposed" for c in cr.values()),
                                  clean=(not I1) and set(cr) <= R1, att_clean=(not I1) and Rs <= R1,
                                  beyond=(not I1) and bool((R1 & set(cr)) - Rs)))
    return pd.DataFrame(terms), pd.DataFrame(inputs), pd.DataFrame(exprs)


CACHE, NEW, CF = {}, [0], [None]

if __name__ == "__main__":
    system, beta = sys.argv[1], float(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True); cf = OUT / f"cache_start_{system}.pkl"; CF[0] = cf
    if cf.exists():
        CACHE.update(pickle.load(open(cf, "rb")))
    pops = sys.argv[3:] or None
    T, I, X = run(system, beta, pops)
    tag = f"{system}_beta{beta:g}" + (f"_{pops[0]}" if pops and len(pops) == 1 else "")
    pickle.dump(CACHE, open(cf, "wb"))
    T.to_csv(OUT / f"terms_{tag}.csv", index=False); I.to_csv(OUT / f"inputs_{tag}.csv", index=False); X.to_csv(OUT / f"exprs_{tag}.csv", index=False)
    print(tag, "expressions", X.row.nunique() if len(X) else 0, "timeouts", int((X.status == "timeout").sum()) if len(X) else 0)
