"""
make_gate_sets.py
=================

Hold-out gate sets: data from the same distribution as a population's training set but NOT used
by the SR search, written to code/SR_population_model/<dataset>_gate.csv (same columns as
<dataset>_train.csv). operon_ablation.py --gate holdout prunes on them instead of the training
data (every step and every variant; the test data are unchanged).

Friedman populations (friedman_sigma-<s>, friedman_additive_n-<n>_sigma-<s>)
    A fresh noisy sample of the generator: x_h ~ U[0, 1], h = 1..10, y = f(x) + N(0, s^2), with
    f the Friedman or Friedman-additive function of the paper. Size = size of the training set,
    so the gate has the resolution of the training data. Seed: GATE_SEED and the dataset name.

PMLB populations subsampled by prepare_real_data.py (TRAIN_ROWS, e.g. 227_cpu_small)
    The training split is rebuilt exactly as prepare_real_data.py builds it (same file from the
    local PMLB cache, same split, same anchors and subsample; checked row by row against
    <dataset>_train.csv). The gate set is drawn at random (seed GATE_SEED) from the rows of the
    training split that the subsample left out; size = size of the subsample.
    Other real datasets have no unused rows and get no gate set.

Usage (from any folder)
    python make_gate_sets.py                       # the six Friedman populations + 227_cpu_small
    python make_gate_sets.py --datasets friedman_sigma-1.0 --force
"""
import argparse
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from paths import POP                                              # noqa: E402
import prepare_real_data as prd                                    # noqa: E402

GATE_SEED = 20261122
DEFAULT = ["friedman_sigma-0.5", "friedman_sigma-1.0", "friedman_sigma-13.6",
           "friedman_additive_n-50_sigma-1.0", "friedman_additive_n-100_sigma-1.0",
           "friedman_additive_n-1000_sigma-1.0", "227_cpu_small"]


def friedman(X):
    return 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]


def friedman_additive(X):
    return (0.1 * np.exp(4 * X[:, 0]) + 4 / (1 + np.exp(-20 * (X[:, 1] - 0.5)))
            + 3 * X[:, 2] + 2 * X[:, 3] + X[:, 4])


def gate_friedman(name, train):
    sigma = float(re.search(r"sigma-([\d.]+)", name).group(1))
    f = friedman_additive if "additive" in name else friedman
    rng = np.random.default_rng([GATE_SEED, zlib.crc32(name.encode())])
    n = len(train)
    X = rng.uniform(0.0, 1.0, size=(n, 10))
    y = f(X) + sigma * rng.standard_normal(n)
    cols = [f"x{i}" for i in range(1, 11)]
    Xtr = train[cols].to_numpy(float)                   # the formula must reproduce the training data
    sd = float(np.std(train["target"].to_numpy(float) - f(Xtr), ddof=1))
    if not 0.7 * sigma < sd < 1.4 * sigma:
        raise ValueError(f"{name}: training residual sd {sd:.3f} vs sigma {sigma}: generator mismatch")
    return pd.DataFrame(np.column_stack([X, y]), columns=cols + ["target"])


def gate_pmlb(name, train):
    from pmlb import fetch_data
    from sklearn.model_selection import train_test_split
    keep = prd.TRAIN_ROWS.get(name)
    if keep is None:
        raise ValueError(f"{name}: no unused training rows (not subsampled in prepare_real_data.py)")
    df = fetch_data(name, local_cache_dir=str(POP / "pmlb_cache"))
    df = df.drop(columns=prd.DROP.get(name, []))
    feats = [c for c in df.columns if c != "target"]
    rename = {c: f"x{i}" for i, c in enumerate(feats, start=1)}
    tr, _te = train_test_split(df, test_size=prd.TEST_SIZE, random_state=prd.SPLIT_SEED)
    anchors = sorted({tr[c].idxmin() for c in feats} | {tr[c].idxmax() for c in feats}) if prd.ANCHOR_EXTREMES else []
    rest = tr.drop(index=anchors)
    rest = rest.iloc[np.random.default_rng(prd.SPLIT_SEED).permutation(len(rest))[:keep - len(anchors)]]
    used = pd.concat([tr.loc[anchors], rest])
    cols = [*rename.values(), "target"]
    rebuilt = used.rename(columns=rename)[cols].reset_index(drop=True)
    if rebuilt.shape != train.shape or not np.allclose(rebuilt.to_numpy(float), train[cols].to_numpy(float)):
        raise ValueError(f"{name}: rebuilt training subsample differs from {name}_train.csv")
    unused = tr.drop(index=used.index)
    pick = np.random.default_rng(GATE_SEED).permutation(len(unused))[:len(train)]
    return unused.iloc[pick].rename(columns=rename)[cols].reset_index(drop=True), len(unused)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--datasets", nargs="+", default=DEFAULT)
    ap.add_argument("--force", action="store_true", help="overwrite existing gate files")
    a = ap.parse_args()
    for name in a.datasets:
        out = POP / f"{name}_gate.csv"
        if out.exists() and not a.force:
            print(f"  {name}: {out.name} present, kept (use --force to rewrite)")
            continue
        train = pd.read_csv(POP / f"{name}_train.csv")
        if name.startswith("friedman"):
            gate, note = gate_friedman(name, train), "fresh generator sample"
        else:
            gate, n_unused = gate_pmlb(name, train)
            note = f"drawn from {n_unused} unused training rows"
        gate.to_csv(out, index=False)
        print(f"  {name}: {len(gate)} rows ({note}) -> {out.name}")


if __name__ == "__main__":
    main()
