#!/usr/bin/env python
"""
prepare_real_data.py -- download the real-world regression datasets from PMLB and write
the train/test split used by run_sr_fronts.py (and later by the pruning).

  227_cpu_small            n=8192, 12 inputs. Percentage of CPU time in user mode from system
                           activity measurements (reads/writes, system calls, run-queue size,
                           free memory/swap). Strong nonlinear structure (test R2: linear 0.71,
                           tree ensembles 0.97). 75/25 split (6144/2048); the training part is
                           then reduced to 1000 rows: the rows holding each input's minimum and
                           maximum within the training part (19 rows) plus random rows (seed 0).
                           The 2048-row test part is untouched; 7 of its rows (0.3%, as with
                           the full training part) lie outside the training range of some input.
  547_no2                  n=500, 7 inputs. NO2 concentration near a road vs traffic volume and
                           weather; noisy, no known law.
  690_visualizing_galaxy   n=323, 4 inputs. Galaxy radial velocity over position; smooth
                           physical field, low noise.

Output in code/SR_population_model/ (existing files are never overwritten unless --force):
  <name>_train.csv, <name>_test.csv   columns x1..xk, target   (75/25 split, random_state=0)
  <name>_columns.json                 x_i -> original feature name
  pmlb_cache/                         raw PMLB download

Usage (from any folder; needs internet once):
  pip install pmlb
  python code/SR_run/prepare_real_data.py
  python code/SR_run/prepare_real_data.py --datasets 547_no2 --force   # rewrite one split
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # <root>/code
from paths import POP

import numpy as np
import pandas as pd

REAL_DATASETS = ["227_cpu_small", "547_no2", "690_visualizing_galaxy"]
DROP = {"560_bodyfat": ["Density"]}      # columns that leak the target, removed before the split
TEST_SIZE, SPLIT_SEED = 0.25, 0          # SRBench uses a 75/25 train/test split
TRAIN_ROWS = {"227_cpu_small": 1000}    # optional: after the split keep this many training rows (seed SPLIT_SEED),
                                         # test part untouched; empty = classical 75/25 split. --full-train ignores it.
ANCHOR_EXTREMES = True                   # with TRAIN_ROWS: first keep the rows holding each input's minimum and
                                         # maximum within the training part, so the subsample spans the same input
                                         # range as the whole training part; the remaining rows are drawn at random


def find_data_dir(explicit: str | None) -> Path:
    """code/SR_population_model/ unless --data-dir is given."""
    return Path(explicit) if explicit else POP


def prepare(name: str, data_dir: Path, force: bool = False, full_train: bool = False):
    from pmlb import fetch_data
    from sklearn.model_selection import train_test_split

    out = {p: data_dir / f"{name}_{p}.csv" for p in ("train", "test")}
    if not force and all(f.exists() for f in out.values()):
        print(f"  {name}: split already present, kept (use --force to rewrite)")
        return

    df = fetch_data(name, local_cache_dir=str(data_dir / "pmlb_cache"))
    df = df.drop(columns=DROP.get(name, []))   # row split is unaffected (same rows, same seed)
    feats = [c for c in df.columns if c != "target"]
    rename = {c: f"x{i}" for i, c in enumerate(feats, start=1)}
    tr, te = train_test_split(df, test_size=TEST_SIZE, random_state=SPLIT_SEED)
    n_split = len(tr)
    keep = None if full_train else TRAIN_ROWS.get(name)
    anchors = []
    if keep is not None and keep < len(tr):
        if ANCHOR_EXTREMES:
            anchors = sorted({tr[c].idxmin() for c in feats} | {tr[c].idxmax() for c in feats})
        rest = tr.drop(index=anchors)
        rest = rest.iloc[np.random.default_rng(SPLIT_SEED).permutation(len(rest))[:keep - len(anchors)]]
        tr = pd.concat([tr.loc[anchors], rest])
    for part, d in (("train", tr), ("test", te)):
        d.rename(columns=rename)[[*rename.values(), "target"]].to_csv(out[part], index=False)
    (data_dir / f"{name}_columns.json").write_text(
        json.dumps({"columns": {v: k for k, v in rename.items()}, "dropped": DROP.get(name, []),
                    "test_size": TEST_SIZE,
                    "random_state": SPLIT_SEED, "source": "PMLB",
                    "train_rows": len(tr), "train_rows_before_subsampling": n_split,
                    "anchor_rows": len(anchors)}, indent=2))

    y = df["target"].to_numpy(float)
    print(f"  {name}: n_train={len(tr)} n_test={len(te)} p={len(feats)}  "
          f"target {y.min():.3g}..{y.max():.3g}  inputs >= 0: {bool((df[feats] >= 0).all().all())}")
    print(f"      " + ", ".join(f"{v}={k}" for k, v in rename.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=REAL_DATASETS)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--force", action="store_true", help="rewrite existing splits")
    ap.add_argument("--full-train", action="store_true", help="ignore TRAIN_ROWS (keep the whole training split)")
    a = ap.parse_args(argv)
    data_dir = find_data_dir(a.data_dir)
    print(f"writing to {data_dir.resolve()}")
    for name in a.datasets:
        prepare(name, data_dir, a.force, a.full_train)


if __name__ == "__main__":
    main()
