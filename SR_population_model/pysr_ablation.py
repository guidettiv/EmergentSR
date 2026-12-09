"""
pysr_ablation.py
================

Paired ablation on the PySR fronts: the same five methods, settings and code as
operon_ablation.py (this file only selects the PySR populations).

PySR formulas are used as PySR wrote them: each decimal constant in PySR's equation
becomes one parameter initialised at PySR's value, and SymPy never sees the numbers,
so it cannot distribute a constant over a sum (3.28*(X1 + X2) -> 3.28*X1 + 3.28*X2
would turn one PySR constant into two free parameters). No simplification, exponential
normalisation or power rewriting is applied. Operon fronts keep going through the
emergentSR.operon_formatting parser.

Populations: code/SR_population_model/pysr/<dataset>/expressions.txt (written by
code/SR_run/run_sr_fronts.py); their 'unstable' flag is copied into the tidy table so
results can be reported with and without numerically unstable formulas.

Usage (from any folder)
    python pysr_ablation.py friedman_sigma-1.0 [max_rows] [--beta B]   # one population
    python pysr_ablation.py <shard_id> <n_shards>                      # all nine, sharded
    python pysr_ablation.py 0 1 --datasets real                         # only the PMLB datasets

Outputs under results/pysr/ablation_beta<beta>/, same files as operon_ablation.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import operon_ablation as oa

if __name__ == "__main__":
    oa.main(system="pysr")
