"""
paths.py -- folder layout of the repository, defined in one place.

    <root>/
        code/
            emergentSR/             pruning library: FGP and the comparison operators
            synthetic/              controlled experiments and the motivating example
            SR_run/                 SR searches producing the Pareto fronts; data preparation
            SR_population_model/    data splits, Pareto fronts, pruning runners
                <dataset>_train.csv, <dataset>_test.csv, <dataset>_gate.csv, <dataset>_columns.json
                operon/<dataset>/expressions.txt     one Pareto front per file
                pysr/<dataset>/expressions.txt
            analysis/               analyses of the results (feature retention, sensitivity, runtime, hold-out)
        results/                    outputs of the runs and analyses (created on first use;
                                    EMERGENTSR_RESULTS / EMERGENTSR_ANALYSIS point elsewhere)

Scripts under code/ do  sys.path.insert(0, <root>/code); from paths import ...
so they run from any working directory.
"""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
RESULTS = Path(os.environ.get("EMERGENTSR_RESULTS", ROOT / "results"))      # outputs of the runs
ANALYSIS = Path(os.environ.get("EMERGENTSR_ANALYSIS", RESULTS / "analysis"))  # outputs of code/analysis/
POP = CODE / "SR_population_model"          # data used by every system, and the populations
SYSTEMS = ("operon", "pysr")
TEST_CACHE = POP / "_generated_test_sets"   # emergentSR writes generated Friedman test sets to the cwd


def population_file(system, dataset):
    """Single population (one Pareto front) of one SR system on one dataset."""
    return POP / system / dataset / "expressions.txt"


def available_datasets(system):
    """Datasets for which `system` has a population."""
    return sorted(p.parent.name for p in (POP / system).glob("*/expressions.txt"))


def train_file(dataset):
    return POP / f"{dataset}_train.csv"


def test_file(dataset):
    """Stored held-out split (real datasets only; Friedman test sets are generated)."""
    return POP / f"{dataset}_test.csv"


def results_dir(system, kind="ablation", beta=None):
    """Default output folder of a population experiment, e.g. results/pysr/ablation_beta0.2."""
    name = kind if beta is None else f"{kind}_beta{beta:g}"
    return RESULTS / system / name
