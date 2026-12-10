# EmergentSR

Fisher-geometric pruning (FGP) of symbolic-regression expressions. This repository contains the code and the
data needed to reproduce the raw results of the paper:

- the data splits, the independent (hold-out) pruning sets and the 18 Pareto fronts (Operon and PySR);
- FGP and the four comparison operators on the fronts, with the cross-validation gate and with independent data;
- input selectivity on the Friedman fronts;
- the controlled experiments, the sensitivity sweep and the motivating example.

## Layout

```
code/
  emergentSR/            FGP (emergent.py), comparison operators (ablation_variants.py),
                         expression parsing and Friedman test sets (operon_formatting.py)
  SR_run/                SR searches (run_sr_fronts.py), PMLB splits (prepare_real_data.py),
                         hold-out sets (make_gate_sets.py)
  SR_population_model/   data and fronts, pruning scripts and launchers
    <dataset>_train.csv  <dataset>_test.csv  <dataset>_gate.csv  <dataset>_columns.json
    operon/<dataset>/expressions.txt   pysr/<dataset>/expressions.txt
  analysis/              input selectivity (term_classes.py)
  synthetic/             controlled experiments, sensitivity sweep, motivating example (script and notebook)
  paths.py  environment.yml
results/                 outputs, created on first use
```

Every script runs from any working directory. Outputs go to `results/`; set `EMERGENTSR_RESULTS` to write
elsewhere.

## Installation

```
conda env create -f code/environment.yml
conda activate emergentsr
```

pyoperon, PySR and PMLB are needed only to regenerate the fronts and the PMLB splits; pruning needs only the
core packages.

## Data

Datasets: Friedman with sigma in {0.5, 1.0, 13.6} (n = 100); additive Friedman with n in {50, 100, 1000}
(sigma = 1); PMLB 227_cpu_small, 547_no2 and 690_visualizing_galaxy. Friedman test sets (1000 noiseless
points) are generated on first use; PMLB test sets are `<dataset>_test.csv`.

The PMLB splits (75/25, `random_state=0`; CPU small keeps 1000 training rows) and the hold-out sets are
regenerated with

```
python code/SR_run/prepare_real_data.py --force
python code/SR_run/make_gate_sets.py --force
```

The hold-out set `<dataset>_gate.csv` is a fresh sample of the generator for the Friedman datasets and 1000
training rows not used by the search for CPU small. NO2 and Galaxy have no unused rows, hence no hold-out set.

## Pareto fronts

The fronts in `code/SR_population_model/<system>/<dataset>/expressions.txt` are the inputs of all pruning
experiments (one front per system and dataset; columns filename, MSE_train, MSE_test, expression, ...).
Both systems use the same primitive set {+, -, *, /, x^2, sin, cos, exp, log|x|, sqrt|x|, |x|^y} and node limit
(100). Operon: population 1000, 200 generations. PySR: double precision, 1000 iterations.
All settings are in `OPERON_CFG` and `PYSR_CFG` in `code/SR_run/run_sr_fronts.py`.

```
python code/SR_run/run_sr_fronts.py --backend operon
python code/SR_run/run_sr_fronts.py --backend operon --datasets real
python code/SR_run/run_sr_fronts.py --backend pysr
python code/SR_run/run_sr_fronts.py --backend pysr --datasets real
```

Without `--datasets` the six Friedman datasets are run. Existing fronts are skipped; `--redo` replaces them
and keeps a backup. The searches are multithreaded, so a new search gives a different front; for PySR,
`--deterministic` runs serially and reproducibly. PySR formulas are pruned as PySR wrote them: each decimal
constant becomes one parameter, initialised at PySR's value.

## FGP and the comparison operators on the fronts

From `code/SR_population_model/`:

```
python operon_ablation.py 547_no2
python pysr_ablation.py friedman_sigma-1.0
python pysr_ablation.py friedman_sigma-1.0 2
bash ablation_launch.sh pysr
sbatch --array=0-17 ablation_launch.sh
```

The first two lines prune one front; the third only its first two expressions (a quick check).
`bash ablation_launch.sh` runs the fronts in sequence (`pysr`, `operon_real`, `operon_friedman`, `all`, or a
task number); `sbatch` runs the 18 fronts as a SLURM array. The tolerance is beta = 0.1; the sensitivity runs
use `BETA=0.01` and `BETA=0.2` in front of the same commands.

Results go to `results/<system>/ablation_beta<beta>/`:

- one `row_<i>.pkl` per expression (finished rows are skipped when a run is resumed);
- `ablation_tidy_<dataset>.csv`, one row per expression and operator. It holds the CV risk, BIC, training
  and test MSE, the number of parameters and nodes before and after pruning, the moves that fired, the wall
  time (`walltime_s`) and the final model.

Operator names: `full` (FGP), `zero_only`, `sloppy_only`, `magnitude`, `no_cv_bic` (bic_only).

## Independent pruning data

With `--gate holdout`, every operator fits, screens and accepts on `<dataset>_gate.csv` instead of the
training data; the fronts and test sets are unchanged.

```
EXTRA="--gate holdout" bash ablation_launch.sh pysr
EXTRA="--gate holdout" bash ablation_launch.sh operon_friedman
python operon_ablation.py 227_cpu_small --gate holdout
```

With `ablation_launch.sh pysr`, NO2 and Galaxy stop with "no gate set". Results go to `results/<system>/ablation_holdout_beta0.1/`.

The magnitude proposal with the CV gate, in both settings:

```
python run_magnitude_cv.py --system pysr
python run_magnitude_cv.py --system operon
```

`--list` prints the tasks; `magnitude_cv_launch.sh` runs them on SLURM. Results go to
`results/<system>/ablation_magnitude_cv_beta0.1/` and `ablation_holdout_magnitude_cv_beta0.1/`.

## Input selectivity

On the Friedman fronts, x1..x5 are relevant and x6..x10 irrelevant. For every expression that starts with at
least one irrelevant input, `term_classes.py` records which inputs each operator removes and classifies them.

- An input counts as removed only when all its occurrences disappear.
- Irrelevant inputs are classified as free, entangled or unreachable.
- Relevant inputs are classified as protected or exposed.

After the pruning runs, from `code/analysis/`:

```
python term_classes.py operon 0.1
```

The script reads `results/operon/ablation_beta0.1/` and writes three files to `results/analysis/inputs/`:

- `inputs_operon_beta0.1.csv`: one row per expression, operator and input, with the class and whether the
  input was removed;
- `exprs_operon_beta0.1.csv`: one row per expression and operator;
- `terms_operon_beta0.1.csv`: the classes of the additive terms.

The classes of the starting expressions are cached in the same folder. `pysr` in place of `operon` runs the
PySR fronts.

## Controlled experiments

```
python code/synthetic/ablation_case_studies.py
python code/synthetic/robustness_case_studies.py
python code/synthetic/motivating_example.py
```

- `ablation_case_studies.py` runs FGP and the four operators on ten problems, two noise levels and 30 seeds.
  Problem names given as arguments restrict the run.
- `robustness_case_studies.py` runs FGP with one setting changed at a time: beta in {0, 0.02, 0.05, 0.1,
  0.2, 0.5}, tau in {4, 9, 16, 49}, kappa in {0, 1, 2, 3}. It uses the same problems, noise levels and seeds,
  and writes one folder per setting.
- `motivating_example.py` runs the minimal example. `motivating_example.ipynb` (run from `code/synthetic/`)
  is the same example to play with.

Results go to `results/synthetic/ablation_cases/`, `robustness_cases/` and `motivating_example/`.
