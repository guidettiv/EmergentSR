# EmergentSR

Fisher-geometric pruning (FGP) of symbolic-regression expressions: the pruning library, the
controlled experiments, and the Operon and PySR Pareto fronts on which the pruning is evaluated.

## Layout

```
code/
  emergentSR/            pruning library: FGP (emergent.py), comparison operators (ablation_variants.py),
                         expression parsing and Friedman test sets (operon_formatting.py)
  synthetic/             controlled experiments and the motivating example (notebook)
  SR_run/                SR searches producing the Pareto fronts; PMLB splits; hold-out (gate) sets
  SR_population_model/   data splits, Pareto fronts, scripts running FGP and the operators on the fronts
    <dataset>_train.csv  <dataset>_test.csv  <dataset>_gate.csv  <dataset>_columns.json
    operon/<dataset>/expressions.txt   pysr/<dataset>/expressions.txt
  analysis/              feature retention, sensitivity, runtime and hold-out analyses of the results
  paths.py  environment.yml
results/                 outputs of the runs and of the analyses (created on first use)
```

## Installation

```
conda env create -f code/environment.yml
conda activate emergentsr
```

The pip packages (pyoperon, PySR, PMLB, scikit-learn) are needed only to regenerate the Pareto
fronts and the PMLB splits.

## Minimal example

`code/synthetic/motivating_example.ipynb` (run from `code/synthetic/`), or

```
python code/synthetic/motivating_example.py            # one run: summary figure in results/synthetic/motivating_example/
```

## Controlled experiments

```
python code/synthetic/ablation_case_studies.py         # FGP and the four operators: 10 problems x 2 noise levels x 30 seeds
python code/synthetic/robustness_case_studies.py       # sensitivity of FGP to beta, tau, kappa
```

Outputs in `results/synthetic/`.

## Pareto fronts

Datasets: Friedman with sigma in {0.5, 1.0, 13.6} (n = 100); additive Friedman with n in {50, 100, 1000}
(sigma = 1); PMLB 227_cpu_small, 547_no2, 690_visualizing_galaxy. One front per SR system and dataset in
`code/SR_population_model/<system>/<dataset>/expressions.txt` (columns filename, MSE_train, MSE_test,
expression, ...). Friedman test sets are generated on first use (1000 noiseless points, seed 24); PMLB test
splits: `<dataset>_test.csv`; hold-out sets: `<dataset>_gate.csv`.

To regenerate (existing fronts are skipped; `--redo` replaces them and keeps a backup):

```
python code/SR_run/prepare_real_data.py                # PMLB train/test splits
python code/SR_run/make_gate_sets.py                   # hold-out sets
python code/SR_run/run_sr_fronts.py --backend pysr     # or --backend operon; --datasets real for PMLB
```

## FGP on the fronts

From `code/SR_population_model/`:

```
python pysr_ablation.py friedman_sigma-1.0 2           # first two expressions of one front (quick check)
python operon_ablation.py 547_no2                      # one Operon front
bash ablation_launch.sh pysr                           # all PySR fronts, locally
sbatch --array=0-17 ablation_launch.sh                 # all fronts, SLURM
BETA=0.2 bash ablation_launch.sh pysr                  # another tolerance beta
EXTRA="--gate holdout" bash ablation_launch.sh 0       # hold-out setting
python run_magnitude_cv.py --system pysr               # magnitude proposal with the CV gate
```

Results in `results/<system>/ablation_beta<beta>/` (`ablation_holdout_beta<beta>/` for the hold-out setting):
one `row_<i>.pkl` per expression (reruns skip finished rows) and `ablation_tidy_<dataset>.csv`.

## Analyses

From `code/analysis/`, after the runs above (inputs from `results/`, outputs in `results/analysis/`;
set `EMERGENTSR_RESULTS` / `EMERGENTSR_ANALYSIS` to read or write elsewhere):

```
python make_pareto_tables.py --system operon           # Pareto dominance of FGP against each operator, per front
python make_front_level.py                             # across fronts, every beta (sensitivity to beta)
python make_holdout_figure.py                          # hold-out setting against the main setting
python make_holdout_fronts_table.py                    #   per-front table with across-front tests
python term_classes.py operon 0.1                      # feature retention: classes of the inputs (slow, cached)
python make_input_selectivity_figure.py                #   irrelevant inputs eliminated, relevant inputs lost
python make_tab_inputs.py                              #   free / entangled, protected / exposed
python make_runtime.py                                 # runtime per operator, scaling with the number of parameters
python make_robustness_cases.py                        # sensitivity of FGP to beta, tau, kappa (controlled problems)
```
