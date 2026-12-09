#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=52
#SBATCH --mem=990g
#SBATCH --job-name=abl
#SBATCH --array=0-11
#SBATCH --output=abl_%a.out
#SBATCH --error=abl_%a.err
#
# ONE launcher for every population job of the five-method pruning ablation.
# One array task = one population (one SR system on one dataset); its expressions run
# in parallel on the task's cores. Finished expressions (row_<i>.pkl) are skipped, so a
# resubmission resumes.
#
#   tasks  0-8   PySR   : 6 Friedman + 3 PMLB   (quick, first)       pysr_ablation.py
#   tasks  9-11  Operon : 3 PMLB                                      operon_ablation.py
#   tasks 12-17  Operon : 6 Friedman
#
#   populations : code/SR_population_model/<system>/<dataset>/expressions.txt
#   results     : results/<system>/ablation_beta<beta>/
#
# Cluster (submit from code/SR_population_model/):
#           sbatch ablation_launch.sh                              tasks 0-11 (the default array)
#           sbatch --array=0-17 ablation_launch.sh                 everything
#           sbatch --export=ALL,BETA=0.2 ablation_launch.sh        another beta
# Locally:  bash ablation_launch.sh 4                              task 4, all local cores
#           bash ablation_launch.sh pysr | operon_real | operon_friedman | all   in sequence
# Options (environment):
#   BETA=0.2               CV acceptance tolerance (default 0.1 as in the paper)
#   PY=/path/to/python     interpreter (local default: python on PATH)
#   MAX_ROWS=2             only the first rows of each population (quick check)
#   EXTRA="--results-dir /tmp/test/"   extra flags for the ablation scripts
#   EXTRA="--gate holdout"             hold-out setting (fronts with a <dataset>_gate.csv)
#   DRY_RUN=1              print the commands without running them

TASKS=(
  "pysr friedman_sigma-0.5"
  "pysr friedman_sigma-1.0"
  "pysr friedman_sigma-13.6"
  "pysr friedman_additive_n-50_sigma-1.0"
  "pysr friedman_additive_n-100_sigma-1.0"
  "pysr friedman_additive_n-1000_sigma-1.0"
  "pysr 227_cpu_small"
  "pysr 547_no2"
  "pysr 690_visualizing_galaxy"
  "operon 227_cpu_small"
  "operon 547_no2"
  "operon 690_visualizing_galaxy"
  "operon friedman_sigma-0.5"
  "operon friedman_sigma-1.0"
  "operon friedman_sigma-13.6"
  "operon friedman_additive_n-50_sigma-1.0"
  "operon friedman_additive_n-100_sigma-1.0"
  "operon friedman_additive_n-1000_sigma-1.0"
)
GROUP_pysr="0 1 2 3 4 5 6 7 8"
GROUP_operon_real="9 10 11"
GROUP_operon_friedman="12 13 14 15 16 17"
GROUP_all="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17"

# One thread per worker (as in operon_launch.sh): parallelism is over expressions.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LOKY_MAX_CPU_COUNT=1

if [ -n "$SLURM_JOB_ID" ]; then
  cd "$SLURM_SUBMIT_DIR" || exit 1
  PY=${PY:-python}
  WHICH=${SLURM_ARRAY_TASK_ID:?submit with sbatch (array job)}
else
  cd "$(dirname "$0")" || exit 1
  PY=${PY:-python}
  WHICH=${1:?usage: bash ablation_launch.sh <task 0-17 | pysr | operon_real | operon_friedman | all>}
fi

run_task () {
  local SYSTEM DS CMD
  read -r SYSTEM DS <<< "${TASKS[$1]}"
  if [ -z "$DS" ]; then echo "no task $1 (0-$(( ${#TASKS[@]} - 1 )))"; return 1; fi
  # positional arguments first (<dataset> [max_rows]), then flags
  CMD=("$PY" "${SYSTEM}_ablation.py" "$DS")
  [ -n "$MAX_ROWS" ] && CMD+=("$MAX_ROWS")
  [ -n "$BETA" ] && CMD+=(--beta "$BETA")
  # shellcheck disable=SC2206
  [ -n "$EXTRA" ] && CMD+=($EXTRA)

  for f in "$SYSTEM/$DS/expressions.txt" "${DS}_train.csv"; do
    [ -f "$f" ] || { echo "[task $1] missing code/SR_population_model/$f"; return 1; }
  done
  case "$DS" in friedman_*) ;; *)
    [ -f "${DS}_test.csv" ] || { echo "[task $1] missing code/SR_population_model/${DS}_test.csv"; return 1; } ;;
  esac

  echo "[task $1] $SYSTEM $DS  host=$(hostname)  start=$(date '+%F %T')"
  echo "[task $1] ${CMD[*]}"
  [ -n "$DRY_RUN" ] && return 0
  "${CMD[@]}"
  local rc=$?
  echo "[task $1] exit $rc  end=$(date '+%F %T')"
  return $rc
}

"$PY" --version
GROUP_VAR="GROUP_$WHICH"
if [ -n "${!GROUP_VAR}" ]; then
  read -r -a SEL <<< "${!GROUP_VAR}"
  K=0
  for i in "${SEL[@]}"; do
    K=$((K + 1))
    echo
    echo "===== population $K/${#SEL[@]}  (total elapsed $((SECONDS / 3600))h $((SECONDS % 3600 / 60))m) ====="
    run_task "$i" || echo "[task $i] failed, continuing"
  done
  echo
  echo "===== all ${#SEL[@]} populations finished in $((SECONDS / 3600))h $((SECONDS % 3600 / 60))m ====="
else
  run_task "$WHICH"
fi
