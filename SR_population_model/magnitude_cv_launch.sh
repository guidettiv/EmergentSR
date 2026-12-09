#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=52
#SBATCH --mem=990g
#SBATCH --job-name=magcv
#SBATCH --array=0-15
#SBATCH --output=magcv_%a.out
#SBATCH --error=magcv_%a.err
#
# magnitude + CV arm, Operon: one array task per front and setting (16 tasks:
# 0-8 search data, 9-15 gate sets; list them with: python run_magnitude_cv.py --list).
# The work is done by run_magnitude_cv.py (PySR: call run("pysr") from a notebook).
#
# Submit from code/SR_population_model/:
#     sbatch magnitude_cv_launch.sh                 all 16 tasks
#     sbatch --array=9-15 magnitude_cv_launch.sh    gate sets only
# Locally:  bash magnitude_cv_launch.sh 3           task 3, all local cores
# Options (environment): PY=/path/to/python  BETA=0.1  EQ_TIMEOUT_H=12  MAX_ROWS=2 (quick check)

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LOKY_MAX_CPU_COUNT=1

if [ -n "$SLURM_JOB_ID" ]; then
  cd "$SLURM_SUBMIT_DIR" || exit 1
  PY=${PY:-python}
  TASK=${SLURM_ARRAY_TASK_ID:?submit with sbatch (array job)}
else
  cd "$(dirname "$0")" || exit 1
  PY=${PY:-python}
  TASK=${1:?usage: bash magnitude_cv_launch.sh <task 0-15>}
fi
[ -f run_magnitude_cv.py ] || { echo "run from (or submit from) code/SR_population_model/"; exit 1; }

echo "[magcv task $TASK] host=$(hostname) start=$(date '+%F %T')"
"$PY" run_magnitude_cv.py --system operon --task "$TASK" --beta "${BETA:-0.1}" \
      --timeout-h "${EQ_TIMEOUT_H:-12}" ${MAX_ROWS:+--max-rows "$MAX_ROWS"}
rc=$?
echo "[magcv task $TASK] exit $rc end=$(date '+%F %T')"
exit $rc
