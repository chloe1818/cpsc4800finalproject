#!/bin/bash
#SBATCH --job-name=yuagle-all
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
# The whole pipeline (notebooks 2-6) as one job. Do not sbatch this file directly - use the launcher,
# which fills in every path:
#     bash <yuagle folder>/hpc/go.sh quick      # ~15-20 min test with tiny settings on the real data
#     bash <yuagle folder>/hpc/go.sh run        # the full run (resumable: if it stops, run the same command again)
set -eo pipefail
MODE=${1:-full}
if [ -z "${REPO:-}" ] || [ ! -f "$REPO/hpc/common.sh" ]; then
  echo "ERROR: submit this with  bash <your yuagle folder>/hpc/go.sh run"; exit 1
fi
source "$REPO/hpc/common.sh"

# Fail in the first minute, with a clear message, instead of hours later
GPU_FLAG=--gpu
if [ "${DEVICE:-}" = cpu ]; then GPU_FLAG=""; EXTRA="--device cpu ${EXTRA:-}"; fi      # DEVICE=cpu: testing without a GPU
python -m yuagle.check_env $GPU_FLAG --models ${CHECK_MODELS:-dinov2-s} --yolo ${CHECK_YOLO:-yolo11n.pt} || {
  echo "ENVIRONMENT CHECK FAILED: see the [FAIL] lines above. Nothing was run."; exit 1; }

DATA_ARGS=()
[ -n "${DATA_TAR:-}" ] && DATA_ARGS=(--data-tar "$DATA_TAR")
if [ "$MODE" = quick ]; then
  python "$REPO/run_all.py" --quick --work "$(dirname "$WORK")/yuagle_smoke" "${DATA_ARGS[@]}" ${EXTRA:-}
  echo "QUICK TEST PASSED  -  next:  bash $REPO/hpc/go.sh run"
else
  python "$REPO/run_all.py" --work "$WORK" "${DATA_ARGS[@]}" ${STAGES:+--stages $STAGES} ${EXTRA:-}
  echo "FULL RUN FINISHED  -  results: $WORK/results/REPORT.md and SCORECARD.md"
fi
