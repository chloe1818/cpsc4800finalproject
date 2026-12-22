#!/bin/bash
#SBATCH --job-name=yuagle-app
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
# The web app, using the models the full run picked (config.json). Start it with:
#     bash <yuagle folder>/hpc/go.sh app          (SHARE=1 in front for a public gradio.live link)
set -eo pipefail
if [ -z "${REPO:-}" ] || [ ! -f "$REPO/hpc/common.sh" ]; then
  echo "ERROR: submit this with  bash <your yuagle folder>/hpc/go.sh app"; exit 1
fi
source "$REPO/hpc/common.sh"
[ -f "$WORK/config.json" ] || { echo "ERROR: $WORK/config.json not found - do the full run first (go.sh run)"; exit 1; }
python -m yuagle.check_env --gpu || { echo "ENVIRONMENT CHECK FAILED: see the [FAIL] lines above."; exit 1; }
PORT=${PORT:-7860}
echo "On your laptop run:  ssh -N -L $PORT:$(hostname):$PORT $USER@bouchet.ycrc.yale.edu   then open http://localhost:$PORT"
python "$REPO/app.py" --config "$WORK/config.json" --data data --geo --port "$PORT" ${SHARE:+--share}
