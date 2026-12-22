#!/bin/bash
#SBATCH --job-name=yuagle-setup
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=02:00:00
# One-time setup, run as a job (YCRC does not allow building environments on the login node):
#     bash <yuagle folder>/hpc/go.sh setup
# 1. Python 3.13 environment   2. packages (exact tested versions)   3. model downloads
# 4. environment check         5. the whole pipeline on a tiny fake dataset (CPU, a few minutes)
# It ends with "SETUP OK" only if all five worked. Safe to run again: finished parts are reused.
set -eo pipefail
if [ -z "${SLURM_JOB_ID:-}" ]; then
  echo "Run the setup as a job:  bash $(dirname "$(readlink -f "$0")")/go.sh setup"; exit 1
fi
if [ -z "${REPO:-}" ] || [ ! -f "$REPO/hpc/paths.sh" ]; then
  echo "ERROR: submit this with  bash <your yuagle folder>/hpc/go.sh setup"; exit 1
fi
source "$REPO/hpc/paths.sh"
mkdir -p "$WORK/logs" "$YUAGLE_WEIGHTS" "$(dirname "$YUAGLE_ENV")"
rm -f "$WORK/.setup_ok"
PYV=${PYV:-3.13}
step() { echo; echo "########## $* ##########"; }

step "1/5 Python environment ($YUAGLE_ENV)"
if type module >/dev/null 2>&1; then
  module reset >/dev/null 2>&1 || module purge >/dev/null 2>&1 || true
  module load miniconda >/dev/null 2>&1 || module load Miniconda >/dev/null 2>&1 || module load miniforge >/dev/null 2>&1 || true
fi
cur=""
[ -x "$YUAGLE_ENV/bin/python" ] && cur=$("$YUAGLE_ENV/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo broken)
if [ "$cur" = "$PYV" ] && [ -z "${FRESH:-}" ]; then
  echo "reusing the existing Python $cur environment"
else
  if [ -n "$cur" ]; then
    echo "replacing the existing environment (Python $cur) with Python $PYV"
    case "$YUAGLE_ENV" in */envs/*) rm -rf "$YUAGLE_ENV" ;; *) echo "ERROR: refusing to delete $YUAGLE_ENV (not inside an envs/ folder)"; exit 1 ;; esac
  fi
  command -v conda >/dev/null 2>&1 || { echo "ERROR: conda not found (module load miniconda failed)"; exit 1; }
  conda create -y -p "$YUAGLE_ENV" "python=$PYV" pip || {
    echo "!! Python $PYV is not available from conda here; trying 3.12 (packages then use the newest compatible versions)"
    rm -rf "$YUAGLE_ENV"; conda create -y -p "$YUAGLE_ENV" python=3.12 pip; }
fi
export PATH="$YUAGLE_ENV/bin:$PATH" PYTHONPATH="$REPO"
hash -r 2>/dev/null || true
[ "$(readlink -f "$(command -v python)")" = "$(readlink -f "$YUAGLE_ENV/bin/python")" ] || { echo "ERROR: wrong python on PATH: $(command -v python)"; exit 1; }

step "2/5 packages"
bash "$REPO/hpc/install_packages.sh" "$YUAGLE_ENV/bin/python"

step "3/5 model downloads"
MODELS=${MODELS:-"clip-b32 clip-l14 dinov2-s dinov2-b"}
YOLOS=${YOLOS:-"yolo11n.pt yolo11s.pt"}
cd "$WORK"
python -m yuagle.download_weights --models $MODELS --yolo $YOLOS

step "4/5 environment check"
python -m yuagle.check_env --models $MODELS --yolo $YOLOS

step "5/5 self-test: the whole pipeline on a tiny fake dataset (CPU)"
python "$REPO/run_all.py" --selftest --work "$WORK/selftest" --device cpu --workers 2

date > "$WORK/.setup_ok"
echo
echo "SETUP OK  -  next:  bash $REPO/hpc/go.sh quick"
