# Sourced at the start of every job: sets the paths and switches to the project's Python.
# It does not need conda or any module at run time: it puts the environment's own python first.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/paths.sh"

# start from a clean set of modules: ones inherited from the login shell (another Python, CUDA, ...)
# can put the wrong libraries in front of the environment's own
if type module >/dev/null 2>&1; then
  module reset >/dev/null 2>&1 || module purge >/dev/null 2>&1 || true
fi
unset VIRTUAL_ENV CONDA_PREFIX CONDA_DEFAULT_ENV

if [ ! -x "$YUAGLE_ENV/bin/python" ]; then
  echo "ERROR: no Python environment at $YUAGLE_ENV"
  echo "       Run the setup first:  bash $REPO/hpc/go.sh setup"
  return 1 2>/dev/null || exit 1
fi
export PATH="$YUAGLE_ENV/bin:$PATH"
export PYTHONPATH="$REPO"
hash -r 2>/dev/null || true

mkdir -p "$WORK/logs" "$YUAGLE_WEIGHTS" "$MPLCONFIGDIR"
cd "$WORK"
echo "[$(date)] host=$(hostname)"
echo "  code   : $REPO"
echo "  work   : $WORK"
echo "  python : $(command -v python)  ($(python -c 'import sys; print(sys.version.split()[0])' 2>&1))"
echo "  data   : ${DATA_TAR:-<none found>}"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
  echo "  gpu    : $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)"
else
  echo "  gpu    : none in this job"
fi
