# Works out every path from where this code lives, so nothing has to be typed or remembered.
# Sourced by go.sh and by every job. To change a location, export that variable before running go.sh.
#
#   <base>/yuagle                 the code (this folder's parent)            -> REPO
#   <base>/data.tar               the dataset from the scraper               -> DATA_TAR
#   <base>/envs/yuagle            the Python environment                     -> YUAGLE_ENV
#   <base>/project/yuagle_work    indexes, models, results, logs, downloads  -> WORK
_hpc_dir="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
export REPO="${REPO:-$(dirname "$_hpc_dir")}"
_base="$(dirname "$REPO")"
export WORK="${WORK:-$_base/project/yuagle_work}"
export YUAGLE_ENV="${YUAGLE_ENV:-$_base/envs/yuagle}"
case "$YUAGLE_ENV" in */*) ;; *) export YUAGLE_ENV="$_base/envs/$YUAGLE_ENV" ;; esac
if [ -z "${DATA_TAR:-}" ]; then
  for _f in "$_base/data.tar" "$WORK/data.tar" "$HOME/data.tar"; do
    if [ -f "$_f" ]; then DATA_TAR="$_f"; break; fi
  done
fi
export DATA_TAR="${DATA_TAR:-}"
# caches and downloads stay next to the project, not in the (small) home folder
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$_base/.cache}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$_base/.conda_pkgs}"
export HF_HOME="${HF_HOME:-$WORK/hf_cache}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$WORK/ultralytics_cfg}"
export YUAGLE_WEIGHTS="${YUAGLE_WEIGHTS:-$WORK/weights}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$WORK/.matplotlib}"
# keep other Python installs out of this environment
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONHOME
