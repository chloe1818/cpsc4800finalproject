#!/bin/bash
# Installs every Python package into an existing environment, in a fixed order that cannot leave
# two OpenCV builds or a wrong PyTorch behind.   bash install_packages.sh /path/to/env/bin/python
set -eo pipefail
PY=${1:?usage: install_packages.sh /path/to/python}
REPO="$(dirname "$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)")"
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
TORCH_INDEX=${TORCH_INDEX-https://download.pytorch.org/whl/cu128}     # CUDA 12.8: runs on every Bouchet GPU, incl. Blackwell
PYV=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
echo "== packages for $PY (Python $PYV)"

echo "== 1/4 PyTorch"
if "$PY" -c "
import torch, torchvision
v = tuple(int(x) for x in (torch.version.cuda or '0.0').split('.')[:2])
assert v >= (12, 8), v" 2>/dev/null; then
  echo "   already installed: $("$PY" -c 'import torch; print(torch.__version__)')"
else
  "$PY" -m pip uninstall -y torch torchvision >/dev/null 2>&1 || true
  "$PY" -m pip install torch torchvision ${TORCH_INDEX:+--index-url "$TORCH_INDEX"} ${TORCH_PIP_ARGS:-}
fi

echo "== 2/4 remove every OpenCV build (exactly one is installed in the next step)"
for i in 1 2; do
  "$PY" -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless >/dev/null 2>&1 || true
done
SITE=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
rm -rf "$SITE/cv2"                                 # leftovers of builds that overwrote each other

echo "== 3/4 the other packages"
if [ "$PYV" = "3.13" ] && [ -z "${NO_LOCK:-}" ] && "$PY" -m pip install --no-deps -r "$REPO/requirements-lock.txt"; then
  echo "   installed the exact tested versions (requirements-lock.txt)"
else
  echo "   !! not using the exact tested versions (Python $PYV or a pinned version is unavailable): installing the newest compatible ones"
  "$PY" -m pip install -r "$REPO/requirements.txt"
  for i in 1 2; do
    "$PY" -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless >/dev/null 2>&1 || true
  done
  rm -rf "$SITE/cv2"
  "$PY" -m pip install --no-deps "opencv-contrib-python-headless>=4.8"
fi

echo "== 4/4 consistency report (a line about ultralytics wanting opencv-python is expected and harmless)"
"$PY" -m pip check || true
"$PY" - <<'PYEOF'
import importlib.metadata as md
cv = sorted(d.metadata["Name"] for d in md.distributions() if str(d.metadata["Name"]).lower().startswith("opencv"))
import cv2, torch
print("OpenCV builds:", cv, "| cv2", cv2.__version__, "| torch", torch.__version__, "| CUDA build", torch.version.cuda)
assert len(cv) == 1, "more than one OpenCV build is installed"
PYEOF
