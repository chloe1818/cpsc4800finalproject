"""Download every model the pipeline needs, once, so GPU jobs never wait on (or fail because of) downloads.

  python -m yuagle.download_weights --models clip-b32 clip-l14 dinov2-s dinov2-b --yolo yolo11n.pt yolo11s.pt

* CLIP / DINOv2 go to the Hugging Face cache ($HF_HOME). Each one is loaded once here, which downloads
  exactly the files the pipeline will read later.
* YOLO starting weights go to $YUAGLE_WEIGHTS (default: $WORK/weights, else ./weights).
* The font YOLO uses for its training plots goes to $YOLO_CONFIG_DIR.
Already-downloaded files are skipped.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from .utils import resolve_weights


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=["clip-b32", "clip-l14", "dinov2-s", "dinov2-b"])
    ap.add_argument("--yolo", nargs="*", default=["yolo11n.pt", "yolo11s.pt"])
    ap.add_argument("--dir", default=None, help="folder for YOLO weights")
    a = ap.parse_args(argv)

    from .embedders import get_embedder
    for m in a.models:
        print(f"-> {m}", flush=True)
        get_embedder(m, device="cpu")                      # local cache first; downloads if missing

    wdir = Path(a.dir or os.environ.get("YUAGLE_WEIGHTS") or
                (Path(os.environ["WORK"]) / "weights" if os.environ.get("WORK") else "weights"))
    wdir.mkdir(parents=True, exist_ok=True)
    if a.yolo:
        from ultralytics import YOLO
        cwd = os.getcwd()
        os.chdir(wdir)                                     # YOLO downloads missing weights into the current folder
        try:
            for w in a.yolo:
                have = resolve_weights(w)
                if Path(have).is_file():
                    print(f"-> {w}: already at {have}", flush=True)
                    continue
                print(f"-> {w}", flush=True)
                YOLO(w)
                assert (wdir / w).is_file(), f"{w} was not downloaded into {wdir}"
        finally:
            os.chdir(cwd)
        try:
            from ultralytics.utils.checks import check_font
            check_font("Arial.ttf")
        except Exception as e:                             # plots only; not fatal
            print("(font download skipped:", e, ")")
    print("downloads done")


if __name__ == "__main__":
    main()
