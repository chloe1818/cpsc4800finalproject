"""pre-downloads all the model weights into the hugging face / ultralytics caches.

we ran this once on a node with internet (a bouchet login node is fine since it's just downloads)
so the GPU jobs never had to wait on downloads:
  export HF_HOME=$PROJECT_DIR/hf_cache
  python -m yuagle.download_weights --models clip-b32 clip-l14 dinov2-s dinov2-b --yolo yolo11n.pt yolo11s.pt
"""
from __future__ import annotations

import argparse

from .embedders import MODEL_ZOO


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["clip-b32", "clip-l14", "dinov2-s", "dinov2-b"])
    ap.add_argument("--yolo", nargs="*", default=["yolo11n.pt", "yolo11s.pt"])
    ap.add_argument("--world", action="store_true", help="also fetch yolov8s-worldv2.pt")
    a = ap.parse_args(argv)

    from huggingface_hub import snapshot_download
    for m in a.models:
        kind, repo = MODEL_ZOO[m.replace("+mean", "")]
        if repo:
            print(f"-> {m}: {repo}")
            snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    if a.yolo or a.world:
        from ultralytics import YOLO
        for w in list(a.yolo) + (["yolov8s-worldv2.pt"] if a.world else []):
            print(f"-> {w}")
            YOLO(w)
    print("done")


if __name__ == "__main__":
    main()
