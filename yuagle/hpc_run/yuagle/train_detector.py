"""Fine-tune a COCO-pretrained YOLO on the synthetic scenes (and optionally real labelled photos).

  python -m yuagle.train_detector --data yolo_data/data.yaml --weights yolo11n.pt --epochs 50
  python -m yuagle.train_detector --eval-only --weights runs/detect/artwork/weights/best.pt \
         --data real_labeled/data.yaml          # mAP on hand-labelled real gallery photos

Tip: label ~50-100 of your real gallery photos (Roboflow / CVAT / Label Studio, YOLO export)
and use them as the val set - that is the honest "detection quality" number for the report.
"""
from __future__ import annotations

import argparse


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data.yaml")
    ap.add_argument("--weights", default="yolo11n.pt", help="yolo11n.pt / yolo11s.pt (pretrained) or a .yaml (scratch)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None, help="0 for first GPU, 'cpu' for CPU")
    ap.add_argument("--project", default="runs/detect")
    ap.add_argument("--name", default="artwork")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args(argv)

    from ultralytics import YOLO
    from .utils import resolve_weights
    model = YOLO(resolve_weights(a.weights))
    if a.eval_only:
        m = model.val(data=a.data, imgsz=a.imgsz, device=a.device, batch=a.batch)
        print(f"mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}  P={m.box.mp:.3f}  R={m.box.mr:.3f}")
        return
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                project=a.project, name=a.name, workers=a.workers, exist_ok=True,
                # built-in augs on top of our synthetic ones; no vertical flips for artworks
                fliplr=0.5, flipud=0.0, degrees=5, perspective=0.0005, hsv_v=0.5, mosaic=1.0)
    m = model.val(data=a.data, imgsz=a.imgsz, device=a.device)
    print(f"[synthetic val] mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}")
    print(f"Best weights: {a.project}/{a.name}/weights/best.pt")


if __name__ == "__main__":
    main()
