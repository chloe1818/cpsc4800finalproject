"""Artwork localisation with YOLO (Ultralytics).

Modes
  yolo   your fine-tuned detector (train_detector.py) - weights=runs/.../best.pt
  world  zero-shot YOLO-World with text prompts (no training needed; good baseline/fallback)
  none   no detection, use the whole photo

If nothing is detected the whole photo is used, so the pipeline never fails on a miss.
"""
from __future__ import annotations

import numpy as np

from .utils import load_rgb, resolve_weights

WORLD_PROMPTS = ["painting", "hanging scroll", "framed artwork", "vase", "ceramic jar", "bowl",
                 "sculpture", "statue", "bronze vessel", "folding screen", "textile", "artwork"]


class ArtworkDetector:
    def __init__(self, mode: str = "yolo", weights: str | None = None, conf: float = 0.25,
                 imgsz: int = 640, device=None, prompts=None):
        self.mode, self.conf, self.imgsz, self.device = mode, conf, imgsz, device
        self.model = None
        if mode == "none":
            return
        from ultralytics import YOLO
        if mode == "world":
            self.model = YOLO(resolve_weights(weights or "yolov8s-worldv2.pt"))
            self.model.set_classes(prompts or WORLD_PROMPTS)
        elif mode == "yolo":
            if not weights:
                raise ValueError("mode='yolo' needs weights=path/to/best.pt (see train_detector.py)")
            self.model = YOLO(resolve_weights(weights))
        else:
            raise ValueError(mode)

    def detect(self, img) -> list[dict]:
        if self.model is None:
            return []
        img = load_rgb(img)
        res = self.model.predict(img[..., ::-1], conf=self.conf, imgsz=self.imgsz, device=self.device,
                                 verbose=False)[0]  # ultralytics expects BGR arrays
        out = []
        if res.boxes is None:
            return out
        names = res.names
        for b, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                           res.boxes.cls.cpu().numpy().astype(int)):
            out.append({"box": b.tolist(), "conf": float(c), "label": names.get(k, str(k))})
        return out

    def crop(self, img, pad: float = 0.04):
        """Return (crop, best_detection or None, all_detections). Picks the most prominent artwork:
        confidence x sqrt(area) x closeness to the image centre. best_detection["box"] is the
        padded crop box; best_detection["label"] is the class name (e.g. "artwork", "ceramic",
        or "oid_12345" when the detector was trained with one class per on-view object)."""
        img = load_rgb(img)
        h, w = img.shape[:2]
        dets = self.detect(img)
        if not dets:
            return img, None, dets

        def score(d):
            x0, y0, x1, y1 = d["box"]
            area = (x1 - x0) * (y1 - y0) / (w * h)
            cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
            centre = 1 - min(1.0, np.hypot(cx - 0.5, cy - 0.5) / 0.71)
            return d["conf"] * np.sqrt(area) * (0.5 + 0.5 * centre)

        best = max(dets, key=score)
        x0, y0, x1, y1 = best["box"]
        px, py = (x1 - x0) * pad, (y1 - y0) * pad
        x0, y0 = int(max(0, x0 - px)), int(max(0, y0 - py))
        x1, y1 = int(min(w, x1 + px)), int(min(h, y1 + py))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return img, None, dets
        return img[y0:y1, x0:x1].copy(), {**best, "box": [x0, y0, x1, y1]}, dets


def det_object_id(det) -> int | None:
    """Object id predicted by a per-object detector (class names like 'oid_12345'), else None."""
    if det and str(det.get("label", "")).startswith("oid_"):
        try:
            return int(det["label"][4:])
        except ValueError:
            return None
    return None
