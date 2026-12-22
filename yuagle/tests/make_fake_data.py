"""makes a tiny fake YUAG dataset so we can smoke test the whole pipeline without internet.

  python tests/make_fake_data.py --out fake_data --photos fake_photos
creates fake_data/metadata.csv + images (on-view objects get 3 views) and
fake_photos/<object_id>/*.jpg (composited "gallery photos" of on-view objects).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yuagle.augment import random_photo_aug  # noqa: E402
from yuagle.synth_detection_data import foreground_mask, paste, procedural_background  # noqa: E402


def fake_painting(rng, h=420, w=300):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = rng.integers(150, 240, 3)
    for _ in range(rng.integers(6, 14)):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.circle(img, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(10, 80)), c, -1)
        else:
            pts = rng.integers(0, [w, h], (int(rng.integers(3, 6)), 2)).astype(np.int32)
            cv2.fillPoly(img, [pts], c)
    return cv2.GaussianBlur(img, (3, 3), 0)


def fake_vase(rng, h=400, w=400):
    bg = int(rng.integers(200, 250))
    img = np.full((h, w, 3), bg, np.uint8)
    ys = np.linspace(0.15, 0.9, 40)
    a, b, c = rng.uniform(0.05, 0.2), rng.uniform(0.5, 3), rng.uniform(0.08, 0.14)
    half = (c + a * np.sin(ys * np.pi * b) ** 2 + 0.08 * ys) * w
    left = np.stack([w / 2 - half, ys * h], 1)
    right = np.stack([w / 2 + half, ys * h], 1)[::-1]
    poly = np.concatenate([left, right]).astype(np.int32)
    col = rng.integers(20, 180, 3)
    cv2.fillPoly(img, [poly], tuple(int(x) for x in col))
    for _ in range(rng.integers(2, 6)):    # decoration bands
        y = int(rng.uniform(0.25, 0.8) * h)
        cv2.line(img, (0, y), (w, y), tuple(int(x) for x in rng.integers(0, 255, 3)), int(rng.integers(2, 8)))
        img[(img != bg).any(-1) == False] = bg  # noqa: E712  keeps the background clean
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    img[mask == 0] = bg
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fake_data")
    ap.add_argument("--photos", default="fake_photos")
    ap.add_argument("--n-on", type=int, default=20)
    ap.add_argument("--n-off", type=int, default=60)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(a.n_on + a.n_off):
        oid = 1000 + i
        on = i < a.n_on
        kind = "flat" if rng.random() < 0.5 else "ceramic"
        base = fake_painting(rng) if kind == "flat" else fake_vase(rng)
        n_views = 3 if on else 1
        paths = []
        for v in range(n_views):
            im = base if v == 0 else random_photo_aug(base, rng, max_ops=1, max_severity=1,
                                                      exclude=("crop", "occlusion", "glare"))
            rel = f"images/{oid}_{v}.jpg"
            cv2.imwrite(str(out / rel), im[..., ::-1])
            paths.append(rel)
        rows.append({"object_id": oid, "title": f"Fake {kind} {oid}", "creators": "Unknown",
                     "culture": rng.choice(["Chinese", "Japanese", "Korean"]),
                     "date": f"{rng.integers(1100, 1900)}", "medium": "ink on silk" if kind == "flat" else "stoneware",
                     "classification": "Paintings" if kind == "flat" else "Ceramics", "coarse_class": kind,
                     "department": "Asian Art", "on_view": on, "url": f"https://example.org/{oid}",
                     "rights": "", "image_paths": ";".join(paths)})
        if on:   # fake gallery photos
            pdir = Path(a.photos) / str(oid); pdir.mkdir(parents=True, exist_ok=True)
            for k in range(2):
                scene = procedural_background(480, 640, rng)
                paste(scene, base, foreground_mask(base, kind), rng, kind)
                scene = random_photo_aug(scene, rng, max_ops=2, max_severity=1)
                cv2.imwrite(str(pdir / f"photo{k}.jpg"), scene[..., ::-1])
    pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)
    print(f"wrote {len(rows)} fake objects to {out} and photos to {a.photos}")


if __name__ == "__main__":
    main()
