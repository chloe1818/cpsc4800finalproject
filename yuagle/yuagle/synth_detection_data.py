"""makes a YOLO training set without hand labelling: catalog images pasted into gallery-like scenes.

catalog photos of 3D objects (ceramics, bronzes, sculpture) are shot on plain backdrops, so we
cut the object out with a simple background colour mask. flat works (paintings, scrolls,
prints) get pasted as rectangles, sometimes with a frame. each scene gets perspective warps,
random lighting, glare, noise and blur, and we get the bounding boxes for free.

val scenes use different objects than train scenes, so val mAP measures how well it generalises to
artworks the detector has never seen.

backgrounds: --backgrounds DIR takes photos of empty gallery walls/rooms (~30 from YUAG
would be ideal). without it, procedural wall/floor backgrounds get generated.

  python -m yuagle.synth_detection_data --data data --out yolo_data --n-train 6000 --n-val 600
  python -m yuagle.synth_detection_data ... --classes coarse   # flat/ceramic/sculpture/... classes
  python -m yuagle.synth_detection_data ... --classes onview --n-train 12000
      # one class per on-view object: the detector finds and names the artwork
      # (we went for 50+ pasted instances per object, so ~12k scenes for ~230 objects)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from .augment import random_photo_aug
from .utils import COARSE_CLASSES, image_paths, load_metadata, load_rgb


# ---------------------------------------------------------------------------
# foreground extraction
# ---------------------------------------------------------------------------

def foreground_mask(img: np.ndarray, coarse: str) -> np.ndarray:
    """uint8 mask (255 = object). flat works -> full rectangle, 3D -> background colour keying."""
    h, w = img.shape[:2]
    full = np.full((h, w), 255, np.uint8)
    if coarse == "flat":
        return full
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = max(2, int(0.03 * min(h, w)))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    if border.std(0).mean() > 18:          # busy border means it's not a studio backdrop, keep the rectangle
        return full
    dist = np.linalg.norm(lab - np.median(border, 0), axis=2)
    dist = cv2.GaussianBlur(dist, (0, 0), 1.5)
    d8 = np.clip(dist * 3, 0, 255).astype(np.uint8)
    _, m = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return full
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.02 * h * w]
    if not keep:
        return full
    m = np.isin(lbl, keep).astype(np.uint8) * 255
    # fill holes (like white glaze that matches a white backdrop)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = cv2.drawContours(np.zeros_like(m), cnts, -1, 255, -1)
    frac = (m > 0).mean()
    if frac < 0.05 or frac > 0.97:
        return full
    return m


def add_frame(img, rng):
    t = int(rng.uniform(0.02, 0.06) * max(img.shape[:2]))
    dark = tuple(int(c) for c in rng.integers(20, 70, 3))
    colours = [dark, (150, 120, 60), (230, 225, 215)]
    col = colours[rng.integers(3)]
    return cv2.copyMakeBorder(img, t, t, t, t, cv2.BORDER_CONSTANT, value=col)


# ---------------------------------------------------------------------------
# backgrounds
# ---------------------------------------------------------------------------

def procedural_background(h, w, rng):
    wall = rng.uniform(150, 240) + rng.normal(0, 8, 3)
    yy = np.linspace(0, 1, h)[:, None, None]
    xx = np.linspace(0, 1, w)[None, :, None]
    light = 1 - 0.25 * rng.random() * ((xx - rng.random()) ** 2 + (yy - rng.random() * 0.5) ** 2)
    bg = np.clip(wall * light * np.ones((h, w, 3)), 0, 255)
    fy = int(h * rng.uniform(0.75, 0.95))                      # floor
    floor = rng.uniform(60, 160) * np.array([1.0, 0.85, 0.65]) * rng.uniform(0.8, 1.1)
    bg[fy:] = floor + rng.normal(0, 6, (h - fy, w, 3))
    for _ in range(rng.integers(0, 3)):                        # wall labels / benches / doorways
        x0, y0 = rng.integers(0, w - 20), rng.integers(0, fy)
        bw, bh = rng.integers(10, w // 6), rng.integers(10, h // 5)
        bg[y0:y0 + bh, x0:x0 + bw] = rng.uniform(40, 250, 3)
    bg += rng.normal(0, 3, bg.shape)
    return np.clip(bg, 0, 255).astype(np.uint8)


def load_background(bg_paths, h, w, rng):
    if not bg_paths:
        return procedural_background(h, w, rng)
    img = load_rgb(bg_paths[rng.integers(len(bg_paths))], max_side=1280)
    ih, iw = img.shape[:2]
    s = max(h / ih, w / iw)
    img = cv2.resize(img, (int(iw * s) + 1, int(ih * s) + 1))
    y, x = rng.integers(0, img.shape[0] - h + 1), rng.integers(0, img.shape[1] - w + 1)
    return img[y:y + h, x:x + w].copy()


# ---------------------------------------------------------------------------
# compositing
# ---------------------------------------------------------------------------

def paste(scene, obj, mask, rng, coarse):
    H, W = scene.shape[:2]
    oh, ow = obj.shape[:2]
    target_h = rng.uniform(0.25, 0.8) * H
    s = min(target_h / oh, 0.9 * W / ow)
    obj = cv2.resize(obj, (max(8, int(ow * s)), max(8, int(oh * s))), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (obj.shape[1], obj.shape[0]), interpolation=cv2.INTER_NEAREST)
    oh, ow = obj.shape[:2]
    # mild perspective (camera off-axis)
    d = rng.uniform(0, 0.12)
    src = np.float32([[0, 0], [ow, 0], [ow, oh], [0, oh]])
    dst = src + rng.uniform(-d, d, (4, 2)).astype(np.float32) * np.float32([ow, oh])
    dst -= dst.min(0)
    M = cv2.getPerspectiveTransform(src, dst)
    nw, nh = int(dst[:, 0].max()) + 1, int(dst[:, 1].max()) + 1
    obj = cv2.warpPerspective(obj, M, (nw, nh))
    mask = cv2.warpPerspective(mask, M, (nw, nh), flags=cv2.INTER_NEAREST)
    if nw >= W or nh >= H:
        return None
    x0 = int(rng.integers(0, W - nw))
    y_hi = H - nh
    if coarse == "flat":
        y0 = int(rng.integers(0, y_hi + 1))
    else:
        y0 = int(rng.integers(int(y_hi * 0.3), y_hi + 1))
    if coarse != "flat" and rng.random() < 0.6:               # plinth under 3D objects
        py = min(H - 1, y0 + nh - 2)
        col = rng.uniform(200, 250)
        scene[py:, max(0, x0 - nw // 8):min(W, x0 + nw + nw // 8)] = col
    alpha = (cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255.0)[..., None]
    gain = rng.uniform(0.75, 1.15)
    roi = scene[y0:y0 + nh, x0:x0 + nw].astype(np.float32)
    scene[y0:y0 + nh, x0:x0 + nw] = np.clip(alpha * obj * gain + (1 - alpha) * roi, 0, 255).astype(np.uint8)
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return None
    return [x0 + xs.min(), y0 + ys.min(), x0 + xs.max(), y0 + ys.max()]


def overlap(a, b):
    """intersection over the smaller box (so a small object pasted inside a big one counts)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / (small + 1e-6)


def make_split(items, n, split, out, bg_paths, rng, size):
    """items: list of (image_path, coarse_class, class_index)."""
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    cache = {}
    for i in tqdm(range(n), desc=f"synth {split}"):
        H = size
        W = int(size * rng.choice([0.75, 1.0, 1.33]))
        scene = load_background(bg_paths, H, W, rng)
        boxes = []
        for _ in range(rng.choice([1, 1, 1, 2, 2, 3])):
            path, coarse, cls = items[rng.integers(len(items))]
            if path not in cache:
                im = load_rgb(path, max_side=640)
                cache[path] = (im, foreground_mask(im, coarse))
                if len(cache) > 2000:
                    cache.pop(next(iter(cache)))
            obj, mask = cache[path]
            if coarse == "flat" and rng.random() < 0.5:
                obj = add_frame(obj, rng)
                mask = np.full(obj.shape[:2], 255, np.uint8)
            for _try in range(5):
                trial = scene.copy()
                box = paste(trial, obj, mask, rng, coarse)
                if box and all(overlap(box, b[1]) < 0.1 for b in boxes):
                    scene = trial
                    boxes.append((cls, box))
                    break
        scene = random_photo_aug(scene, rng, max_ops=2, max_severity=2,
                                 exclude=("crop", "rotation", "perspective", "occlusion"))
        name = f"{split}_{i:06d}"
        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), scene[..., ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        with open(out / "labels" / split / f"{name}.txt", "w") as f:
            for c, (x0, y0, x1, y1) in boxes:
                f.write(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                        f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="yolo_data")
    ap.add_argument("--backgrounds", default=None)
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-val", type=int, default=600)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--classes", choices=["single", "coarse", "onview"], default="single",
                    help="single: one 'artwork' class | coarse: flat/ceramic/sculpture/... | "
                         "onview: one class per on-view object (detector also identifies)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    rng = np.random.default_rng(a.seed)
    meta = load_metadata(a.data)
    views = {}                                   # object_id -> [(path, coarse), ...]
    for _, r in meta.iterrows():
        ps = [p for p in image_paths(r, a.data) if p.exists()]
        if ps:
            views[int(r.object_id)] = [(str(p), r.coarse_class or "other") for p in ps]

    bg_paths = []
    if a.backgrounds:
        bg_paths = sorted(str(p) for p in Path(a.backgrounds).rglob("*")
                          if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        print(f"{len(bg_paths)} background photos")

    if a.classes == "onview":
        # one class per on-view object: the detector finds and names the artwork.
        # train and val use the same objects (they are the classes). if an object has 3+
        # catalog views, its last view is held out for val to test unseen angles.
        onview = sorted(int(o) for o in meta.index[meta["on_view"] == True] if int(o) in views)
        if not onview:
            raise SystemExit("No on-view objects with images in metadata.csv")
        names = [f"oid_{o}" for o in onview]
        train_items, val_items = [], []
        for ci, o in enumerate(onview):
            vs = [(p, c, ci) for p, c in views[o]]
            if len(vs) >= 3:
                train_items += vs[:-1]
                val_items += vs[-1:]
            else:
                train_items += vs
                val_items += vs
        note = f"{len(onview)} on-view objects as classes"
    else:
        # class-agnostic (or coarse) detector: val objects are different from train objects,
        # so val mAP measures how well it generalises to artworks it has never seen.
        coarse = a.classes == "coarse"
        names = COARSE_CLASSES if coarse else ["artwork"]
        oids = np.array(sorted(views))
        rng.shuffle(oids)
        n_val_obj = max(1, int(0.1 * len(oids)))

        def items(obj_ids):
            result = []
            for o in obj_ids:
                for p, c in views[o][:2]:
                    cls = COARSE_CLASSES.index(c) if coarse else 0
                    result.append((p, c, cls))
            return result
        val_items = items(oids[:n_val_obj])
        train_items = items(oids[n_val_obj:])
        note = f"train objects {len(oids) - n_val_obj}, val objects {n_val_obj} (disjoint)"

    out = Path(a.out)
    make_split(train_items, a.n_train, "train", out, bg_paths, rng, a.size)
    make_split(val_items, a.n_val, "val", out, bg_paths, rng, a.size)
    cfg = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
           "names": {i: n for i, n in enumerate(names)}}
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Wrote {out / 'data.yaml'}  ({len(names)} classes; {note})")


if __name__ == "__main__":
    main()
