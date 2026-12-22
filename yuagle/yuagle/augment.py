"""photo-realistic corruptions with 3 severity levels.

we use these in three places:
  * evaluate.py   - making test queries from catalog images (each keeps its object_id as ground truth)
  * index.py      - optional extra augmented reference embeddings (--aug N)
  * synth_detection_data.py - making the composited training scenes look like phone photos

every transform is f(img: RGB uint8 array, severity: 1..3, rng) -> RGB uint8 array.
severity 0 means unchanged.
"""
from __future__ import annotations

import cv2
import numpy as np

LEVELS = {
    "brightness":  [0.70, 0.50, 0.33],   # darkening factor (sometimes flipped to overexpose)
    "contrast":    [0.70, 0.50, 0.30],
    "rotation":    [8, 18, 30],          # degrees
    "perspective": [0.06, 0.12, 0.20],   # corner shift as a fraction of the side
    "crop":        [0.80, 0.60, 0.40],   # fraction of the area kept (partial view)
    "noise":       [8, 18, 32],          # gaussian sigma
    "blur":        [1.5, 3.0, 5.0],      # gaussian sigma / motion length scale
    "glare":       [0.35, 0.60, 0.85],   # peak intensity of the reflection
    "occlusion":   [0.10, 0.20, 0.35],   # fraction of the area covered
    "color_temp":  [0.08, 0.16, 0.25],   # warm/cool white balance shift
    "jpeg":        [50, 25, 10],         # jpeg quality
    "low_res":     [0.50, 0.30, 0.15],   # downscale factor (photo taken from far away)
}


def _wall_color(rng):
    g = rng.uniform(140, 235)
    tint = rng.normal(0, 6, 3)
    return tuple(float(np.clip(g + t, 0, 255)) for t in tint)


def brightness(img, s, rng):
    f = LEVELS["brightness"][s - 1]
    if rng.random() < 0.3:          # overexposed instead of dark
        f = 1.0 + (1.0 - f) * 1.2
    return np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)


def contrast(img, s, rng):
    a = LEVELS["contrast"][s - 1]
    x = img.astype(np.float32)
    m = x.mean()
    return np.clip((x - m) * a + m, 0, 255).astype(np.uint8)


def rotation(img, s, rng):
    ang = LEVELS["rotation"][s - 1] * rng.choice([-1, 1]) * rng.uniform(0.8, 1.0)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), borderValue=_wall_color(rng))


def perspective(img, s, rng):
    h, w = img.shape[:2]
    d = LEVELS["perspective"][s - 1]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jit = rng.uniform(0.3 * d, d, (4, 2)) * np.float32([w, h])
    dst = src + jit * np.float32([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    return cv2.warpPerspective(img, M, (w, h), borderValue=_wall_color(rng))


def crop(img, s, rng):
    h, w = img.shape[:2]
    k = np.sqrt(LEVELS["crop"][s - 1])
    ch, cw = max(8, int(h * k)), max(8, int(w * k))
    y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    return img[y:y + ch, x:x + cw].copy()


def noise(img, s, rng):
    sig = LEVELS["noise"][s - 1]
    return np.clip(img.astype(np.float32) + rng.normal(0, sig, img.shape), 0, 255).astype(np.uint8)


def blur(img, s, rng):
    sig = LEVELS["blur"][s - 1] * max(img.shape[:2]) / 512
    if rng.random() < 0.5:
        return cv2.GaussianBlur(img, (0, 0), sig)
    L = max(3, int(sig * 3) | 1)                      # motion blur (shaky hand)
    k = np.zeros((L, L), np.float32)
    k[L // 2, :] = 1.0 / L
    R = cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), rng.uniform(0, 180), 1.0)
    k = cv2.warpAffine(k, R, (L, L))
    return cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))


def glare(img, s, rng):
    """reflection from the gallery lights / display case glass (screen blend)."""
    h, w = img.shape[:2]
    inten = LEVELS["glare"][s - 1]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = img.astype(np.float32) / 255
    for _ in range(rng.integers(1, 3)):
        cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        rx, ry = rng.uniform(0.08, 0.30) * w, rng.uniform(0.05, 0.25) * h
        th = rng.uniform(0, np.pi)
        xr = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)
        yr = -(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)
        g = np.exp(-((xr / rx) ** 2 + (yr / ry) ** 2) * 1.5)[..., None] * inten
        out = 1 - (1 - out) * (1 - g)
    return (out * 255).astype(np.uint8)


def occlusion(img, s, rng):
    """a visitor / pillar / label covering part of the object, coming in from an edge."""
    h, w = img.shape[:2]
    frac = LEVELS["occlusion"][s - 1]
    out = img.copy()
    color = tuple(int(c) for c in rng.integers(20, 120, 3))
    if rng.random() < 0.5:   # vertical slab from the left/right
        bw = int(w * frac)
        x0 = 0 if rng.random() < 0.5 else w - bw
        out[:, x0:x0 + bw] = color
    else:                    # blob from the bottom (a head / shoulder)
        area = frac * h * w                       # only the top half of the ellipse shows
        ax = int(np.sqrt(area / np.pi) * rng.uniform(0.9, 1.4))
        ay = int(2 * area / (np.pi * max(ax, 1)))
        cv2.ellipse(out, (int(rng.uniform(0.2, 0.8) * w), h), (max(ax, 1), max(ay, 1)), 0, 0, 360,
                    color, -1)
    return out


def color_temp(img, s, rng):
    t = LEVELS["color_temp"][s - 1] * (1 if rng.random() < 0.75 else -1)  # mostly warm lights
    x = img.astype(np.float32)
    x[..., 0] *= 1 + t
    x[..., 2] *= 1 - t
    return np.clip(x, 0, 255).astype(np.uint8)


def jpeg(img, s, rng):
    q = LEVELS["jpeg"][s - 1]
    ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()


def low_res(img, s, rng):
    f = LEVELS["low_res"][s - 1]
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def phone(img, s, rng):
    """realistic combo: off-angle + lighting + glare + sensor noise + compression."""
    out = perspective(img, s, rng)
    out = rotation(out, max(1, s - 1), rng)
    out = brightness(out, s, rng) if rng.random() < 0.5 else color_temp(out, s, rng)
    if rng.random() < 0.6:
        out = glare(out, s, rng)
    if rng.random() < 0.4:
        out = crop(out, s, rng)
    out = noise(out, max(1, s - 1), rng)
    return jpeg(out, max(1, s - 1), rng)


TRANSFORMS = {
    "brightness": brightness, "contrast": contrast, "rotation": rotation,
    "perspective": perspective, "crop": crop, "noise": noise, "blur": blur, "glare": glare,
    "occlusion": occlusion, "color_temp": color_temp, "jpeg": jpeg, "low_res": low_res,
    "phone": phone,
}


def apply(img: np.ndarray, name: str, severity: int, seed: int = 0) -> np.ndarray:
    if severity <= 0 or name == "clean":
        return img
    return TRANSFORMS[name](img, int(severity), np.random.default_rng(seed))


def random_photo_aug(img: np.ndarray, rng: np.random.Generator, max_ops: int = 3,
                     max_severity: int = 2, exclude=()) -> np.ndarray:
    """random chain of mild corruptions (index-side augmentation, detector training)."""
    names = [n for n in TRANSFORMS if n not in ("phone", *exclude)]
    for n in rng.choice(names, size=rng.integers(1, max_ops + 1), replace=False):
        img = TRANSFORMS[n](img, int(rng.integers(1, max_severity + 1)), rng)
    return img
