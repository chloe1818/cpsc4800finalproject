"""Small shared helpers: image loading, metadata loading, coarse object classes."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, ImageOps

Image.MAX_IMAGE_PIXELS = None            # catalog scans can be huge
ImageFile.LOAD_TRUNCATED_IMAGES = True   # a half-downloaded photo should not stop a multi-hour run


def weight_dirs(extra=()):
    """Folders searched for pre-downloaded YOLO weights (so GPU nodes never need to download)."""
    dirs = [Path(d) for d in extra]
    if os.environ.get("YUAGLE_WEIGHTS"):
        dirs.append(Path(os.environ["YUAGLE_WEIGHTS"]))
    if os.environ.get("WORK"):
        dirs += [Path(os.environ["WORK"]) / "weights", Path(os.environ["WORK"])]
    dirs += [Path.cwd() / "weights", Path.cwd()]
    return dirs


def resolve_weights(name: str, extra=()) -> str:
    """'yolo11s.pt' -> full path of the downloaded copy if there is one, else the name unchanged."""
    if str(name).endswith((".yaml", ".yml")) or Path(name).is_file():
        return str(name)
    for d in weight_dirs(extra):
        if (d / Path(name).name).is_file():
            return str(d / Path(name).name)
    return str(name)

# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def load_rgb(src, max_side: int | None = None) -> np.ndarray:
    """Load an image (path, PIL image or array) as an RGB uint8 array."""
    if isinstance(src, np.ndarray):
        img = Image.fromarray(src)
    elif isinstance(src, Image.Image):
        img = src
    else:
        img = Image.open(src)
        img = ImageOps.exif_transpose(img)  # phone photos store rotation in EXIF
    img = img.convert("RGB")
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.BICUBIC)
    return np.asarray(img)


def pad_to_square(img: np.ndarray, fill=None) -> np.ndarray:
    """Pad an RGB array to a square (keeps the whole artwork instead of center-cropping it)."""
    h, w = img.shape[:2]
    s = max(h, w)
    if fill is None:
        fill = img.reshape(-1, 3).mean(0)
    out = np.empty((s, s, 3), dtype=img.dtype)
    out[:] = np.asarray(fill, dtype=img.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    out[y0:y0 + h, x0:x0 + w] = img
    return out


def seed_everything(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def load_metadata(data_dir) -> pd.DataFrame:
    """Read data/metadata.csv written by yuagle.scrape (index = object_id)."""
    df = pd.read_csv(Path(data_dir) / "metadata.csv", dtype={"object_id": int})
    if "on_view" in df.columns:
        df["on_view"] = df["on_view"].map(_to_bool)
    for col in ["title", "creators", "culture", "date", "medium", "classification",
                "coarse_class", "url", "image_paths"]:
        if col in df.columns:
            df[col] = df[col].fillna("")
    return df.set_index("object_id", drop=False)


def _to_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and not pd.isna(v):
        return bool(v)
    s = str(v).strip().lower()
    if s in {"true", "1", "yes", "y", "on view"}:
        return True
    if s in {"false", "0", "no", "n", "not on view"}:
        return False
    return None


def image_paths(row, data_dir) -> list[Path]:
    """All downloaded views for one metadata row (view 0 = primary catalog image)."""
    rels = [p for p in str(row.get("image_paths", "")).split(";") if p]
    return [Path(data_dir) / p for p in rels]


# ---------------------------------------------------------------------------
# Coarse classes (used for YOLO multi-class training and foreground extraction)
# ---------------------------------------------------------------------------

COARSE_CLASSES = ["flat", "ceramic", "sculpture", "metalwork", "textile", "other"]

_RULES = [
    ("flat", ["painting", "scroll", "album", "calligraph", "screen", "print", "woodblock",
              "drawing", "photograph", "fan", "rubbing", "manuscript", "ink on", "book"]),
    ("ceramic", ["ceramic", "porcelain", "stoneware", "earthenware", "pottery", "celadon",
                 "glaze", "terracotta", "faience"]),
    ("sculpture", ["sculpture", "figure", "statue", "carving", "jade", "stone", "ivory",
                   "wood"]),
    ("metalwork", ["metal", "bronze", "gold", "silver", "copper", "iron", "brass", "pewter"]),
    ("textile", ["textile", "costume", "embroider", "kimono", "robe", "silk", "brocade",
                 "tapestry", "rug", "carpet"]),
]


def coarse_class(classification: str = "", medium: str = "") -> str:
    """Map YUAG 'Classification' (falling back to 'Medium') to one of COARSE_CLASSES.

    Classification is checked first so 'Paintings' + 'ink on silk' stays 'flat', not 'textile'.
    """
    for text in (str(classification).lower(), str(medium).lower()):
        if not text or text == "nan":
            continue
        for name, keys in _RULES:
            if any(k in text for k in keys):
                return name
    return "other"
