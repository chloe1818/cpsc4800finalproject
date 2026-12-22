"""Image embedding models: CLIP and DINOv2 (Hugging Face), plus a weight-free baseline.

All embedders return L2-normalised float32 vectors, so cosine similarity = dot product.

Model names you can pass anywhere (--model):
  clip-b32, clip-b16, clip-l14          OpenAI CLIP image towers
  dinov2-s, dinov2-b, dinov2-l          Meta DINOv2 (CLS token; add "+mean" to concat mean patch token)
  colorhist                             HSV colour histogram + HOG (no weights; classic CV baseline)
  clip:/path/to/local_model             any local / HF CLIP checkpoint
  dino:/path/to/local_model             any local / HF DINOv2 checkpoint

Images are padded to a square instead of centre-cropped, so tall scrolls and wide screens
are not cut off.
"""
from __future__ import annotations

import cv2
import numpy as np

from .utils import load_rgb, pad_to_square

MODEL_ZOO = {
    "clip-b32": ("clip", "openai/clip-vit-base-patch32"),
    "clip-b16": ("clip", "openai/clip-vit-base-patch16"),
    "clip-l14": ("clip", "openai/clip-vit-large-patch14"),
    "dinov2-s": ("dino", "facebook/dinov2-small"),
    "dinov2-b": ("dino", "facebook/dinov2-base"),
    "dinov2-l": ("dino", "facebook/dinov2-large"),
    "colorhist": ("colorhist", None),
}

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Embedder:
    name: str = "base"
    dim: int = 0

    def embed(self, images, batch_size: int | None = None, progress: bool = False) -> np.ndarray:
        raise NotImplementedError


def _load_pretrained(cls, path):
    """Load from the local cache without touching the network; download only if it is not cached."""
    import os
    if os.path.isdir(path):
        return cls.from_pretrained(path)
    try:
        return cls.from_pretrained(path, local_files_only=True)
    except Exception:
        if os.environ.get("YUAGLE_LOCAL_ONLY") == "1":      # check_env: a model that is not on disk must fail
            raise
        return cls.from_pretrained(path)


class TorchEmbedder(Embedder):
    def __init__(self, kind: str, path: str, name: str, device: str | None = None,
                 batch_size: int = 64, size: int = 224, pool: str = "cls"):
        import torch
        self.torch = torch
        self.kind, self.name, self.size, self.pool = kind, name, size, pool
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if kind == "clip":
            from transformers import CLIPModel
            self.model = _load_pretrained(CLIPModel, path)
            self.mean, self.std = CLIP_MEAN, CLIP_STD
        else:
            from transformers import AutoModel
            self.model = _load_pretrained(AutoModel, path)
            self.mean, self.std = IMNET_MEAN, IMNET_STD
            patch = getattr(self.model.config, "patch_size", 14)
            self.size = max(patch, (size // patch) * patch)
        self.model.eval().to(self.device)
        self.dim = int(self._forward(self._prep([np.zeros((32, 32, 3), np.uint8)])).shape[1])

    def _prep(self, images):
        torch = self.torch
        arrs = []
        for im in images:
            a = pad_to_square(load_rgb(im))
            a = cv2.resize(a, (self.size, self.size), interpolation=cv2.INTER_AREA
                           if a.shape[0] > self.size else cv2.INTER_CUBIC)
            arrs.append(a)
        x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).float() / 255.0
        mean = torch.tensor(self.mean).view(1, 3, 1, 1)
        std = torch.tensor(self.std).view(1, 3, 1, 1)
        return ((x - mean) / std).to(self.device)

    def _forward(self, x):
        torch = self.torch
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                                    enabled=self.device.startswith("cuda")):
            if self.kind == "clip":
                out = self.model.get_image_features(pixel_values=x)
                if not isinstance(out, torch.Tensor):      # newer transformers return an output object
                    out = getattr(out, "image_embeds", None) if getattr(out, "image_embeds", None) is not None \
                        else out.pooler_output
            else:
                o = self.model(pixel_values=x)
                cls = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
                out = torch.cat([cls, o.last_hidden_state[:, 1:].mean(1)], 1) if self.pool == "cls+mean" else cls
        out = torch.nn.functional.normalize(out.float(), dim=-1)
        return out.cpu().numpy().astype(np.float32)

    def embed(self, images, batch_size=None, progress=False):
        bs = batch_size or self.batch_size
        images = list(images)
        it = range(0, len(images), bs)
        if progress:
            from tqdm import tqdm
            it = tqdm(it, desc=f"embed[{self.name}]")
        feats = [self._forward(self._prep(images[i:i + bs])) for i in it]
        return np.concatenate(feats) if feats else np.zeros((0, self.dim), np.float32)


class ColorHistEmbedder(Embedder):
    """Classic hand-crafted global descriptor: HSV colour histogram + HOG (shape/texture)."""
    name = "colorhist"

    def __init__(self, **_):
        # OpenCV 5 removed HOGDescriptor -> same-size numpy version (1764 dims for a 64x64 image)
        self.hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9) if hasattr(cv2, "HOGDescriptor") else None
        self.dim = 8 * 8 * 4 + 1764

    @staticmethod
    def _hog_numpy(g):
        g = g.astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
        mag, ang = np.hypot(gx, gy), np.rad2deg(np.arctan2(gy, gx)) % 180
        b = np.minimum((ang / 20).astype(int), 8)
        cells = np.zeros((8, 8, 9), np.float32)                      # 8x8 cells of 8x8 px, 9 bins
        for i in range(8):
            for j in range(8):
                sl = (slice(i * 8, i * 8 + 8), slice(j * 8, j * 8 + 8))
                cells[i, j] = np.bincount(b[sl].ravel(), weights=mag[sl].ravel(), minlength=9)
        blocks = [cells[i:i + 2, j:j + 2].ravel() for i in range(7) for j in range(7)]   # 2x2-cell blocks
        return np.concatenate([v / (np.linalg.norm(v) + 1e-6) for v in blocks])

    def _one(self, im):
        a = cv2.resize(pad_to_square(load_rgb(im, max_side=512)), (128, 128), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 4], [0, 180, 0, 256, 0, 256]).ravel()
        h = np.sqrt(h / max(h.sum(), 1e-6))
        gray = cv2.resize(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (64, 64))
        g = self.hog.compute(gray).ravel() if self.hog is not None else self._hog_numpy(gray)
        g = g / max(np.linalg.norm(g), 1e-6)
        v = np.concatenate([h, 0.7 * g]).astype(np.float32)
        return v / max(np.linalg.norm(v), 1e-6)

    def embed(self, images, batch_size=None, progress=False):
        images = list(images)
        if progress:
            from tqdm import tqdm
            images = tqdm(images, desc="embed[colorhist]")
        out = [self._one(im) for im in images]
        return np.stack(out) if out else np.zeros((0, self.dim), np.float32)


def get_embedder(spec: str, device: str | None = None, batch_size: int = 64, size: int = 224) -> Embedder:
    pool = "cls"
    base = spec
    if spec.endswith("+mean"):
        base, pool = spec[: -len("+mean")], "cls+mean"
    if base in MODEL_ZOO:
        kind, path = MODEL_ZOO[base]
    elif ":" in base and base.split(":", 1)[0] in ("clip", "dino"):
        kind, path = base.split(":", 1)
    else:
        raise ValueError(f"Unknown model '{spec}'. Choose from {list(MODEL_ZOO)} or clip:/path, dino:/path")
    if kind == "colorhist":
        return ColorHistEmbedder()
    return TorchEmbedder(kind, path, name=spec, device=device, batch_size=batch_size, size=size, pool=pool)
