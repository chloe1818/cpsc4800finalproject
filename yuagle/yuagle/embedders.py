"""image embedding models: CLIP and DINOv2 (hugging face), plus a baseline with no weights.

all embedders return L2-normalised float32 vectors, so cosine similarity = dot product.

model names that work anywhere (--model):
  clip-b32, clip-b16, clip-l14          openai CLIP image towers
  dinov2-s, dinov2-b, dinov2-l          meta DINOv2 (CLS token, "+mean" also concats the mean patch token)
  colorhist                             HSV colour histogram + HOG (no weights, classic CV baseline)
  clip:/path/to/local_model             any local / HF CLIP checkpoint
  dino:/path/to/local_model             any local / HF DINOv2 checkpoint

images get padded to a square instead of centre cropped, so tall scrolls and wide screens
don't get cut off.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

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


class TorchEmbedder:
    def __init__(self, kind: str, path: str, name: str, device: str | None = None,
                 batch_size: int = 64, size: int = 224, pool: str = "cls"):
        self.kind, self.name, self.size, self.pool = kind, name, size, pool
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if kind == "clip":
            from transformers import CLIPModel
            self.model = CLIPModel.from_pretrained(path)
            self.mean, self.std = CLIP_MEAN, CLIP_STD
        else:
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(path)
            self.mean, self.std = IMNET_MEAN, IMNET_STD
            patch = getattr(self.model.config, "patch_size", 14)
            self.size = max(patch, (size // patch) * patch)
        self.model.eval().to(self.device)
        self.dim = int(self._forward(self._prep([np.zeros((32, 32, 3), np.uint8)])).shape[1])

    def _prep(self, images):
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
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                                    enabled=self.device.startswith("cuda")):
            if self.kind == "clip":
                out = self.model.get_image_features(pixel_values=x)
                if not isinstance(out, torch.Tensor):      # newer transformers versions return an output object
                    if getattr(out, "image_embeds", None) is not None:
                        out = out.image_embeds
                    else:
                        out = out.pooler_output
            else:
                o = self.model(pixel_values=x)
                if getattr(o, "pooler_output", None) is not None:
                    cls = o.pooler_output
                else:
                    cls = o.last_hidden_state[:, 0]
                if self.pool == "cls+mean":
                    out = torch.cat([cls, o.last_hidden_state[:, 1:].mean(1)], 1)
                else:
                    out = cls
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


class ColorHistEmbedder:
    """classic hand-crafted global descriptor: HSV colour histogram + HOG (shape/texture)."""
    name = "colorhist"

    def __init__(self, **_):
        self.hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
        self.dim = 8 * 8 * 4 + int(self.hog.getDescriptorSize())

    def _one(self, im):
        a = cv2.resize(pad_to_square(load_rgb(im, max_side=512)), (128, 128), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 4], [0, 180, 0, 256, 0, 256]).ravel()
        h = np.sqrt(h / max(h.sum(), 1e-6))
        g = self.hog.compute(cv2.resize(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (64, 64))).ravel()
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


def get_embedder(spec: str, device: str | None = None, batch_size: int = 64, size: int = 224):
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
