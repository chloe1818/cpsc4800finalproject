"""embedding index over the whole asian art collection (one index per model).

every downloaded view of every object gets one row. on-view objects usually have a few
views (front / side / detail), which helps for 3D objects. search scores an object by its
best matching view (max pooling).

building one:
  python -m yuagle.index --data data --model dinov2-b --out indexes/dinov2-b
  python -m yuagle.index --data data --model clip-l14 --out indexes/clip-l14 --aug 3
    (--aug N adds N randomly corrupted copies of each on-view image, which usually raises
     top-1 on real photos. the seeds are different from evaluate.py's, and we report results with and
     without it so it's clear the test set didn't leak into the index.)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .augment import random_photo_aug
from .embedders import get_embedder
from .utils import image_paths, load_metadata, load_rgb


class ArtIndex:
    def __init__(self, emb: np.ndarray, entries: pd.DataFrame, model: str):
        order = np.argsort(entries["object_id"].to_numpy(), kind="stable")
        self.emb = np.ascontiguousarray(emb[order].astype(np.float32))
        self.entries = entries.iloc[order].reset_index(drop=True)
        self.model = model
        self.oids = self.entries["object_id"].to_numpy()
        self.uniq, self.starts = np.unique(self.oids, return_index=True)

    # -- saving / loading --------------------------------------------------
    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "emb.npy", self.emb)
        self.entries.to_csv(out / "entries.csv", index=False)
        (out / "info.json").write_text(json.dumps({"model": self.model, "n": len(self.entries),
                                                   "dim": int(self.emb.shape[1])}, indent=2))

    @classmethod
    def load(cls, d):
        d = Path(d)
        info = json.loads((d / "info.json").read_text())
        return cls(np.load(d / "emb.npy"), pd.read_csv(d / "entries.csv"), info["model"])

    # -- search ------------------------------------------------------------
    def search(self, q: np.ndarray, k: int = 5, oid_filter=None, chunk: int = 1024):
        """q: (M, D) normalised queries -> list (per query) of [(object_id, score), ...]."""
        q = np.atleast_2d(q).astype(np.float32)
        if oid_filter is not None:
            keep = np.isin(self.oids, np.fromiter(oid_filter, dtype=self.oids.dtype))
            emb, oids = self.emb[keep], self.oids[keep]
            uniq, starts = np.unique(oids, return_index=True)
        else:
            emb, uniq, starts = self.emb, self.uniq, self.starts
        if len(uniq) == 0:
            return [[] for _ in range(len(q))]
        k = min(k, len(uniq))
        results = []
        for i in range(0, len(q), chunk):
            s = q[i:i + chunk] @ emb.T
            agg = np.maximum.reduceat(s, starts, axis=1)          # best view per object
            top = np.argpartition(-agg, k - 1, axis=1)[:, :k]
            for r in range(len(top)):
                idx = top[r][np.argsort(-agg[r, top[r]])]
                results.append([(int(uniq[j]), float(agg[r, j])) for j in idx])
        return results

    def object_embeddings(self, primary_only: bool = True):
        """one vector per object (primary catalog image, or the mean of all non-augmented views)."""
        e = self.entries
        mask = (e["aug"] == 0) & ((e["view"] == 0) if primary_only else True)
        sub = e[mask]
        emb = self.emb[mask.to_numpy()]
        oids, starts = np.unique(sub["object_id"].to_numpy(), return_index=True)
        sums = np.add.reduceat(emb, starts, axis=0)
        sums /= np.linalg.norm(sums, axis=1, keepdims=True) + 1e-8
        return oids, sums.astype(np.float32)


def build_index(data_dir, model: str, out_dir=None, aug: int = 0, seed: int = 12345,
                device=None, batch_size: int = 64, size: int = 224, embedder=None) -> ArtIndex:
    meta = load_metadata(data_dir)
    rows = []
    for _, r in meta.iterrows():
        for v, p in enumerate(image_paths(r, data_dir)):
            if p.exists():
                rows.append({"object_id": int(r.object_id), "view": v, "aug": 0, "path": str(p)})
    entries = pd.DataFrame(rows)
    if entries.empty:
        raise SystemExit("No images found - run yuagle.scrape first.")
    emb_model = embedder or get_embedder(model, device=device, batch_size=batch_size, size=size)
    print(f"Embedding {len(entries)} images ({entries.object_id.nunique()} objects) with {model}")

    feats = []
    bs = 256
    for i in tqdm(range(0, len(entries), bs), desc="images"):
        imgs = [load_rgb(p, max_side=800) for p in entries.path.iloc[i:i + bs]]
        feats.append(emb_model.embed(imgs, batch_size=batch_size))
    emb = np.concatenate(feats)

    if aug > 0:  # extra corrupted copies of the on-view references
        onview = set(meta.index[meta["on_view"] == True])
        base = entries[entries.object_id.isin(onview)]
        rng = np.random.default_rng(seed)
        aug_rows, aug_feats, buf = [], [], []
        for _, r in tqdm(base.iterrows(), total=len(base), desc=f"aug x{aug}"):
            img = load_rgb(r.path, max_side=800)
            for a in range(1, aug + 1):
                buf.append(random_photo_aug(img, rng))
                aug_rows.append({**r.to_dict(), "aug": a})
            if len(buf) >= 256:
                aug_feats.append(emb_model.embed(buf, batch_size=batch_size))
                buf = []
        if buf:
            aug_feats.append(emb_model.embed(buf, batch_size=batch_size))
        if aug_rows:
            entries = pd.concat([entries, pd.DataFrame(aug_rows)], ignore_index=True)
            emb = np.concatenate([emb] + aug_feats)

    idx = ArtIndex(emb, entries, model)
    if out_dir:
        idx.save(out_dir)
        print(f"Saved index -> {out_dir}  ({len(entries)} rows, dim {emb.shape[1]})")
    return idx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--aug", type=int, default=0)
    ap.add_argument("--size", type=int, default=224, help="input resolution (try 336/448 for DINOv2)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    build_index(a.data, a.model, a.out, aug=a.aug, device=a.device, batch_size=a.batch_size, size=a.size)


if __name__ == "__main__":
    main()
