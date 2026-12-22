"""the whole yuagle pipeline: photo -> (detect -> crop -> embed -> identify) -> 5 similar off-view works.

    from yuagle.pipeline import YUAGle
    app = YUAGle(data_dir="data", id_index="indexes/dinov2-b", rec_index="indexes/clip-l14",
                 detector_mode="yolo", detector_weights="runs/detect/artwork/weights/best.pt",
                 geo_rerank=True)
    out = app.run("photo.jpg")
    out["match"], out["recommendations"]
"""
from __future__ import annotations

import numpy as np

from .detector import ArtworkDetector, det_object_id
from .embedders import get_embedder
from .index import ArtIndex
from .utils import load_metadata, load_rgb


class Recommender:
    """visually similar objects, preferring works that aren't on view.

    score = cosine + lam_class*[same classification] + lam_culture*[same culture]
    then MMR (maximal marginal relevance) so the 5 results aren't near copies of each other.
    lam_class = lam_culture = 0 and mmr = 0 gives the pure visual ablation.
    """

    def __init__(self, meta, rec_index: ArtIndex, on_view: set):
        self.meta = meta
        self.oids, self.vecs = rec_index.object_embeddings(primary_only=True)
        self.pos = {int(o): i for i, o in enumerate(self.oids)}
        cm = meta.reindex(self.oids)
        self.cls = cm["classification"].fillna("").to_numpy()
        self.cult = cm["culture"].fillna("").to_numpy()
        self.off = np.array([int(o) not in on_view for o in self.oids])

    def recommend(self, oid=None, q=None, k=5, pool="off", lam_class=0.03,
                  lam_culture=0.03, mmr=0.25, dup_thr=0.97):
        """pool: 'off' = only off-view works (our default), 'prefer' = off-view first then
        fill with on-view, 'any' = the whole collection."""
        if oid is not None and oid in self.pos:
            q = self.vecs[self.pos[oid]]
        if q is None:
            return []
        sims = self.vecs @ q
        score = sims.copy()
        valid = sims < dup_thr                                   # drop duplicate photos / pairs
        if oid is not None and oid in self.pos:
            i = self.pos[oid]
            valid[i] = False
            if self.cls[i]:
                score += lam_class * (self.cls == self.cls[i])
            if self.cult[i]:
                score += lam_culture * (self.cult == self.cult[i])
        pools = self.make_pools(valid, pool)
        if sum(int(p.sum()) for p in pools) < k:     # duplicate filter too strict, so keep everything except itself
            valid = np.ones(len(sims), bool)
            if oid is not None and oid in self.pos:
                valid[self.pos[oid]] = False
            pools = self.make_pools(valid, pool)
        chosen = []
        for pool in pools:
            idx = np.where(pool)[0]
            cand = list(idx[np.argsort(-score[idx])][:200])
            while cand and len(chosen) < k:
                if chosen and mmr > 0:
                    red = np.max(self.vecs[cand] @ self.vecs[chosen].T, axis=1)
                    j = cand[int(np.argmax((1 - mmr) * score[cand] - mmr * red))]
                else:
                    j = cand[0]
                chosen.append(j)
                cand.remove(j)
            if len(chosen) >= k:
                break
        return [(int(self.oids[j]), float(sims[j])) for j in chosen]

    def make_pools(self, valid, pool):
        if pool == "off":
            return [valid & self.off]
        if pool == "prefer":
            return [valid & self.off, valid & ~self.off]
        if pool == "any":
            return [valid]
        raise KeyError(pool)


class YUAGle:
    def __init__(self, data_dir="data", id_index="indexes/dinov2-b", rec_index=None,
                 detector_mode="none", detector_weights=None, geo_rerank=False,
                 gallery="onview", device=None, tau=None, margin=None, det_weight=0.15):
        self.meta = load_metadata(data_dir)
        self.id_index = ArtIndex.load(id_index)
        self.id_emb = get_embedder(self.id_index.model, device=device)
        if rec_index and rec_index != id_index:
            self.rec_index = ArtIndex.load(rec_index)
            self.rec_emb = get_embedder(self.rec_index.model, device=device)
        else:
            self.rec_index, self.rec_emb = self.id_index, self.id_emb
        self.on_view = set(int(o) for o in self.meta.index[self.meta["on_view"] == True])
        self.recommender = Recommender(self.meta, self.rec_index, self.on_view)
        self.gallery = self.on_view if (gallery == "onview" and self.on_view) else None
        self.detector = ArtworkDetector(detector_mode, detector_weights, device=device)
        self.geo = None
        if geo_rerank:
            from .rerank import GeoVerifier
            self.geo = GeoVerifier(self.id_index.entries)
        # confidence thresholds, calibrated with `evaluate real` (it prints suggested values)
        self.tau = 0.5 if tau is None else tau
        self.margin = 0.02 if margin is None else margin
        self.det_weight = det_weight

    # ------------------------------------------------------------------
    def info(self, oid: int) -> dict:
        r = self.meta.loc[oid]
        keys = ["object_id", "title", "creators", "culture", "date", "medium", "classification",
                "on_view", "url", "image_paths", "rights"]
        out = {}
        for k in keys:
            v = r[k] if k in r else ""
            if isinstance(v, np.generic):          # numpy scalars -> plain python (bool checks, JSON)
                v = v.item()
            if isinstance(v, float) and np.isnan(v):
                v = None if k == "on_view" else ""
            out[k] = v
        out["object_id"] = int(oid)
        return out

    def embed_query(self, crop, embedder):
        """averages the full crop and a slightly tighter centre crop (cheap test-time augmentation)."""
        h, w = crop.shape[:2]
        dy, dx = int(0.06 * h), int(0.06 * w)
        views = [crop, crop[dy:h - dy, dx:w - dx]] if min(h, w) > 64 else [crop]
        v = embedder.embed(views).mean(0)
        return v / (np.linalg.norm(v) + 1e-8)

    def identify(self, img, k: int = 5, use_detector: bool = True, use_geo: bool = True,
                 use_det_vote: bool = True):
        """embedding search over the on-view objects, combined with the detector's own guess when the
        detector was trained with one class per on-view object:
            score(oid) = cosine + det_weight * detector_confidence * [detector says oid]
        """
        img = load_rgb(img, max_side=1600)
        crop, best, dets = self.detector.crop(img) if use_detector else (img, None, [])
        q = self.embed_query(crop, self.id_emb)
        cands = self.id_index.search(q[None], k=max(k, 10), oid_filter=self.gallery)[0]
        det_oid = det_object_id(best)
        if use_det_vote and det_oid is not None and det_oid in self.meta.index:
            if det_oid not in {o for o, _ in cands}:
                cands += self.id_index.search(q[None], k=1, oid_filter=[det_oid])[0]
            boosted = []
            for o, s in cands:
                if o == det_oid:
                    s = s + self.det_weight * best["conf"]
                boosted.append((o, s))
            cands = sorted(boosted, key=lambda t: -t[1])
        inliers = {}
        if self.geo is not None and use_geo:
            cands, inliers = self.geo.rerank(crop, cands)
        cands = cands[:k]
        top = cands[0][1] if cands else 0.0
        gap = top - cands[1][1] if len(cands) > 1 else 1.0
        return {"crop": crop, "box": best["box"] if best else None, "detections": dets,
                "detector_oid": det_oid, "query_vec": q, "top_score": top, "margin": gap,
                "candidates": [{"score": s, "inliers": inliers.get(o), **self.info(o)} for o, s in cands],
                "confident": bool(top >= self.tau and gap >= self.margin)}

    def recommend(self, oid: int | None = None, query_img=None, k: int = 5, **kw):
        q = None
        if query_img is not None and (oid is None or oid not in self.recommender.pos):
            q = self.embed_query(load_rgb(query_img), self.rec_emb)
        return [{"similarity": s, **self.info(o)} for o, s in self.recommender.recommend(oid=oid, q=q, k=k, **kw)]

    def run(self, img, k_id: int = 5, k_rec: int = 5):
        ident = self.identify(img, k=k_id)
        top = ident["candidates"][0] if ident["candidates"] else None
        if top is not None and ident["confident"]:
            recs = self.recommend(oid=int(top["object_id"]), k=k_rec)
        else:   # not sure what it is, so recommend from the photo itself
            recs = self.recommend(query_img=ident["crop"], k=k_rec)
        return {"match": top, **ident, "recommendations": recs}
