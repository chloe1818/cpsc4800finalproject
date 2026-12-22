"""optional geometric re-ranking with SIFT + RANSAC (classic CV, from the OpenCV part of the proposal).

the embedding search gives a short list (like the top 10). for each candidate we match SIFT
keypoints between the query crop and the candidate's reference images and count the RANSAC
homography inliers. flat works (paintings, scrolls, prints) get a lot of inliers when they're
the same object, so this mostly fixes top-1 mistakes between paintings that look alike.

final_score = embedding_score + beta * min(inliers / norm, 1)
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .utils import load_rgb


class GeoVerifier:
    def __init__(self, entries, max_side: int = 640, nfeatures: int = 2000, ratio: float = 0.75):
        """entries: DataFrame with object_id, path, aug columns (ArtIndex.entries)."""
        e = entries[entries["aug"] == 0]
        self.paths = e.groupby("object_id")["path"].apply(list).to_dict()
        self.max_side, self.ratio = max_side, ratio
        self.sift = cv2.SIFT_create(nfeatures=nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._feats = lru_cache(maxsize=4096)(self._compute_path)

    def _compute(self, img):
        g = cv2.cvtColor(load_rgb(img, max_side=self.max_side), cv2.COLOR_RGB2GRAY)
        kps, desc = self.sift.detectAndCompute(g, None)
        pts = np.float32([k.pt for k in kps]) if kps else np.zeros((0, 2), np.float32)
        return pts, desc

    def _compute_path(self, path):
        return self._compute(path)

    def inliers(self, q_feats, oid) -> int:
        qp, qd = q_feats
        if qd is None or len(qd) < 8:
            return 0
        best = 0
        for p in self.paths.get(oid, []):
            rp, rd = self._feats(p)
            if rd is None or len(rd) < 8:
                continue
            good = []
            for pair in self.matcher.knnMatch(qd, rd, k=2):
                if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance:
                    good.append(pair[0])
            if len(good) < 8:
                continue
            src = qp[[m.queryIdx for m in good]]
            dst = rp[[m.trainIdx for m in good]]
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if mask is not None:
                best = max(best, int(mask.sum()))
        return best

    def rerank(self, query_img, candidates, top: int = 10, beta: float = 0.3, norm: float = 40.0):
        qf = self._compute(query_img)
        head, tail = candidates[:top], candidates[top:]
        scored = []
        for oid, s in head:
            n = self.inliers(qf, oid)
            scored.append((oid, s + beta * min(n / norm, 1.0), n))
        scored.sort(key=lambda t: -t[1])
        return [(o, s) for o, s, _ in scored] + list(tail), {o: n for o, _, n in scored}
