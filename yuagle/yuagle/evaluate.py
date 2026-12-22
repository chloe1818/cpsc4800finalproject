"""milestone 5: evaluation. three sub-commands:

1) synthetic : catalog image -> corrupted copy (brightness, perspective, glare, crop, ...) at
               severity 1-3 -> has to find the right object. top-1 / top-5 per transform x severity,
               for every model passed in (the CLIP vs DINOv2 comparison from the proposal).
   python -m yuagle.evaluate synthetic --data data --indexes indexes/clip-b32 indexes/dinov2-b \
          --gallery onview --out results/synthetic
   (--gallery all searches the whole ~8.7k collection, a much harder version of the same test)

2) real      : our own gallery photos, in real_photos/<object_id>/*.jpg (one folder per
               artwork, optional sub-folders like straight/ angled/ glare/ become a "condition"
               column). compares no detector vs detector, and SIFT re-ranking on/off.
   python -m yuagle.evaluate real --data data --photos real_photos --indexes indexes/dinov2-b \
          --detector-weights runs/detect/artwork/weights/best.pt --out results/real

3) recommend : how good the 5 off-view recommendations are. automatic proxies (same classification /
               culture @5, diversity) for visual only vs visual+metadata vs random, plus an HTML
               contact sheet and a CSV for our manual 1-5 ratings.
   python -m yuagle.evaluate recommend --data data --index indexes/clip-l14 --out results/recommend
"""
from __future__ import annotations

import argparse
import base64
import io
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .augment import TRANSFORMS, apply
from .embedders import get_embedder
from .index import ArtIndex
from .utils import image_paths, load_metadata, load_rgb


def _metrics(results, truth):
    ranks = []
    for res, t in zip(results, truth):
        ids = [o for o, _ in res]
        ranks.append(ids.index(t) + 1 if t in ids else np.inf)
    ranks = np.array(ranks, dtype=float)
    return {"top1": float(np.mean(ranks <= 1)), "top5": float(np.mean(ranks <= 5)),
            "mrr": float(np.mean(np.where(np.isfinite(ranks), 1 / ranks, 0)))}


def _thumb_b64(img, side=160):
    im = Image.fromarray(load_rgb(img, max_side=side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# 1) synthetic
# ---------------------------------------------------------------------------

def run_synthetic(a):
    meta = load_metadata(a.data)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    models = [(ArtIndex.load(d), d) for d in a.indexes]
    embedders = {d: get_embedder(ix.model, device=a.device) for ix, d in models}

    onview = set(int(o) for o in meta.index[meta["on_view"] == True])
    gallery = onview if a.gallery == "onview" else None
    pool = sorted(onview) if a.gallery == "onview" else sorted(meta.index)
    with_photo = []
    for o in pool:
        paths = image_paths(meta.loc[o], a.data)
        if paths and paths[0].exists():
            with_photo.append(o)
    pool = with_photo
    rng = np.random.default_rng(0)
    if a.n_queries and len(pool) > a.n_queries:
        pool = sorted(rng.choice(pool, a.n_queries, replace=False).tolist())
    print(f"{len(pool)} query objects, gallery = {a.gallery} "
          f"({len(gallery) if gallery else meta.shape[0]} objects)")
    src = {o: load_rgb(image_paths(meta.loc[o], a.data)[0], max_side=800) for o in tqdm(pool, desc="load")}

    transforms = list(TRANSFORMS) if a.transforms == ["all"] else a.transforms
    jobs = [("clean", 0)] + [(t, s) for t in transforms for s in a.severities]
    rows = []
    for t, s in tqdm(jobs, desc="transforms"):
        # seeds are offset from index.py's augmentation seed so the queries are new corruptions
        queries = [apply(src[o], t, s, seed=1_000_003 * (i + 1) + 7919 * s + zlib.crc32(t.encode()) % 10007)
                   for i, o in enumerate(pool)]
        for ix, d in models:
            q = embedders[d].embed(queries)
            res = ix.search(q, k=5, oid_filter=gallery)
            rows.append({"model": ix.model, "index": d, "gallery": a.gallery, "transform": t,
                         "severity": s, "n": len(pool), **_metrics(res, pool)})
        if a.save_examples:
            ex = out / "examples"; ex.mkdir(exist_ok=True)
            Image.fromarray(queries[0]).save(ex / f"{t}_s{s}.jpg")
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)

    # summary: mean over corruptions (leaving out the trivial clean case)
    corr = df[df["transform"] != "clean"]
    summ = corr.groupby(["index"])[["top1", "top5", "mrr"]].mean().sort_values("top1", ascending=False)
    by_sev = corr.pivot_table(index="index", columns="severity", values="top1")
    by_t = corr.pivot_table(index="transform", columns="index", values="top1")
    with open(out / "summary.md", "w") as f:
        f.write(f"# Synthetic identification ({a.gallery} gallery, {len(pool)} queries)\n\n")
        f.write("## Mean over all corruptions\n\n" + summ.round(3).to_markdown() + "\n\n")
        f.write("## Top-1 by severity\n\n" + by_sev.round(3).to_markdown() + "\n\n")
        f.write("## Top-1 by transform\n\n" + by_t.round(3).to_markdown() + "\n")
    print((out / "summary.md").read_text())
    _plot_synthetic(df, out)


def _plot_synthetic(df, out):
    # using Figure objects (not pyplot) so saving plots never messes with a notebook's display backend
    from matplotlib.figure import Figure
    corr = df[df["transform"] != "clean"]
    for d, g in corr.groupby("index"):
        p = g.pivot_table(index="transform", columns="severity", values="top1")
        fig = Figure(figsize=(4.5, 0.35 * len(p) + 1.2))
        ax = fig.subplots()
        im = ax.imshow(p.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_yticks(range(len(p)), p.index)
        ax.set_xticks(range(p.shape[1]), [f"sev {c}" for c in p.columns])
        for (i, j), v in np.ndenumerate(p.values):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="w" if v < 0.6 else "k", fontsize=8)
        ax.set_title(f"Top-1: {Path(d).name}")
        fig.colorbar(im, ax=ax, fraction=0.05)
        fig.tight_layout()
        fig.savefig(out / f"heatmap_{Path(d).name}.png", dpi=150)
    p = corr.pivot_table(index="transform", columns="index", values="top1")
    fig = Figure(figsize=(7, 0.45 * len(p) + 1.5))
    ax = fig.subplots()
    n = p.shape[1]
    h = 0.8 / n
    y = np.arange(len(p))
    for k, c in enumerate(p.columns):
        ax.barh(y + (k - (n - 1) / 2) * h, p[c].values, height=h, label=Path(c).name)
    ax.set_yticks(y, p.index)
    ax.set_xlabel("top-1 accuracy (mean over severities)")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "models_by_transform.png", dpi=150)


# ---------------------------------------------------------------------------
# 2) real photos
# ---------------------------------------------------------------------------

def _collect_photos(root):
    root = Path(root)
    rows = []
    if (root / "labels.csv").exists():
        lab = pd.read_csv(root / "labels.csv")              # filename, object_id[, condition]
        for _, r in lab.iterrows():
            rows.append({"path": str(root / r["filename"]), "object_id": int(r["object_id"]),
                         "condition": r.get("condition", "")})
        return pd.DataFrame(rows)
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        for f in sorted(d.rglob("*")):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".heic"}:
                cond = f.parent.name if f.parent != d else ""
                rows.append({"path": str(f), "object_id": int(d.name), "condition": cond})
    return pd.DataFrame(rows)


def run_real(a):
    from .pipeline import YUAGle
    photos = _collect_photos(a.photos)
    if photos.empty:
        raise SystemExit(f"No photos found in {a.photos} (expected <object_id>/ folders or labels.csv)")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(f"{len(photos)} photos of {photos.object_id.nunique()} objects")

    det_modes = ["none"] + (["yolo"] if a.detector_weights else []) + (["world"] if a.world else [])
    preds = []
    for d in a.indexes:
        for det in det_modes:
            app = YUAGle(a.data, id_index=d, detector_mode=det,
                         detector_weights=a.detector_weights if det == "yolo" else None,
                         geo_rerank=a.geo, device=a.device)
            missing = set(photos.object_id) - (app.gallery or set(photos.object_id))
            if missing and app.gallery is not None:
                print(f"  note: {len(missing)} photographed objects not marked on-view; adding them to the gallery")
                app.gallery = app.gallery | missing
            variants = [("embed", dict(use_geo=False, use_det_vote=False))]
            if a.geo:
                variants.append(("embed+sift", dict(use_geo=True, use_det_vote=False)))
                variants.append(("embed+detvote+sift", dict(use_geo=True, use_det_vote=True)))
            else:
                variants.append(("embed+detvote", dict(use_geo=False, use_det_vote=True)))
            for _, r in tqdm(photos.iterrows(), total=len(photos), desc=f"{Path(d).name}/{det}"):
                img = load_rgb(r.path, max_side=1600)
                for vname, kw in variants:
                    res = app.identify(img, k=5, **kw)
                    ids = [int(c["object_id"]) for c in res["candidates"]]
                    preds.append({"index": d, "detector": det, "variant": vname, "path": r.path,
                                  "object_id": r.object_id, "condition": r.condition,
                                  "pred": ids[0] if ids else None, "top5": ids,
                                  "detector_oid": res["detector_oid"],
                                  "top_score": res["top_score"], "margin": res["margin"],
                                  "box": res["box"]})
    P = pd.DataFrame(preds)
    meta = load_metadata(a.data)
    P["coarse_class"] = P.object_id.map(lambda o: meta.loc[o, "coarse_class"] if o in meta.index else "")
    P["correct1"] = P.pred == P.object_id
    P["correct5"] = [o in t for o, t in zip(P.object_id, P.top5)]
    P["detector_only_correct"] = P.detector_oid == P.object_id
    P.to_csv(out / "predictions.csv", index=False)
    keys = ["index", "detector", "variant"]
    S = P.groupby(keys).agg(top1=("correct1", "mean"), top5=("correct5", "mean"), n=("path", "size"))
    if P.detector_oid.notna().any():
        S["detector_class_only_top1"] = P.groupby(keys)["detector_only_correct"].mean()
    with open(out / "summary.md", "w") as f:
        f.write(f"# Real gallery photos ({len(photos)} photos)\n\n" + S.round(3).to_markdown() + "\n\n")
        if photos.condition.astype(bool).any():
            C = P.groupby(keys + ["condition"])["correct1"].mean().unstack()
            f.write("## Top-1 by condition\n\n" + C.round(3).to_markdown() + "\n\n")
        K = P.groupby(keys + ["coarse_class"])["correct1"].mean().unstack()
        f.write("## Top-1 by object type (flat vs 3D)\n\n" + K.round(3).to_markdown() + "\n\n")
        # confidence calibration: smallest threshold that gives >= 95% precision on "confident" answers
        best = P.groupby(keys)["correct1"].mean().idxmax()
        Bp = P.set_index(keys).loc[best]
        f.write(f"## Confidence threshold for {best}\n\n")
        for tau in np.round(np.quantile(Bp.top_score, np.linspace(0, 0.9, 10)), 3):
            sel = Bp[Bp.top_score >= tau]
            f.write(f"- tau={tau}: answers {len(sel) / len(Bp):.0%} of photos, precision {sel.correct1.mean():.3f}\n")
    print((out / "summary.md").read_text())
    _failure_sheet(P[~P.correct1], meta, a.data, out / "failures.html")


def _catalog_thumb(o, meta, data_dir):
    # html img tag for an object's catalog photo ("" if there isn't one)
    if o is None or pd.isna(o) or int(o) not in meta.index:
        return ""
    ps = image_paths(meta.loc[int(o)], data_dir)
    if ps and ps[0].exists():
        return f'<img src="{_thumb_b64(ps[0])}">'
    return ""


def _failure_sheet(F, meta, data_dir, path, limit=60):
    rows = []
    for _, r in F.head(limit).iterrows():
        rows.append(f"<tr><td><img src='{_thumb_b64(r.path)}'><br>{Path(r.path).name}</td>"
                    f"<td>{_catalog_thumb(r.object_id, meta, data_dir)}<br>true {r.object_id}</td>"
                    f"<td>{_catalog_thumb(r.pred, meta, data_dir)}<br>pred {r.pred} ({r.top_score:.3f})</td>"
                    f"<td>{r['index']}<br>{r.detector}<br>{r.variant}</td></tr>")
    path.write_text("<html><body><h2>Failures</h2><table border=1 cellpadding=4>"
                    "<tr><th>photo</th><th>truth</th><th>prediction</th><th>config</th></tr>"
                    + "".join(rows) + "</table></body></html>")


# ---------------------------------------------------------------------------
# 3) recommendations
# ---------------------------------------------------------------------------

def run_recommend(a):
    from .pipeline import Recommender
    meta = load_metadata(a.data)
    ix = ArtIndex.load(a.index)
    onview = set(int(o) for o in meta.index[meta["on_view"] == True])
    rec = Recommender(meta, ix, onview)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    queries = [o for o in sorted(onview) if o in rec.pos] or list(rec.oids)
    queries = sorted(rng.choice(queries, min(a.n, len(queries)), replace=False).tolist())

    methods = {
        "visual_only": dict(lam_class=0, lam_culture=0, mmr=0),
        "visual+meta+mmr": dict(),
        "random_offview": None,
    }
    rows, sheet = [], []
    off_ids = [o for o in rec.oids if int(o) not in onview]
    for q in tqdm(queries, desc="recommend"):
        for m, kw in methods.items():
            if kw is None:
                recs = []
                for o in rng.choice(off_ids, 5, replace=False):
                    sim = rec.vecs[rec.pos[int(o)]] @ rec.vecs[rec.pos[q]]
                    recs.append((int(o), float(sim)))
            else:
                recs = rec.recommend(oid=q, k=5, **kw)
            ids = [o for o, _ in recs]
            qm, rm = meta.loc[q], meta.loc[ids]
            V = rec.vecs[[rec.pos[o] for o in ids]]
            rows.append({"query": q, "method": m,
                         "same_classification@5": float((rm.classification == qm.classification).mean()),
                         "same_culture@5": float((rm.culture == qm.culture).mean()),
                         "off_view_rate": float(np.mean([o not in onview for o in ids])),
                         "mean_similarity": float(np.mean([s for _, s in recs])),
                         "intra_list_similarity": float((V @ V.T)[np.triu_indices(len(ids), 1)].mean())
                         if len(ids) > 1 else np.nan})
            if m == "visual+meta+mmr":
                sheet.append((q, ids))
    R = pd.DataFrame(rows)
    R.to_csv(out / "auto_metrics_per_query.csv", index=False)
    S = R.groupby("method").mean(numeric_only=True).drop(columns="query")
    (out / "summary.md").write_text(f"# Recommendation proxies ({len(queries)} on-view queries, "
                                    f"index {a.index})\n\n" + S.round(3).to_markdown() + "\n")
    print((out / "summary.md").read_text())

    # contact sheet + manual rating template
    html, rating_rows = [], []
    def cell(o):
        r = meta.loc[o]
        img = _catalog_thumb(o, meta, a.data)
        return f"<td>{img}<br><small>{o}: {str(r.title)[:50]}<br>{r.culture} {r.date}</small></td>"

    for q, ids in sheet:
        html.append("<tr>" + cell(q).replace("<td>", "<td style='background:#ffd'>") +
                    "".join(cell(o) for o in ids) + "</tr>")
        for rank, o in enumerate(ids, 1):
            rating_rows.append({"query": q, "rank": rank, "recommended": o, "shape": "", "texture": "",
                                "color": "", "composition": "", "overall_1to5": "", "rater": ""})
    (out / "contact_sheet.html").write_text(
        "<html><body><h2>Query (yellow) and its 5 off-view recommendations</h2>"
        "<table border=1 cellpadding=4>" + "".join(html) + "</table></body></html>")
    pd.DataFrame(rating_rows).to_csv(out / "manual_ratings_template.csv", index=False)
    print(f"Wrote {out/'contact_sheet.html'} and {out/'manual_ratings_template.csv'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("--data", default="data")
    s.add_argument("--indexes", nargs="+", required=True)
    s.add_argument("--gallery", choices=["onview", "all"], default="onview")
    s.add_argument("--transforms", nargs="+", default=["all"])
    s.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3])
    s.add_argument("--n-queries", type=int, default=0, help="0 = every object in the gallery")
    s.add_argument("--save-examples", action="store_true")
    s.add_argument("--device", default=None)
    s.add_argument("--out", default="results/synthetic")
    r = sub.add_parser("real")
    r.add_argument("--data", default="data")
    r.add_argument("--photos", required=True)
    r.add_argument("--indexes", nargs="+", required=True)
    r.add_argument("--detector-weights", default=None)
    r.add_argument("--world", action="store_true", help="also try zero-shot YOLO-World")
    r.add_argument("--geo", action="store_true", help="also try SIFT+RANSAC re-ranking")
    r.add_argument("--device", default=None)
    r.add_argument("--out", default="results/real")
    c = sub.add_parser("recommend")
    c.add_argument("--data", default="data")
    c.add_argument("--index", required=True)
    c.add_argument("--n", type=int, default=50)
    c.add_argument("--out", default="results/recommend")
    a = ap.parse_args(argv)
    {"synthetic": run_synthetic, "real": run_real, "recommend": run_recommend}[a.cmd](a)


if __name__ == "__main__":
    main()
