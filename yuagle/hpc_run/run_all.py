from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

try:
    import cv2
    import torch
    import transformers
    import ultralytics
    import yaml
    from ultralytics import YOLO
except Exception as e:
    raise SystemExit(f"A library is missing or broken ({type(e).__name__}: {e}). Rerun the setup (hpc/go.sh setup).")

from yuagle import evaluate, synth_detection_data, train_detector
from yuagle.augment import TRANSFORMS, apply
from yuagle.check_env import gpu_sanity
from yuagle.embedders import get_embedder
from yuagle.index import ArtIndex, build_index
from yuagle.pipeline import Recommender, YUAGle
from yuagle.synth_detection_data import foreground_mask, paste, procedural_background
from yuagle.utils import image_paths, load_metadata, load_rgb, resolve_weights

T0 = time.time()


def log(msg):
    m, s = divmod(int(time.time() - T0), 60)
    print(f"[{m // 60:02d}:{m % 60:02d}:{s:02d}] {msg}", flush=True)


def safe(name: str) -> str:
    return name.replace(":", "_").replace("/", "_").replace("+", "_")


def save_grid(images, titles, path, cols=5, size=2.6, borders=None, suptitle=None):
    images = list(images)
    if all(im is None for im in images):
        return
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * size * 1.05))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= len(images) or images[i] is None:
            continue
        ax.imshow(load_rgb(images[i], max_side=512))
        if titles:
            ax.set_title(str(titles[i])[:60], fontsize=8)
        if borders and borders[i]:
            ax.axis("on")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(borders[i])
                sp.set_linewidth(4)
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


class Run:
    def __init__(self, a):
        self.a = a
        self.work = Path(a.work).expanduser().resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        os.chdir(self.work)
        self.res = self.work / "results"
        self.res.mkdir(exist_ok=True)
        self.cfg_path = self.work / "config.json"
        self.status = {}

    def setup_data(self):
        a = self.a
        if a.data_dir:
            self.data = str(Path(a.data_dir).expanduser().resolve())
        else:
            self.data = "data"
            if not (self.work / "data" / "metadata.csv").exists():
                tar = a.data_tar or next((t for t in [self.work / "data.tar", Path.home() / "data.tar"] if Path(t).exists()), None)
                if not tar:
                    raise SystemExit("No dataset: pass --data-tar path/to/data.tar (from the scraper) or --data-dir folder/with/metadata.csv")
                log(f"extracting {tar} ...")
                with tarfile.open(Path(tar).expanduser()) as tf:
                    try:
                        tf.extractall(self.work, filter="data")
                    except TypeError:
                        tf.extractall(self.work)
        self.meta = load_metadata(self.data)
        self.on_view = set(int(o) for o in self.meta.index[self.meta.on_view == True])
        log(f"dataset: {len(self.meta):,} objects | {len(self.on_view)} on view | {len(self.meta) - len(self.on_view):,} not on view")
        if not self.on_view:
            raise SystemExit("No on-view objects in metadata.csv - check the scraper output.")

    def img(self, oid, k=0):
        ps = image_paths(self.meta.loc[int(oid)], self.data)
        return str(ps[k]) if len(ps) > k and ps[k].exists() else None

    def cfg(self):
        return json.loads(self.cfg_path.read_text()) if self.cfg_path.exists() else {}

    def save_cfg(self, **kw):
        c = self.cfg()
        c.update(kw)
        self.cfg_path.write_text(json.dumps(c, indent=2))

    def done(self, path):
        return Path(path).exists() and not self.a.redo


def stage2(r: Run):
    out = r.res / "2_preprocessing"
    out.mkdir(exist_ok=True)
    pool = r.meta[(r.meta.on_view == True) & (r.meta.image_paths.str.len() > 0)]
    flat = pool[pool.coarse_class == "flat"]
    solid = pool[pool.coarse_class != "flat"]
    flat_id = int((flat if len(flat) else pool).index[0])
    obj_id = int((solid if len(solid) else pool).index[0])
    flat_img = load_rgb(r.img(flat_id), max_side=800)
    obj_img = load_rgb(r.img(obj_id), max_side=800)

    for img, name in [(flat_img, "flat"), (obj_img, "3d")]:
        imgs, titles = [], []
        for t in TRANSFORMS:
            for s in (1, 2, 3):
                imgs.append(apply(img, t, s, seed=s))
                titles.append(f"{t} s{s}")
        save_grid(imgs, titles, out / f"corruptions_{name}.png", cols=6, size=2.0, suptitle=f"photo corruptions x severity ({name} object)")

    mask = foreground_mask(obj_img, r.meta.loc[obj_id, "coarse_class"])
    cut = obj_img.copy()
    cut[mask == 0] = 255
    save_grid(
        [obj_img, mask, cut, flat_img, foreground_mask(flat_img, "flat")], ["3D original", "mask", "cut-out", "flat original", "flat: full rectangle"],
        out / "foreground_masks.png", cols=5,
    )

    sift = cv2.SIFT_create(2000)

    def match_vis(a, b):
        ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
        ka, da = sift.detectAndCompute(ga, None)
        kb, db = sift.detectAndCompute(gb, None)
        if da is None or db is None:
            return a, 0
        good = [m for m, n in (x for x in cv2.BFMatcher().knnMatch(da, db, k=2) if len(x) == 2) if m.distance < 0.75 * n.distance]
        inl, mask_ = 0, None
        if len(good) >= 8:
            _, mask_ = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]), np.float32([kb[m.trainIdx].pt for m in good]), cv2.RANSAC, 5.0)
            inl = int(mask_.sum()) if mask_ is not None else 0
        vis = cv2.drawMatches(a, ka, b, kb, good, None, matchesMask=mask_.ravel().tolist() if mask_ is not None else None, flags=2)
        return vis, inl

    query = apply(flat_img, "phone", 2, seed=7)
    other_id = next(o for o in r.meta.index if o != flat_id and r.img(o))
    v1, n1 = match_vis(query, flat_img)
    v2, n2 = match_vis(query, load_rgb(r.img(other_id), max_side=800))
    save_grid([v1, v2], [f"same object: {n1} RANSAC inliers", f"different object: {n2} inliers"], out / "keypoint_matching.png", cols=2, size=6)

    d = r.work / "indexes" / "colorhist"
    if not r.done(d / "info.json"):
        log("building colour/HOG baseline index ...")
        build_index(r.data, "colorhist", out_dir=d)
    base, emb = ArtIndex.load(d), get_embedder("colorhist")
    for oid, img, name in [(flat_id, flat_img, "flat"), (obj_id, obj_img, "3d")]:
        q = apply(img, "phone", 2, seed=3)
        res = base.search(emb.embed([q]), k=5, oid_filter=r.on_view)[0]
        save_grid(
            [q] + [r.img(o) for o, _ in res], ["QUERY"] + [f"#{i + 1} {o} ({s:.2f})" for i, (o, s) in enumerate(res)],
            out / f"baseline_retrieval_{name}.png", cols=6, size=2.4, borders=[None] + ["green" if o == oid else "red" for o, _ in res],
            suptitle="colour+HOG baseline",
        )
    (out / "README.md").write_text(
        "# Stage 2 - preprocessing\n\n"
        "- `corruptions_flat.png`, `corruptions_3d.png`: 13 photo corruptions x 3 severities (test queries + augmentation)\n"
        "- `foreground_masks.png`: background removal for 3D catalog photos (used for detector training scenes)\n"
        "- `keypoint_matching.png`: SIFT + RANSAC inliers, same vs different object (used to re-check top matches)\n"
        "- `baseline_retrieval_*.png`: classic colour/HOG retrieval (green = correct)\n"
    )
    return f"figures in {out.relative_to(r.work)}"


def stage3(r: Run):
    a, out = r.a, r.res / "3_embeddings"
    out.mkdir(exist_ok=True)
    idx = {}
    for m in a.models:
        d = r.work / "indexes" / safe(m)
        if not r.done(d / "info.json"):
            log(f"building index {m} ...")
            build_index(r.data, m, out_dir=d, device=a.device, batch_size=a.batch_size)
        idx[m] = d
    for m in a.aug_models:
        d = r.work / "indexes" / f"{safe(m)}_aug"
        if not r.done(d / "info.json"):
            log(f"building augmented index {m} (x{a.n_aug}) ...")
            build_index(r.data, m, out_dir=d, aug=a.n_aug, device=a.device, batch_size=a.batch_size)
        idx[m + " (aug)"] = d
    dirs = [str(d) for d in idx.values()]
    sev = ["--severities", *map(str, a.severities)]

    on_dir = out / "synthetic_onview"
    if not r.done(on_dir / "results.csv"):
        log("identification test: on-view gallery ...")
        evaluate.main(
            ["synthetic", "--data", r.data, "--indexes", *dirs, "--gallery", "onview", "--out", str(on_dir), "--save-examples", *sev]
            + (["--n-queries", str(a.n_queries_onview)] if a.n_queries_onview else [])
        )
    all_dir = out / "synthetic_all"
    if not r.done(all_dir / "results.csv"):
        log("identification test: whole collection ...")
        evaluate.main(["synthetic", "--data", r.data, "--indexes", *dirs, "--gallery", "all", "--n-queries", str(a.n_queries_all), "--out", str(all_dir), *sev])

    res = pd.read_csv(on_dir / "results.csv")
    score = res[res["transform"] != "clean"].groupby("index")[["top1", "top5"]].mean()
    best_dir = score.top1.idxmax()
    log(f"best identification index: {Path(best_dir).name} (top-1 {score.loc[best_dir, 'top1']:.3f}, top-5 {score.loc[best_dir, 'top5']:.3f})")

    best = ArtIndex.load(best_dir)
    emb = get_embedder(best.model, device=a.device)
    rng = np.random.default_rng(1)
    for i, oid in enumerate(rng.choice(sorted(r.on_view), size=min(4, len(r.on_view)), replace=False)):
        q = apply(load_rgb(r.img(oid), max_side=800), "phone", 2, seed=int(oid))
        hits = best.search(emb.embed([q]), k=5, oid_filter=r.on_view)[0]
        save_grid(
            [q] + [r.img(o) for o, _ in hits], ["QUERY " + str(oid)] + [f"#{j + 1} {o} ({s:.2f})" for j, (o, s) in enumerate(hits)],
            out / f"retrieval_example_{i + 1}.png", cols=6, size=2.4, borders=[None] + ["green" if o == oid else "red" for o, _ in hits],
            suptitle=f"{Path(best_dir).name}: phone-photo query -> top 5 (green = correct)",
        )

    rec_key = a.rec_model if a.rec_model in idx else list(idx)[0]
    rec = Recommender(r.meta, ArtIndex.load(idx[rec_key]), r.on_view)
    for oid in sorted(r.on_view)[:3]:
        for name, kw in [("visual_only", dict(lam_class=0, lam_culture=0, mmr=0)), ("visual_meta_mmr", {})]:
            rr = rec.recommend(oid=int(oid), k=5, **kw)
            save_grid(
                [r.img(oid)] + [r.img(o) for o, _ in rr],
                [f"ON VIEW: {str(r.meta.loc[oid, 'title'])[:28]}"] + [f"{str(r.meta.loc[o, 'title'])[:26]} ({s:.2f})" for o, s in rr],
                out / f"recommendations_{oid}_{name}.png", cols=6, size=2.3, suptitle=f"{rec_key}: {name.replace('_', ' ')}",
            )
    for m in dict.fromkeys([rec_key] + [k for k in ("clip-l14", "dinov2-b") if k in idx]):
        d = out / f"recommend_{safe(m)}"
        if not r.done(d / "summary.md"):
            evaluate.main(["recommend", "--data", r.data, "--index", str(idx[m]), "--n", str(a.n_rec), "--out", str(d)])
    r.save_cfg(ID_INDEX=str(best_dir), REC_INDEX=str(idx[rec_key]))
    return f"best identification: {Path(best_dir).name} (top-1 {score.loc[best_dir, 'top1']:.1%}, top-5 {score.loc[best_dir, 'top5']:.1%}); recommendations: {rec_key}"


def _train_detector(r: Run, classes, weights, epochs, n_train, n_val):
    a, out = r.a, r.res / "4_detector"
    out.mkdir(exist_ok=True)
    dst = r.work / "models" / f"detector_{classes}.pt"
    if r.done(dst):
        log(f"detector {classes}: already trained ({dst.relative_to(r.work)})")
        return dst
    ydir = r.work / f"yolo_{classes}"
    if not (ydir / "data.yaml").exists() or a.redo:
        log(f"making {n_train:,} synthetic training scenes ({classes}) ...")
        bg = ["--backgrounds", a.backgrounds] if a.backgrounds else []
        synth_detection_data.main(["--data", r.data, "--out", str(ydir), "--classes", classes, "--n-train", str(n_train), "--n-val", str(n_val), "--size", str(a.imgsz), *bg])
    _yolo_samples(ydir, out / f"training_scenes_{classes}.png")
    log(f"training YOLO ({classes}, {weights}, {epochs} epochs) ...")
    dev = "0" if a.device == "cuda" else "cpu"
    train_detector.main([
        "--data", str(ydir / "data.yaml"), "--weights", resolve_weights(weights, extra=[r.work / "weights", r.work]),
        "--epochs", str(epochs), "--imgsz", str(a.imgsz), "--batch", str(a.yolo_batch), "--device", dev,
        "--workers", str(a.workers), "--project", str(r.work / "runs" / "detect"), "--name", classes,
    ])
    run = r.work / "runs" / "detect" / classes
    dst.parent.mkdir(exist_ok=True)
    shutil.copy(run / "weights" / "best.pt", dst)
    if (run / "results.png").exists():
        shutil.copy(run / "results.png", out / f"training_curves_{classes}.png")
    if (run / "results.csv").exists():
        rc = pd.read_csv(run / "results.csv")
        rc.columns = [c.strip() for c in rc.columns]
        last = rc.iloc[-1]
        metrics = {
            k: float(last[c])
            for k, c in [("mAP50", "metrics/mAP50(B)"), ("mAP50-95", "metrics/mAP50-95(B)"), ("precision", "metrics/precision(B)"), ("recall", "metrics/recall(B)")]
            if c in rc.columns
        }
        (out / f"metrics_{classes}.json").write_text(json.dumps(metrics, indent=2))
    model = YOLO(str(dst))
    val = sorted(glob.glob(str(ydir / "images" / "val" / "*.jpg")))[:6]
    preds = [p.plot()[..., ::-1] for p in model.predict(val, imgsz=a.imgsz, conf=0.25, verbose=False, device=dev)]
    save_grid(preds, [Path(v).name for v in val], out / f"predictions_{classes}.png", cols=3, size=3.8)
    return dst


def _yolo_samples(ydir, path, n=6):
    names = yaml.safe_load(open(ydir / "data.yaml"))["names"]
    imgs, titles = [], []
    for p in sorted((ydir / "images" / "train").glob("*.jpg"))[:n]:
        im = load_rgb(p).copy()
        H, W = im.shape[:2]
        labs = []
        lab = ydir / "labels" / "train" / (p.stem + ".txt")
        for line in lab.read_text().splitlines() if lab.exists() else []:
            c, cx, cy, w, h = map(float, line.split())
            cv2.rectangle(im, (int((cx - w / 2) * W), int((cy - h / 2) * H)), (int((cx + w / 2) * W), int((cy + h / 2) * H)), (255, 0, 0), 2)
            labs.append(str(names[int(c)]))
        imgs.append(im)
        titles.append(", ".join(labs))
    save_grid(imgs, titles, path, cols=3, size=3.5)


def stage4(r: Run):
    a = r.a
    dst = _train_detector(r, "onview", a.yolo_weights, a.epochs, a.n_train, a.n_val)
    r.save_cfg(DETECTOR_ONVIEW=str(dst))
    msg = f"per-object detector: {dst.relative_to(r.work)}"
    if a.generic_detector:
        g = _train_detector(r, "single", a.yolo_weights_generic, a.epochs_generic, a.n_train // 2, a.n_val // 2)
        r.save_cfg(DETECTOR_SINGLE=str(g))
        msg += f"; generic detector: {g.relative_to(r.work)}"
    m = r.res / "4_detector" / "metrics_onview.json"
    if m.exists():
        msg += "; synthetic val " + ", ".join(f"{k} {v:.3f}" for k, v in json.loads(m.read_text()).items())
    return msg


def _photos(r: Run):
    root = Path(r.a.photos).expanduser() if r.a.photos else r.work / "real_photos"
    if not root.exists():
        return root, []
    files = [p for p in sorted(root.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    return root, files


def _make_app(r: Run):
    c = r.cfg()
    if "ID_INDEX" not in c:
        raise SystemExit("Run stage 3 first (no ID_INDEX in config.json).")
    det = c.get("DETECTOR_ONVIEW") or c.get("DETECTOR_SINGLE")
    det = det if det and Path(det).exists() else None
    return YUAGle(
        r.data, id_index=c["ID_INDEX"], rec_index=c.get("REC_INDEX"), detector_mode="yolo" if det else "none", detector_weights=det, geo_rerank=True,
        device=r.a.device, tau=c.get("TAU"),
    ), det


def stage5(r: Run):
    out = r.res / "5_app"
    out.mkdir(exist_ok=True)
    app, det = _make_app(r)
    root, files = _photos(r)
    samples = []
    seen = set()
    for f in files:
        rel = f.relative_to(root).parts
        oid = rel[0] if len(rel) > 1 and rel[0].isdigit() else str(f)
        if oid not in seen:
            seen.add(oid)
            samples.append((str(f), load_rgb(f, max_side=1600)))
        if len(samples) >= r.a.n_app_examples:
            break
    if not samples:
        rng = np.random.default_rng(0)
        for oid in sorted(r.on_view)[: r.a.n_app_examples]:
            obj = load_rgb(r.img(oid), max_side=640)
            scene = procedural_background(720, 960, rng)
            cc = r.meta.loc[oid, "coarse_class"]
            paste(scene, obj, foreground_mask(obj, cc), rng, cc)
            samples.append((f"synthetic scene of {oid}", scene))
    lines, rows = [], []
    for i, (name, img) in enumerate(samples, 1):
        o = app.run(img)
        m = o["match"]
        vis = img.copy()
        if o["box"]:
            x0, y0, x1, y1 = map(int, o["box"])
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 215, 0), max(2, img.shape[1] // 200))
        top = [vis, o["crop"], r.img(m["object_id"]) if m else None, None, None]
        recs = o["recommendations"]
        save_grid(
            top + [r.img(x["object_id"]) for x in recs],
            ["photo + detection", "crop", f"MATCH: {str(m['title'])[:30]} ({m['score']:.2f})" if m else "no match"]
            + [""] * 2
            + [f"{str(x['title'])[:24]} ({x['similarity']:.2f})" for x in recs], out / f"example_{i}.png", cols=5, size=2.8,
            suptitle=f"{name} -> {'confident' if o['confident'] else 'NOT sure'}; bottom row: 5 similar works not on view",
        )
        rows.append(
            {
                "photo": name, "match_id": m["object_id"] if m else None, "match_title": m["title"] if m else "",
                "score": round(m["score"], 3) if m else None, "confident": o["confident"], "detector_oid": o["detector_oid"],
                "recommendations": [x["object_id"] for x in recs],
            }
        )
        lines.append(
            f"- **{Path(name).name}** -> {m['title'] if m else '-'} (object {m['object_id'] if m else '-'}, "
            f"score {m['score']:.2f}, {'confident' if o['confident'] else 'not sure'}) - `example_{i}.png`"
        )
    (out / "examples.json").write_text(json.dumps(rows, indent=2, default=str))
    (out / "README.md").write_text(
        "# Stage 5 - full system on sample photos\n\n"
        f"Detector: {det or 'none (whole photo)'}\n\n" + "\n".join(lines) + "\n\nThe interactive web app: `sbatch hpc/05_app.sbatch` (see HPC_GUIDE.md).\n"
    )
    return f"{len(samples)} example(s) in {out.relative_to(r.work)} ({'real photos' if files else 'synthetic scenes'})"


def stage6(r: Run):
    out = r.res / "6_evaluation"
    out.mkdir(exist_ok=True)
    c = r.cfg()
    root, files = _photos(r)
    real_msg = "no real photos yet (put them in real_photos/<object_id>/<condition>/*.jpg and rerun --stages 6)"
    if files:
        idx = list(dict.fromkeys([c["ID_INDEX"]] + [str(d) for d in (r.work / "indexes").glob("*") if d.name in ("dinov2-b", "clip-l14") and (d / "info.json").exists()]))
        det = c.get("DETECTOR_ONVIEW") or c.get("DETECTOR_SINGLE")
        args = ["real", "--data", r.data, "--photos", str(root), "--indexes", *idx, "--geo", "--out", str(out / "real"), "--device", r.a.device]
        if det and Path(det).exists():
            args += ["--detector-weights", det]
        if not r.done(out / "real" / "predictions.csv"):
            log(f"evaluating {len(files)} real photos ...")
            evaluate.main(args)
        pr = pd.read_csv(out / "real" / "predictions.csv")
        g = pr.groupby(["index", "detector", "variant"])[["correct1", "correct5"]].mean()
        k = g.correct1.idxmax()
        real_msg = f"best: {Path(k[0]).name} / detector={k[1]} / {k[2]}: top-1 {g.loc[k, 'correct1']:.1%}, top-5 {g.loc[k, 'correct5']:.1%}"

    ratings = sorted((r.work / "ratings").glob("*.csv")) if (r.work / "ratings").exists() else []
    rat_md = ""
    if ratings:
        R = pd.concat([pd.read_csv(f).assign(rater=f.stem) for f in ratings])
        cols = ["shape", "texture", "color", "composition", "overall_1to5"]
        R[cols] = R[cols].apply(pd.to_numeric, errors="coerce")
        rat_md = (
            "## Manual recommendation ratings (1-5)\n\n"
            + R.groupby("rater")[cols].mean().round(2).to_markdown()
            + "\n\nAll raters: "
            + ", ".join(f"{k} {v:.2f}" for k, v in R[cols].mean().items())
            + "\n\n"
        )

    rows = []
    syn = r.res / "3_embeddings" / "synthetic_onview" / "results.csv"
    if syn.exists():
        s = pd.read_csv(syn)
        s = s[s["transform"] != "clean"].groupby("index")[["top1", "top5"]].mean()
        b = s.top1.idxmax()
        rows.append(("identification, corrupted catalog photos (on-view gallery)", Path(b).name, s.loc[b, "top1"], s.loc[b, "top5"]))
    sall = r.res / "3_embeddings" / "synthetic_all" / "results.csv"
    if sall.exists():
        s = pd.read_csv(sall)
        s = s[s["transform"] != "clean"].groupby("index")[["top1", "top5"]].mean()
        b = s.top1.idxmax()
        rows.append(("identification, whole collection (harder)", Path(b).name, s.loc[b, "top1"], s.loc[b, "top5"]))
    if files:
        rows.append(("identification, real gallery photos", f"{Path(k[0]).name} / {k[1]} / {k[2]}", g.loc[k, "correct1"], g.loc[k, "correct5"]))
    card = pd.DataFrame(rows, columns=["test", "best config", "top-1", "top-5"])
    card["target top-1"], card["target top-5"] = 0.80, 0.90
    md = "# YUAGle scorecard\n\n" + (card.round(3).to_markdown(index=False) if len(card) else "(run stage 3 first)") + "\n\n"
    m = r.res / "4_detector" / "metrics_onview.json"
    if m.exists():
        md += "## Detector (synthetic validation scenes)\n\n" + ", ".join(f"{k} {v:.3f}" for k, v in json.loads(m.read_text()).items()) + "\n\n"
    for d in sorted((r.res / "3_embeddings").glob("recommend_*")):
        if (d / "summary.md").exists():
            md += "## " + (d / "summary.md").read_text().lstrip("# ") + "\n"
    md += rat_md + f"Real photos: {real_msg}\n"
    (r.res / "SCORECARD.md").write_text(md)
    return real_msg + (f"; {len(ratings)} rating file(s)" if ratings else "")


STAGES = {
    "2": ("preprocessing", stage2), "3": ("embeddings + identification + recommendations", stage3), "4": ("YOLO detector", stage4),
    "5": ("full system on sample photos", stage5), "6": ("evaluation + scorecard", stage6),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.environ.get("WORK", "~/project/yuagle_work"), help="working folder (outputs go here)")
    ap.add_argument("--data-tar", default=None, help="data.tar from the scraper (extracted once into <work>/data)")
    ap.add_argument("--data-dir", default=None, help="or: an already extracted folder with metadata.csv + images/")
    ap.add_argument("--photos", default=None, help="real gallery photos (default <work>/real_photos)")
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--redo", action="store_true", help="rerun steps even if their outputs exist")
    ap.add_argument("--quick", action="store_true", help="tiny settings for a fast smoke test")
    ap.add_argument("--selftest", action="store_true", help="tiny end-to-end run on generated fake data (no dataset needed; the setup runs this)")
    ap.add_argument("--skip-checks", action="store_true", help="skip the GPU check at the start")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))

    ap.add_argument("--models", nargs="+", default=["clip-b32", "clip-l14", "dinov2-s", "dinov2-b", "colorhist"])
    ap.add_argument("--aug-models", nargs="*", default=["dinov2-b", "clip-l14"])
    ap.add_argument("--n-aug", type=int, default=4)
    ap.add_argument("--rec-model", default="clip-l14")
    ap.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--n-queries-onview", type=int, default=0, help="0 = every on-view object")
    ap.add_argument("--n-queries-all", type=int, default=1000)
    ap.add_argument("--n-rec", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=128)

    ap.add_argument("--yolo-weights", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=1200)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--yolo-batch", type=int, default=32)
    ap.add_argument("--generic-detector", action="store_true", help="also train a class-agnostic 'artwork' detector")
    ap.add_argument("--yolo-weights-generic", default="yolo11n.pt")
    ap.add_argument("--epochs-generic", type=int, default=50)
    ap.add_argument("--backgrounds", default=None, help="folder of empty-gallery photos for training scenes")

    ap.add_argument("--n-app-examples", type=int, default=6)
    a = ap.parse_args(argv)

    if a.selftest:
        a.quick = True
        a.work = str(Path(a.work).expanduser()) if "selftest" in Path(a.work).name else str(Path(a.work).expanduser() / "selftest")
        shutil.rmtree(a.work, ignore_errors=True)
        Path(a.work).mkdir(parents=True)
        subprocess.run([sys.executable, str(REPO / "tests" / "make_fake_data.py"), "--out", str(Path(a.work) / "data"), "--photos", str(Path(a.work) / "real_photos")], check=True)
        a.data_dir, a.data_tar, a.photos = None, None, None
    if a.quick:
        a.models = [m for m in a.models if m in ("dinov2-s", "colorhist")] or ["colorhist"]
        a.aug_models = [m for m in a.aug_models if m in a.models][:1] or (["dinov2-s"] if "dinov2-s" in a.models else [])
        a.rec_model = "dinov2-s" if "dinov2-s" in a.models else a.models[0]
        a.n_aug, a.severities, a.n_queries_onview, a.n_queries_all, a.n_rec = 1, [2], 50, 100, 10
        a.yolo_weights, a.epochs, a.n_train, a.n_val, a.imgsz = "yolo11n.pt", 2, 200, 50, 320
        a.n_app_examples = 2
    if a.selftest:
        a.n_train, a.n_val, a.epochs, a.n_queries_all = 60, 20, 1, 30
        if os.environ.get("YUAGLE_SELFTEST_MODELS"):
            a.models = os.environ["YUAGLE_SELFTEST_MODELS"].split()
            a.aug_models, a.rec_model = a.models[-1:], a.models[-1]
    if a.device is None:
        try:
            a.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            a.device = "cpu"

    r = Run(a)
    log(f"work folder: {r.work} | device: {a.device} | stages: {' '.join(a.stages)}" + (" | SELF-TEST (fake data)" if a.selftest else " | QUICK MODE" if a.quick else ""))
    try:
        log(
            f"versions: python {sys.version.split()[0]} | torch {torch.__version__} | opencv {cv2.__version__} | "
            f"transformers {transformers.__version__} | ultralytics {ultralytics.__version__} | pandas {pd.__version__}"
        )
    except Exception as e:
        raise SystemExit(f"A library is missing or broken ({type(e).__name__}: {e}). Rerun the setup (hpc/go.sh setup).")
    if a.device == "cuda" and not a.skip_checks:
        ok, msg = gpu_sanity()
        log(("GPU ok: " if ok else "GPU PROBLEM: ") + msg)
        if not ok:
            raise SystemExit("Stopping before any work is done: " + msg)
    r.setup_data()
    failed = False
    for s in a.stages:
        name, fn = STAGES[s]
        log(f"===== stage {s}: {name} =====")
        t = time.time()
        try:
            r.status[s] = ("done", fn(r), time.time() - t)
        except (Exception, SystemExit) as e:
            traceback.print_exc()
            r.status[s] = ("FAILED", f"{type(e).__name__}: {e}", time.time() - t)
            failed = True
        log(f"stage {s}: {r.status[s][0]} - {r.status[s][1]}")

    rep = [
        "# YUAGle run report", "", f"Work folder: `{r.work}`  ", f"Data: {len(r.meta):,} objects, {len(r.on_view)} on view", "",
        "| stage | status | result | minutes |", "|---|---|---|---|",
    ]
    rep += [f"| {s} {STAGES[s][0]} | {st} | {msg} | {sec / 60:.1f} |" for s, (st, msg, sec) in r.status.items()]
    rep += [
        "",
        "Folders: `results/2_preprocessing` · `results/3_embeddings` · `results/4_detector` · `results/5_app` · "
        "`results/6_evaluation` · `results/SCORECARD.md` · models in `models/` · choices in `config.json`",
    ]
    (r.res / "REPORT.md").write_text("\n".join(rep) + "\n")
    log(f"report: {r.res / 'REPORT.md'}")
    print("\n".join(rep))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
