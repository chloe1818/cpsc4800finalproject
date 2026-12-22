"""Helpers for the Colab notebooks: Drive <-> local syncing, config, and quick visualisations."""
from __future__ import annotations

import json
import os
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import image_paths, load_rgb


# ---------------------------------------------------------------------------
# Paths / syncing
# ---------------------------------------------------------------------------

def safe(name: str) -> str:
    """Model spec -> folder name ('dino:/x/y' -> 'dino__x_y')."""
    return name.replace(":", "_").replace("/", "_").replace("+", "_")


def pack_data(project: str, data_dir: str):
    """Tar the dataset into the Drive folder (one big file restores much faster than 9k small ones)."""
    tmp = Path("/tmp/data.tar")
    with tarfile.open(tmp, "w") as tf:
        tf.add(data_dir, arcname="data", filter=lambda ti: None if "/manifests" in ti.name else ti)
    shutil.copy(tmp, Path(project) / "data.tar")
    print(f"Saved {Path(project) / 'data.tar'} ({tmp.stat().st_size / 1e9:.2f} GB)")


def _find_dataset(project: str):
    """Look for the dataset in the project folder, the team folder around it, and My Drive/YUAGle.
    Returns ("tar", path) | ("v2dir", folder) | ("v1dir", folder) | (None, searched_places)."""
    import glob
    proj = Path(project)
    places = [proj, proj.parent] + sorted(p for p in proj.parent.glob("*") if p.is_dir()) + \
             sorted(p for p in proj.glob("*") if p.is_dir() and p.name not in ("yuagle", "indexes", "results", "models"))
    s = str(proj)
    if "/MyDrive/" in s:
        my = Path(s.split("/MyDrive/")[0] + "/MyDrive")
        places += [my / "YUAGle", my / "YUAGle" / "data", my / "YUAGle_data", my / "YUAGle_data" / "YUAGle"]
    seen, uniq = set(), []
    for p in places:
        if str(p) not in seen and p.is_dir():
            seen.add(str(p)); uniq.append(p)
    tars = [p / "data.tar" for p in uniq if (p / "data.tar").is_file()]
    if tars:
        return "tar", max(tars, key=lambda t: t.stat().st_mtime)
    for p in uniq:                                   # folder with metadata.csv + images
        m = p / "metadata.csv"
        if not m.is_file():
            continue
        cols = pd.read_csv(m, nrows=1).columns
        if "image_paths" in cols and (p / "images").is_dir():
            return "v2dir", p                        # yuagle layout: data/metadata.csv + data/images/<id>_<k>.jpg
        if "obj_id" in cols and (p / "images").is_dir():
            return "v1dir", p                        # first team scraper: metadata.csv + images/o000123.jpg
    return None, [str(p) for p in uniq]


def restore_data(project: str, work: str) -> str:
    """Make sure WORK/data exists. Finds the dataset by itself (project folder, team folder,
    My Drive/YUAGle; data.tar or a metadata.csv + images/ folder, incl. the v1 scraper layout).
    If it had to look elsewhere, it saves data.tar into the project folder so next time is fast."""
    dst = Path(work) / "data"
    if (dst / "metadata.csv").exists():
        print("data already on local disk")
        return "data"
    kind, where = _find_dataset(project)
    if kind is None:
        raise FileNotFoundError(
            "No dataset found. Looked in:\n  " + "\n  ".join(where) +
            "\nWhoever ran the scraper: move data.tar and metadata.csv from your My Drive/YUAGle into the "
            "shared 'darren's claude code' folder (or share that YUAGle folder with the team).")
    print(f"dataset found ({kind}): {where}")
    if kind == "tar":
        with tarfile.open(where) as tf:          # later copies of a file in the tar overwrite earlier ones
            try:
                tf.extractall(work, filter="data")
            except TypeError:                    # Python < 3.12
                tf.extractall(work)
    elif kind == "v2dir":
        shutil.copytree(where, dst, ignore=shutil.ignore_patterns("manifests"))
    else:
        _convert_v1(where, dst)
    if kind != "tar":                             # converted from a folder: save one fast file (a tar found elsewhere is used as is)
        try:
            pack_data(project, str(dst))         # one fast file in the shared folder for next time
        except OSError as e:
            print("(couldn't save data.tar to the project folder:", e, ")")
    print("data ready:", dst)
    return "data"


def _convert_v1(src: Path, dst: Path):
    """First team scraper -> yuagle layout (object_id, creators, url, coarse_class, images/<id>_0.jpg)."""
    from concurrent.futures import ThreadPoolExecutor
    from .utils import coarse_class
    m = pd.read_csv(src / "metadata.csv").fillna("")
    (dst / "images").mkdir(parents=True, exist_ok=True)
    m["object_id"] = m["yuag_id"].astype(int) if "yuag_id" in m else m["obj_id"].str[1:].astype(int)
    def cp(row):
        s, d = src / "images" / f"{row.obj_id}.jpg", dst / "images" / f"{row.object_id}_0.jpg"
        if s.exists() and not d.exists():
            shutil.copy(s, d)
        return d.exists()
    print(f"converting {len(m)} objects from the v1 layout (copying photos from Drive, a few minutes) ...")
    with ThreadPoolExecutor(16) as ex:
        ok = list(ex.map(cp, m.itertuples()))
    m = m[ok].copy()
    m["creators"] = m.get("maker", "")
    m["url"] = m.get("uri", "")
    m["coarse_class"] = [coarse_class(c, md) for c, md in zip(m.get("classification", ""), m.get("medium", ""))]
    m["image_paths"] = [f"images/{o}_0.jpg" for o in m.object_id]
    m["on_view"] = m["on_view"].astype(str).str.lower().isin(["true", "1"])
    m.to_csv(dst / "metadata.csv", index=False)
    print(f"  {len(m)} objects ({int(m.on_view.sum())} on view)")


def load_config(project: str) -> dict:
    p = Path(project) / "config.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_config(project: str, **kw) -> dict:
    cfg = load_config(project)
    cfg.update(kw)
    (Path(project) / "config.json").write_text(json.dumps(cfg, indent=2))
    print("config.json:", cfg)
    return cfg


def show_md(path):
    from IPython.display import Markdown, display
    display(Markdown(Path(path).read_text()))


def show_html_file(path, height=600):
    from IPython.display import HTML, display
    import html as _html
    src = _html.escape(Path(path).read_text())
    display(HTML(f'<iframe srcdoc="{src}" width="100%" height="{height}" style="border:1px solid #ccc"></iframe>'))


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def show_grid(images, titles=None, cols=5, size=2.8, borders=None, suptitle=None):
    """images: arrays or paths. borders: optional list of colours (e.g. 'green'/'red')."""
    import matplotlib.pyplot as plt
    images = list(images)
    if not images:
        print("(nothing to show)")
        return
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * size * 1.05))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= len(images):
            continue
        ax.imshow(load_rgb(images[i], max_side=512))
        if titles:
            ax.set_title(str(titles[i])[:60], fontsize=8)
        if borders and borders[i]:
            for s in ax.spines.values():
                s.set_visible(True); s.set_color(borders[i]); s.set_linewidth(4)
            ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
    if suptitle:
        fig.suptitle(suptitle)
    plt.tight_layout()
    plt.show()


def primary_image(meta, oid, data_dir="data"):
    ps = image_paths(meta.loc[int(oid)], data_dir)
    return str(ps[0]) if ps else None


def show_retrieval(query_img, results, meta, true_oid=None, data_dir="data", title=""):
    """Query + its ranked results; green border = correct object."""
    imgs = [query_img] + [primary_image(meta, o, data_dir) for o, _ in results]
    titles = ["QUERY" + (f" ({true_oid})" if true_oid else "")] + \
             [f"#{i+1} {o} ({s:.2f})\n{str(meta.loc[o, 'title'])[:28]}" for i, (o, s) in enumerate(results)]
    borders = [None] + [("green" if o == true_oid else "red") if true_oid else None for o, _ in results]
    show_grid(imgs, titles, cols=len(imgs), size=2.4, borders=borders, suptitle=title)


def show_result(out, data_dir="data"):
    """Pretty-print YUAGle.run(...) output."""
    import matplotlib.pyplot as plt
    m = out["match"]
    crop = out["crop"]
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.5))
    ax[0].imshow(crop); ax[0].set_title("detected crop"); ax[0].axis("off")
    ref = None
    if m:
        ps = [p for p in str(m.get("image_paths", "")).split(";") if p]
        ref = os.path.join(data_dir, ps[0]) if ps else None
    if ref:
        ax[1].imshow(load_rgb(ref, max_side=512))
    ax[1].set_title("catalog match"); ax[1].axis("off")
    plt.tight_layout(); plt.show()
    if m:
        print(f"MATCH: {m['title']} | {m['creators']} | {m['culture']} {m['date']} | object {m['object_id']}")
        print(f"score {m['score']:.3f}  confident={out['confident']}  detector_oid={out.get('detector_oid')}")
    recs = out["recommendations"]
    show_grid([os.path.join(data_dir, str(r["image_paths"]).split(";")[0]) for r in recs],
              [f"{r['title'][:26]}\n{r['culture']} {r['date']} ({r['similarity']:.2f})" for r in recs],
              cols=5, size=2.6, suptitle="5 similar works NOT on view")


def show_yolo_samples(yolo_dir, split="train", n=6, cols=3):
    import cv2
    import yaml
    names = yaml.safe_load(open(Path(yolo_dir) / "data.yaml"))["names"]
    imgs, titles = [], []
    for p in sorted((Path(yolo_dir) / "images" / split).glob("*.jpg"))[:n]:
        im = load_rgb(p).copy()
        H, W = im.shape[:2]
        lab = Path(yolo_dir) / "labels" / split / (p.stem + ".txt")
        labels = []
        for line in lab.read_text().splitlines() if lab.exists() else []:
            c, cx, cy, w, h = map(float, line.split())
            x0, y0, x1, y1 = int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H)
            cv2.rectangle(im, (x0, y0), (x1, y1), (255, 0, 0), 2)
            labels.append(str(names[int(c)]))
        imgs.append(im); titles.append(", ".join(labels))
    show_grid(imgs, titles, cols=cols, size=3.5)
