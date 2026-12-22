"""helpers for the colab notebooks: drive <-> local syncing, config, and quick plots."""
from __future__ import annotations

import json
import os
import shutil
import tarfile
from pathlib import Path

import numpy as np

from .utils import image_paths, load_rgb


# ---------------------------------------------------------------------------
# paths / syncing
# ---------------------------------------------------------------------------

def safe(name: str) -> str:
    """model spec -> folder name ('dino:/x/y' -> 'dino__x_y')."""
    return name.replace(":", "_").replace("/", "_").replace("+", "_")


def pack_data(project: str, data_dir: str):
    """tars the dataset into the drive folder (one big file restores way faster than 9k small ones)."""
    tmp = Path("/tmp/data.tar")
    with tarfile.open(tmp, "w") as tf:
        tf.add(data_dir, arcname="data", filter=lambda ti: None if "/manifests" in ti.name else ti)
    shutil.copy(tmp, Path(project) / "data.tar")
    print(f"Saved {Path(project) / 'data.tar'} ({tmp.stat().st_size / 1e9:.2f} GB)")


def restore_data(project: str, work: str) -> str:
    """makes sure WORK/data exists (from drive's data.tar, otherwise a copy of drive's data/ folder)."""
    dst = Path(work) / "data"
    if (dst / "metadata.csv").exists():
        print("data already on local disk")
        return "data"
    tar = Path(project) / "data.tar"
    if tar.exists():
        print("extracting data.tar from Drive ...")
        with tarfile.open(tar) as tf:          # later copies of a file in the tar overwrite earlier ones
            tf.extractall(work, filter="data")
    elif (Path(project) / "data" / "metadata.csv").exists():
        print("copying data/ from Drive (slow; run the last cell of notebook 1 to make data.tar) ...")
        shutil.copytree(Path(project) / "data", dst, ignore=shutil.ignore_patterns("manifests"))
    else:
        raise FileNotFoundError("No dataset found in the Drive folder - run notebook 1 first.")
    print("data ready:", dst)
    return "data"


def load_config(project: str) -> dict:
    p = Path(project) / "config.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_config(project: str, **kw) -> dict:
    cfg = load_config(project)
    cfg.update(kw)
    (Path(project) / "config.json").write_text(json.dumps(cfg, indent=2))
    print("config.json:", cfg)
    return cfg


def show_html_file(path, height=600):
    from IPython.display import HTML, display
    import html as _html
    src = _html.escape(Path(path).read_text())
    display(HTML(f'<iframe srcdoc="{src}" width="100%" height="{height}" style="border:1px solid #ccc"></iframe>'))


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def show_grid(images, titles=None, cols=5, size=2.8, borders=None, suptitle=None):
    """images: arrays or paths. borders: optional list of colours (like 'green'/'red')."""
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
    """query + its ranked results, green border = correct object."""
    imgs = [query_img]
    titles = ["QUERY (" + str(true_oid) + ")" if true_oid else "QUERY"]
    borders = [None]
    for i, (o, s) in enumerate(results):
        imgs.append(primary_image(meta, o, data_dir))
        titles.append(f"#{i+1} {o} ({s:.2f})\n{str(meta.loc[o, 'title'])[:28]}")
        if not true_oid:
            borders.append(None)
        elif o == true_oid:
            borders.append("green")
        else:
            borders.append("red")
    show_grid(imgs, titles, cols=len(imgs), size=2.4, borders=borders, suptitle=title)


def show_result(out, data_dir="data"):
    """pretty prints the output of YUAGle.run(...)."""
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
        lines = lab.read_text().splitlines() if lab.exists() else []
        for line in lines:
            c, cx, cy, w, h = map(float, line.split())
            x0 = int((cx - w / 2) * W)
            y0 = int((cy - h / 2) * H)
            x1 = int((cx + w / 2) * W)
            y1 = int((cy + h / 2) * H)
            cv2.rectangle(im, (x0, y0), (x1, y1), (255, 0, 0), 2)
            labels.append(str(names[int(c)]))
        imgs.append(im); titles.append(", ".join(labels))
    show_grid(imgs, titles, cols=cols, size=3.5)
