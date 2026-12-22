"""Preflight check: tries every library feature the pipeline uses, on tiny inputs, and says exactly
what is wrong if something is. Takes well under a minute.

    python -m yuagle.check_env                              # libraries only (CPU)
    python -m yuagle.check_env --models dinov2-s --yolo yolo11n.pt    # + models are downloaded and load
    python -m yuagle.check_env --gpu ...                    # + the GPU works with this PyTorch build

Exit code 0 = everything passed. It never downloads anything: a model that is not on disk is reported.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

RESULTS = []          # (status, name, detail)
SETUP_HINT = "rerun the setup:  bash <yuagle folder>/hpc/go.sh setup"


def run(name, fn, fix="", required=True):
    t = time.time()
    try:
        detail = fn() or ""
        RESULTS.append(("OK", name, str(detail)))
        print(f"[ OK ] {name}" + (f": {detail}" if detail else "") + f"  ({time.time() - t:.1f}s)", flush=True)
        return True
    except Exception as e:                                   # noqa: BLE001 - report everything
        status = "FAIL" if required else "WARN"
        msg = f"{type(e).__name__}: {str(e).strip().splitlines()[0] if str(e).strip() else ''}"
        RESULTS.append((status, name, msg))
        print(f"[{status}] {name}: {msg}" + (f"\n       FIX: {fix}" if fix else ""), flush=True)
        if os.environ.get("YUAGLE_CHECK_TRACE"):
            traceback.print_exc()
        return False


# ---------------------------------------------------------------------------

def c_python():
    import site
    assert sys.version_info >= (3, 10), f"Python {sys.version.split()[0]} is too old (need 3.10+)"
    user = site.getusersitepackages()
    leak = site.ENABLE_USER_SITE and os.path.isdir(user)
    assert not leak, (f"packages in {user} can override the environment. "
                      f"Set PYTHONNOUSERSITE=1 (hpc/common.sh does this)")
    return f"{sys.version.split()[0]} at {sys.prefix}"


def c_versions():
    import importlib
    import importlib.metadata as md
    mods = ["numpy", "pandas", "PIL", "cv2", "matplotlib", "yaml", "requests", "tqdm", "tabulate",
            "torch", "torchvision", "transformers", "huggingface_hub", "ultralytics"]
    vers = {}
    for m in mods:
        vers[m] = getattr(importlib.import_module(m), "__version__", "?")
    builds = [d.metadata["Name"] for d in md.distributions() if str(d.metadata["Name"]).lower().startswith("opencv")]
    assert len(builds) == 1, (f"{len(builds)} OpenCV builds installed ({', '.join(sorted(builds))}); they overwrite "
                              f"each other. Keep exactly one (opencv-contrib-python-headless)")
    lock = Path(__file__).resolve().parents[1] / "requirements-lock.txt"
    diff = []
    if lock.exists():
        want = dict(l.strip().split("==") for l in lock.read_text().splitlines() if "==" in l and not l.startswith("#"))
        for name, v in want.items():
            try:
                have = md.version(name)
            except md.PackageNotFoundError:
                diff.append(f"{name} missing")
                continue
            if have != v:
                diff.append(f"{name} {have} (tested {v})")
    note = f" | NOT the tested versions: {', '.join(diff[:6])}{' ...' if len(diff) > 6 else ''}" if diff else " | all tested versions"
    return ", ".join(f"{k} {v}" for k, v in vers.items() if k in ("numpy", "pandas", "cv2", "torch", "transformers", "ultralytics")) + note


def c_opencv():
    import cv2
    import numpy as np
    rng = np.random.default_rng(0)
    img = (rng.random((240, 320, 3)) * 255).astype(np.uint8)
    cv2.rectangle(img, (60, 50), (250, 190), (255, 255, 255), -1)
    cv2.circle(img, (150, 120), 40, (10, 60, 200), -1)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(500)
    k1, d1 = sift.detectAndCompute(g, None)
    M = cv2.getRotationMatrix2D((160, 120), 10, 1.0)
    g2 = cv2.warpAffine(g, M, (320, 240))
    k2, d2 = sift.detectAndCompute(g2, None)
    assert d1 is not None and d2 is not None and len(d1) >= 8, "SIFT found no keypoints"
    good = [m for m, n in (x for x in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2) if len(x) == 2) if m.distance < 0.8 * n.distance]
    if len(good) >= 8:
        cv2.findHomography(np.float32([k1[m.queryIdx].pt for m in good]), np.float32([k2[m.trainIdx].pt for m in good]), cv2.RANSAC, 5.0)
    src = np.float32([[0, 0], [320, 0], [320, 240], [0, 240]])
    cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, src + 5), (320, 240))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert ok and cv2.imdecode(buf, cv2.IMREAD_COLOR) is not None, "JPEG encode/decode failed"
    cv2.cvtColor(img, cv2.COLOR_RGB2LAB); cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    cv2.calcHist([img], [0, 1, 2], None, [8, 8, 4], [0, 180, 0, 256, 0, 256])
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cv2.connectedComponentsWithStats(th)
    cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    cv2.GaussianBlur(img, (0, 0), 1.5); cv2.filter2D(img, -1, np.ones((3, 3), np.float32) / 9)
    cv2.drawMatches(img, k1, img, k1, [], None)
    hog = "cv2.HOGDescriptor" if hasattr(cv2, "HOGDescriptor") else "built-in fallback (this OpenCV has no HOGDescriptor)"
    return f"OpenCV {cv2.__version__}, SIFT + matching + warps + JPEG ok, HOG: {hog}"


def c_tables_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import tempfile
    df = pd.DataFrame({"a": ["x", "x", "y"], "b": [1, 2, 3], "c": [True, False, True], "s": ["p", None, "q"]})
    df.groupby("a")[["b"]].mean().round(2).to_markdown()            # needs tabulate
    df.pivot_table(index="a", columns="c", values="b")
    df["s"] = df["s"].fillna("")
    with tempfile.TemporaryDirectory() as d:
        df.to_csv(f"{d}/t.csv", index=False)
        pd.read_csv(f"{d}/t.csv", dtype={"b": int})
        fig, ax = plt.subplots(1, 2, figsize=(3, 2))
        ax[0].imshow([[0, 1], [1, 0]]); ax[1].barh([0, 1], [1, 2])
        fig.savefig(f"{d}/t.png", dpi=50); plt.close(fig)
        assert os.path.getsize(f"{d}/t.png") > 0
    return f"pandas {pd.__version__} tables + matplotlib {matplotlib.__version__} PNG"


def c_yuagle():
    import numpy as np
    from yuagle.augment import TRANSFORMS, apply
    from yuagle.embedders import get_embedder
    from yuagle.synth_detection_data import foreground_mask, paste, procedural_background
    rng = np.random.default_rng(0)
    img = (rng.random((200, 160, 3)) * 255).astype(np.uint8)
    for t in TRANSFORMS:
        out = apply(img, t, 2, seed=1)
        assert out.ndim == 3 and out.dtype == np.uint8, f"transform {t} returned a bad image"
    scene = procedural_background(240, 320, rng)
    assert paste(scene, img, foreground_mask(img, "ceramic"), rng, "ceramic") is not None
    v = get_embedder("colorhist").embed([img, scene])
    assert v.shape[0] == 2 and abs(float((v[0] ** 2).sum()) - 1) < 1e-3
    return f"{len(TRANSFORMS)} photo corruptions, scene compositing, colour/HOG features"


def c_torch_cpu():
    import torch
    import torchvision
    x = torch.randn(2, 3, 32, 32)
    torch.nn.Conv2d(3, 4, 3)(x)
    torchvision.ops.nms(torch.tensor([[0., 0, 10, 10], [1, 1, 11, 11]]), torch.tensor([0.9, 0.8]), 0.5)
    return f"torch {torch.__version__} (CUDA build {torch.version.cuda}), torchvision {torchvision.__version__}"


def gpu_sanity():
    """(ok, message). Runs a real convolution with mixed precision on the GPU."""
    import torch
    if not torch.version.cuda:
        return False, "this PyTorch is a CPU-only build. " + SETUP_HINT
    if not torch.cuda.is_available():
        return False, ("PyTorch cannot use the GPU (no GPU in this job, or the NVIDIA driver is too old for CUDA "
                       f"{torch.version.cuda}). Ask for a GPU with --gpus=1 and try another partition")
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    archs = torch.cuda.get_arch_list()
    try:
        import torchvision
        x = torch.randn(2, 3, 64, 64, device="cuda")
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            y = torch.nn.Conv2d(3, 8, 3).cuda()(x)
        float(y.float().sum())
        torchvision.ops.nms(torch.tensor([[0., 0, 10, 10], [1, 1, 11, 11]], device="cuda"), torch.tensor([0.9, 0.8], device="cuda"), 0.5)
    except Exception as e:                                   # noqa: BLE001
        why = (f"this PyTorch build ({torch.__version__}) has no support for {name} ({arch}; build supports "
               f"{' '.join(archs)}). " + SETUP_HINT) if archs and arch not in archs else f"{type(e).__name__}: {str(e).splitlines()[0]}"
        return False, why
    mem = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    return True, f"{name} ({mem:.0f} GB, {arch}) works with torch {torch.__version__} / CUDA {torch.version.cuda}"


def c_gpu():
    ok, msg = gpu_sanity()
    assert ok, msg
    return msg


def c_model(name, device):
    def f():
        import numpy as np
        os.environ["YUAGLE_LOCAL_ONLY"] = "1"                 # the check must not download: a missing model = FAIL
        from yuagle.embedders import get_embedder
        emb = get_embedder(name, device=device)
        v = emb.embed([np.zeros((64, 48, 3), np.uint8)])
        assert v.shape[0] == 1 and np.isfinite(v).all()
        return f"loaded from disk, {v.shape[1]}-dim vectors on {emb.device if hasattr(emb, 'device') else 'cpu'}"
    return f


def c_yolo(weights, device):
    def f():
        import numpy as np
        from ultralytics import YOLO
        from yuagle.utils import resolve_weights
        path = resolve_weights(weights)
        assert Path(path).is_file(), f"{weights} is not downloaded (looked in $YUAGLE_WEIGHTS, $WORK/weights, $WORK, here)"
        model = YOLO(path)
        model.predict(np.zeros((320, 320, 3), np.uint8), imgsz=320, verbose=False, device=0 if device == "cuda" else "cpu")
        return f"{path} loads and predicts on {device}"
    return f


def c_fonts():
    from ultralytics.utils import USER_CONFIG_DIR
    f = Path(USER_CONFIG_DIR) / "Arial.ttf"
    assert f.is_file(), f"{f} missing (YOLO downloads it when it draws training plots)"
    return str(f)


def c_disk():
    import shutil
    work = Path(os.environ.get("WORK", ".")).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    t = work / ".write_test"; t.write_text("x"); t.unlink()
    free = shutil.disk_usage(work).free / 2 ** 30
    return f"{work} is writable, {free:,.0f} GB free" + ("  (LOW: a full run needs about 15 GB)" if free < 15 else "")


def c_gradio():
    import gradio
    return f"gradio {gradio.__version__}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="store_true", help="also check that the GPU works")
    ap.add_argument("--models", nargs="*", default=[], help="embedding models that must be on disk (e.g. clip-l14 dinov2-b)")
    ap.add_argument("--yolo", nargs="*", default=[], help="YOLO weight files that must be on disk")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    print("=== YUAGle environment check ===", flush=True)
    run("Python", c_python, SETUP_HINT)
    libs = run("libraries", c_versions, SETUP_HINT)
    if libs:
        run("OpenCV features", c_opencv, "install exactly one OpenCV build: " + SETUP_HINT)
        run("tables and plots", c_tables_plots, SETUP_HINT)
        run("YUAGle image code", c_yuagle, SETUP_HINT)
        run("PyTorch (CPU)", c_torch_cpu, SETUP_HINT)
        device = "cpu"
        if a.gpu and run("GPU", c_gpu):
            device = "cuda"
        for m in a.models:
            run(f"model {m}", c_model(m, device), "download it: " + SETUP_HINT)
        for w in a.yolo:
            run(f"YOLO {w}", c_yolo(w, device), "download it: " + SETUP_HINT)
        run("YOLO plot font", c_fonts, required=False)
        run("web app library", c_gradio, required=False)
    run("work folder", c_disk)
    fails = [r for r in RESULTS if r[0] == "FAIL"]
    warns = [r for r in RESULTS if r[0] == "WARN"]
    print(f"=== {len(RESULTS) - len(fails) - len(warns)} passed, {len(warns)} warnings, {len(fails)} FAILED ===", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
