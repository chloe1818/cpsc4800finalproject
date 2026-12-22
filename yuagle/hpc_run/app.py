"""Milestone 4 - YUAGle web app (Gradio).

Upload / snap a photo of an on-view artwork ->
  * the detected artwork (box drawn on the photo)
  * its catalog record (title, maker, date, culture, link)
  * 5 visually similar works from the Asian Art collection that are NOT on view

Run (on a Bouchet GPU node, or a laptop - CPU works, just slower):
  python app.py --data data --id-index indexes/dinov2-b --rec-index indexes/clip-l14 \
      --detector yolo --detector-weights runs/detect/artwork/weights/best.pt --port 7860
Then from your laptop:  ssh -N -L 7860:<node-name>:7860 <netid>@bouchet.ycrc.yale.edu
and open http://localhost:7860  (or add --share for a temporary public gradio.live link).
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from yuagle.pipeline import YUAGle
from yuagle.utils import load_rgb


def build_ui(app: YUAGle, data_dir: str):
    import gradio as gr
    from pathlib import Path

    def first_image(info):
        ps = [p for p in str(info.get("image_paths", "")).split(";") if p]
        return str(Path(data_dir) / ps[0]) if ps else None

    def card(c):
        if not c:
            return "No match."
        view = "On view" if c.get("on_view") is True else ("Not on view" if c.get("on_view") is False else "")
        link = f"[Open in YUAG catalog]({c['url']})" if c.get("url") else ""
        return (f"### {c.get('title') or 'Untitled'}\n"
                f"**{c.get('creators') or 'Unknown maker'}**  \n"
                f"{c.get('culture', '')} · {c.get('date', '')}  \n"
                f"{c.get('medium', '')}  \n"
                f"*{c.get('classification', '')}* · {view} · object {c.get('object_id')}  \n{link}")

    def predict(image):
        if image is None:
            return None, "Upload a photo first.", None, [], []
        img = load_rgb(image, max_side=1600)
        out = app.run(img)
        vis = img.copy()
        if out["box"]:
            x0, y0, x1, y1 = map(int, out["box"])
            t = max(2, img.shape[1] // 200)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 215, 0), t)
        top = out["match"]
        conf = (f"similarity {top['score']:.3f}" + ("" if out["confident"]
                else "  \n⚠️ **Not sure** - check the other candidates below.")) if top else ""
        others = [(first_image(c), f"{c['title'][:40]} ({c['score']:.2f})")
                  for c in out["candidates"][1:] if first_image(c)]
        recs = [(first_image(r), f"{r['title'][:45]} — {r['culture']} {r['date']} (sim {r['similarity']:.2f})")
                for r in out["recommendations"] if first_image(r)]
        return vis, card(top) + "\n\n" + conf, first_image(top) if top else None, others, recs

    with gr.Blocks(title="YUAGle") as demo:
        gr.Markdown("# YUAGle\nPhotograph an artwork in the YUAG Asian Art galleries to identify it "
                    "and discover similar works that are currently **not on view**.")
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(label="Your photo", type="numpy", sources=["upload", "webcam"])
                btn = gr.Button("Identify", variant="primary")
            with gr.Column(scale=1):
                vis = gr.Image(label="Detected artwork", interactive=False)
        with gr.Row():
            ref = gr.Image(label="Catalog image", interactive=False, height=260)
            info = gr.Markdown()
        recs = gr.Gallery(label="5 similar works not on view", columns=5, height=300)
        with gr.Accordion("Other possible matches", open=False):
            others = gr.Gallery(columns=4, height=200)
        btn.click(predict, inp, [vis, info, ref, others, recs])
        inp.upload(predict, inp, [vis, info, ref, others, recs])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="config.json from run_all.py (fills in indexes + detector)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--id-index", default="indexes/dinov2-b")
    ap.add_argument("--rec-index", default=None, help="defaults to --id-index")
    ap.add_argument("--detector", choices=["none", "yolo", "world"], default="none")
    ap.add_argument("--detector-weights", default=None)
    ap.add_argument("--geo", action="store_true", help="SIFT re-ranking of the top-10")
    ap.add_argument("--tau", type=float, default=None, help="confidence threshold from `evaluate real`")
    ap.add_argument("--device", default=None)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    if a.config:
        import json
        cfg = json.load(open(a.config))
        a.id_index = cfg.get("ID_INDEX", a.id_index)
        a.rec_index = a.rec_index or cfg.get("REC_INDEX")
        det = cfg.get("DETECTOR_ONVIEW") or cfg.get("DETECTOR_SINGLE")
        if det and a.detector == "none":
            a.detector, a.detector_weights = "yolo", det
        a.tau = a.tau if a.tau is not None else cfg.get("TAU")
    app = YUAGle(a.data, id_index=a.id_index, rec_index=a.rec_index, detector_mode=a.detector,
                 detector_weights=a.detector_weights, geo_rerank=a.geo, device=a.device, tau=a.tau)
    import gradio as gr
    build_ui(app, a.data).launch(server_name="0.0.0.0", server_port=a.port, share=a.share,
                                 allowed_paths=[a.data])


if __name__ == "__main__":
    main()
