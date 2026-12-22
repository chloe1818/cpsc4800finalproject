# yuagle: the code

This is the python package behind our project. You take a photo of an asian art piece that's on view at the YUAG, and the app tells you what it is and shows the 5 most similar pieces that are *not* on view. The colab notebooks we actually ran are in `notebooks/` one level up (see `START_HERE.md` there). Yhey import straight from this folder.

## How It Works

```
photo
  │
  ▼
YOLO detector ── finds the artwork in the photo (box)
  │               └─ our version has 1 class per on-view piece, so it also guesses WHICH piece it is
  ▼
crop ──► CLIP or DINOv2 ──► 1 vector (embedding)
                              │
                              ▼
         nearest on-view piece by cosine similarity (~250 pieces, a few catalog photos each)
         + the detector's guess as a bonus vote   + optional SIFT keypoint check (classic CV)
                              │
                              ▼
         identified: catalog record (title, maker, date, culture, link)
                              │
                              ▼
         its vector vs every off-view piece (~7.5k) ──► 5 closest
         (small bonus for the same classification / culture, plus a diversity step so the
          5 aren't near copies of each other)
```

If the match isn't confident, the app says so, shows the other candidates, and recommends straight from the photo instead.

## What’s In Here

| file | what it does | milestone |
| :---- | :---- | :---- |
| `yuagle/augment.py` | 13 photo corruptions (glare, perspective, crop, occlusion, blur, ...), 3 severities each | M1/M2 |
| `yuagle/embedders.py` | CLIP, DINOv2, and a colour histogram \+ HOG baseline. they all return normalised vectors | M2/M3 |
| `yuagle/index.py` | builds the vector index for one model (every piece, every view) and does the search | M3 |
| `yuagle/rerank.py` | SIFT \+ RANSAC check that re-orders the top 10 (mostly helps paintings) | M3 |
| `yuagle/synth_detection_data.py` | makes YOLO training data with no hand labelling by pasting catalog images into gallery-like scenes | M3 |
| `yuagle/train_detector.py` | fine-tunes YOLO11 on those scenes | M3 |
| `yuagle/detector.py` | runs the detector on a photo and crops out the artwork | M3 |
| `yuagle/pipeline.py` | the whole system: `YUAGle.run(photo)` gives back the match \+ 5 off-view recommendations | M3 |
| `app.py` | the gradio web app (upload or webcam) | M4 |
| `yuagle/evaluate.py` | the `synthetic` / `real` / `recommend` evaluations, with tables and plots | M5 |
| `yuagle/colab.py` | helpers for the notebooks (drive syncing, image grids, showing results) | \- |
| `yuagle/utils.py` | loading images and metadata, coarse object classes | \- |
| `yuagle/scrape.py`, `find_ids.py`, `ids_from_html.py` | command-line versions of the scraper (notebook 1 is the one we used) | M1 |
| `tests/make_fake_data.py` | a tiny fake dataset for checking that everything runs | \- |

&nbsp;

## Steps To Run Our Project

1. Run Notebook 1, scrape the data&nbsp;  
2. Run Notebook 2 (optional)  
3. Run Notebook 3, build the indexes&nbsp;  
4. Run the detector on the HPC (steps shown below)  
5. Run Notebook 5, the app and the photo labeling.&nbsp;  
6. Run Notebook 6, the final results&nbsp;

Note: Notebook 4 should NOT be run because it is the Google colab version of the detector. You should be running the detector on the HPC instead.&nbsp;

## The Detector

The detector we used (`models/detector_onview.pt`) was trained on yale's bouchet cluster with `synth_detection_data.py` and `train_detector.py`, using 12,000 scenes and 80 epochs. notebook 4 runs the same code at a smaller size in colab (4,000 scenes, 40 epochs). the app itself runs with the detector off (DINOv2 \+ SIFT), since that scored best on our real photos.

To run it on bouchet, put \`data.tar\` next to the \`hpc\_run/\` folder, then run these one at a time (each has to finish before the next):

1\. \`bash hpc\_run/hpc/go.sh setup\` installs everything and runs a self-test

2\. \`bash hpc\_run/hpc/go.sh quick\` is a short test on the real data

3\. \`bash hpc\_run/hpc/go.sh run\` is the full run

\`bash hpc\_run/hpc/go.sh status\` shows how it's going. full instructions are in \`hpc\_run/HPC\_GUIDE.md\`.