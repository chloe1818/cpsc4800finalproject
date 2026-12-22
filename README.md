# YUAGle

Take a photo of an Asian art piece that's on view at the Yale University Art Gallery (YUAG). YUAGle tells you which piece it is and shows you 5 similar pieces from the collection that *aren't* on view.

CPSC 4800 final project, fall 2026. Team: Chloe Wu, Darren Chen, Hrishita Shah, José María Salvador.

**[Read our final report (PDF)](Final_Report.pdf)**

## How it works

```
photo
  │
  ▼
YOLO detector (optional, off in our final setup) ── finds the artwork and crops the photo to it
  │
  ▼
DINOv2 ──► one vector for the photo
  │
  ▼
nearest of the 256 on-view pieces, then a SIFT + RANSAC check re-orders the top 10
  │
  ▼
identified piece: title, maker, date, culture, catalog link
  │
  ▼
CLIP compares it with about 7,500 pieces that aren't on view ──► 5 similar pieces
(small bonus for the same classification / culture, plus a step that keeps the 5 from being near copies)
```

If the match isn't confident, the app says so and shows the other candidates.

## Results

- **Real gallery photos:** the right piece came first 91.6% of the time and was in the top 5 98.3% of the time, on 237 of our own photos covering 228 of the 256 on-view pieces. Our targets were 80% and 90%.
- **Recommendations:** 4.1 out of 5 on average, from 1,000 ratings (four of us, 250 suggestions each).

Two things to know about these numbers. We picked the best setup using the same photos, so 91.6% is the best result we saw and not a separate test score. We also labelled the photos by picking from the app's own guesses (219 of the 237 were its first guess), so the labels could lean toward what the model already gets right.

The full tables are in `results/`.

## What's in this repo

| Folder / file | What it is |
| :---- | :---- |
| `notebooks/` | the 6 Colab notebooks we ran, in order |
| `yuagle/` | our Python code, which the notebooks import (see "The code" below) |
| `yuagle/hpc_run/` | the code we ran on Yale's Bouchet cluster to train the detector. We tidied `run_all.py` after the run (imports moved to the top, comments removed), and it does the same thing |
| `indexes/` | the saved image embeddings for each model |
| `models/` | our trained YOLO detectors. `detector_onview.pt` is the one we used, trained on Bouchet. `detector_onview_colab.pt` is the smaller Colab run from notebook 4 |
| `real_photos/` | the photos we took in the gallery, and their labels |
| `ratings/` | our 1-5 ratings of the recommendations |
| `results/` | the evaluation outputs (tables, heatmaps, failure pages) |
| `config.json` | which indexes and detector the notebooks use |
| `Final_Report.pdf` | our report |

The dataset (`data.tar`, about 340 MB) is too big for this repo. Notebook 1 makes it from scratch in about 45-90 minutes. On-view status changes as the galleries rotate, so a new scrape may not match ours exactly.

## How to run it

The notebooks run in Google Colab and install their own packages. They look for this repo in Google Drive at `My Drive/CPSC 4800 Final Project/yuagle code`, so download it, name the folder `yuagle code`, and put it there.

| Step | Run | What it does |
| :---- | :---- | :---- |
| 1 | `1_scraper.ipynb` | finds every Asian art object, marks which are on view, and downloads the records and photos into `data.tar` |
| 2 | `2_preprocessing.ipynb` (optional) | figures and checks only |
| 3 | `3_embeddings_retrieval.ipynb` | builds the indexes, compares CLIP and DINOv2, and runs the synthetic tests |
| 4 | the detector, on Bouchet (below) | makes 12,000 synthetic scenes and trains YOLO for 80 epochs |
| 5 | `5_app.ipynb` | the web app, and the page we used to label our photos |
| 6 | `6_evaluation.ipynb` | results on our real photos, our ratings, and the final scorecard |

**Just want the app?** Run notebook 1 for the dataset, then go straight to notebook 5. The indexes and the detector are already saved here. Skip the "trying it on one photo" cell, which needs our original photo folder.

`4_detector.ipynb` is a smaller Colab version of step 4 (4,000 scenes, 40 epochs). We didn't use it for our results, so you can skip it.

### Step 4: training the detector on Bouchet

Put `data.tar` next to the `hpc_run/` folder, then run these one at a time. Each has to finish before the next.

```bash
bash hpc_run/hpc/go.sh setup    # installs everything and runs a self-test
bash hpc_run/hpc/go.sh quick    # a short test on the real data
bash hpc_run/hpc/go.sh run      # the full run
bash hpc_run/hpc/go.sh status   # shows how it's going
```

Then copy `project/yuagle_work/models/detector_onview.pt` into `models/`. The full instructions are in [`yuagle/hpc_run/HPC_GUIDE.md`](yuagle/hpc_run/HPC_GUIDE.md).

### Where we ran it

We ran the notebooks in Colab on a T4 GPU, except notebook 6, whose saved run was on CPU. The detector was trained on Bouchet.

## The code

These are inside the `yuagle/` folder.

| File | What it does |
| :---- | :---- |
| `yuagle/augment.py` | 13 photo corruptions (glare, perspective, crop, blur, ...), 3 severities each |
| `yuagle/embedders.py` | CLIP, DINOv2, and a color histogram + HOG baseline |
| `yuagle/index.py` | builds the vector index for one model and searches it |
| `yuagle/rerank.py` | the SIFT + RANSAC check that re-orders the top 10 |
| `yuagle/synth_detection_data.py` | makes YOLO training scenes by pasting catalog images into gallery-like backgrounds |
| `yuagle/train_detector.py` | fine-tunes YOLO11 on those scenes |
| `yuagle/detector.py` | runs the detector on a photo and crops out the artwork |
| `yuagle/pipeline.py` | the whole system: `YUAGle.run(photo)` returns the match and 5 recommendations |
| `yuagle/evaluate.py` | the synthetic, real-photo, and recommendation evaluations |
| `yuagle/colab.py`, `yuagle/utils.py` | helpers |
| `yuagle/scrape.py`, `find_ids.py`, `ids_from_html.py` | command-line versions of the scraper |
| `app.py` | the Gradio web app |
| `tests/make_fake_data.py` | a tiny fake dataset for checking that everything runs |

## AI disclosure

We used Cluade for formatting the code
