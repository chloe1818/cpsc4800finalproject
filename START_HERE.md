# yuagle: start here

yuagle is our CPSC 4800 final project. you take a photo of an asian art piece that's on view at the yale university art gallery, and it figures out which piece it is and shows you 5 similar pieces from the collection that *aren't* on view, in order to aid with exploration and research.

## what's in this folder

| folder / file | what it is |
| :---- | :---- |
| notebooks/ | the 6 colab notebooks we ran, in order (table below) |
| yuagle/ | our python code. the notebooks import it straight from this folder |
| yuagle/hpc\_run/ | the exact code we ran on yale's bouchet cluster to train the detector (run\_all.py, started with hpc/go.sh, see HPC\_GUIDE.md) |
| indexes/ | the saved image embeddings for each model (CLIP, DINOv2, colour histogram) |
| models/ | our trained YOLO detectors (one class per on-view piece). detector\_onview.pt is the one we used, trained on yale's bouchet cluster. detector\_onview\_colab.pt is the smaller colab run from notebook 4 |
| real\_photos/ | the photos we took in the gallery |
| ratings/ | our 1-5 ratings of the recommendations |
| results/ | all the evaluation outputs (tables, heatmaps, failure pages) |
| config.json | which index and detector the app uses (notebook 3 writes the index paths, the detector path points to our bouchet model) |

the dataset itself (data.tar, \~340 MB) lives one level up, in CPSC 4800 Final Project/dataset/.

## the notebooks

| \# | notebook | what it does | GPU? |
| :---- | :---- | :---- | :---- |
| 1 | 1\_scraper.ipynb | finds every asian art object on yale's open API, marks which are on view, downloads the records \+ photos into data.tar | no |
| 2 | 2\_preprocessing.ipynb | the photo corruptions we test with, foreground masks for 3D objects, SIFT \+ RANSAC matching, colour/HOG baseline | no |
| 3 | 3\_embeddings\_retrieval.ipynb | CLIP vs DINOv2, top-1 / top-5 tests, the 5 off-view recommendations | yes |
| 4 | 4\_detector.ipynb | trains YOLO on fake gallery scenes made from the catalog photos (the smaller colab run, see below) | yes |
| 5 | 5\_app.ipynb | runs the whole system on a photo, starts the web app, and has the tool we used to label our gallery photos | yes |
| 6 | 6\_evaluation.ipynb | results on our real gallery photos, failure cases, our ratings, and the final scorecard | yes |

each notebook saves its results back into this folder, so the next one picks them up.

## running them

we ran the notebooks in google colab with a T4 GPU. the one exception is the detector we used: we trained it on yale's bouchet cluster with the same code as notebook 4 but more data (12,000 scenes instead of 4,000, and 80 epochs instead of 40). the notebooks look for this folder at My Drive/CPSC 4800 Final Project/yuagle code, so if the project folder was shared with you, it needs a shortcut in your My Drive (in drive: right click it, organize, add shortcut).

the scraper (notebook 1\) only needed to run once and takes about 45-90 min.

&nbsp;

## ai disclosure

we used claude (anthropic’s ai assistant) to assist us in formatting the code.&nbsp;