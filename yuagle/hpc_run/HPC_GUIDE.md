# Running YUAGle on Bouchet (Yale HPC)

One launcher does everything: **`hpc/go.sh`**. Every step is a batch job, so you never have to keep a terminal open or wait at a prompt. The launcher works out all folders from where the code is, so there is nothing to configure.

`run_all.py` is the pipeline itself (notebooks 2–6 in one resumable script): preprocessing → CLIP/DINOv2 indexes and tests → YOLO training → full-system examples → evaluation and scorecard.

## Folder layout it expects

Put the code and the dataset next to each other. Everything else is created beside them:

```
<your folder>/
├── yuagle/                  the code (unzipped yuagle.zip)
├── data.tar                 the dataset from the scraper
├── envs/yuagle/             Python environment          (created by setup)
└── project/yuagle_work/     downloads, indexes, models, results, logs   (created)
```

## The steps

Below, `go` stands for `bash <your folder>/yuagle/hpc/go.sh`.

| # | Command | What it does | Time | It worked if |
|---|---|---|---|---|
| 1 | `go setup` | Builds the Python 3.13 environment with the exact tested package versions, downloads CLIP / DINOv2 / YOLO, checks every library feature, then runs the **whole pipeline on a tiny fake dataset** | ~25–40 min, once | the log ends with `SETUP OK` |
| 2 | `go quick` | Tiny settings on the real data, on a GPU | ~15–20 min | the log ends with `QUICK TEST PASSED` |
| 3 | `go run` | The full pipeline | a few hours | the log ends with `FULL RUN FINISHED` |

Between steps:

- `go status` shows your jobs, what finished today, and the end of the newest log.
- `go log` follows the newest log live. **Ctrl+C** stops watching; it never stops the job.
- `go cancel` cancels all YUAGle jobs.
- `go paths` shows which folders it is using.

`go quick` and `go run` refuse to start until the setup has ended with `SETUP OK`. If any step fails, fix it and run the same command again: finished work is reused. `go all` queues all three so that each starts only if the one before passed.

## Why this setup is hard to break

- **Exact versions.** `requirements-lock.txt` pins every package to the version the pipeline was tested with, on Python 3.13. Newer releases (such as OpenCV 5.1, which dropped a feature the code uses) cannot slip in.
- **One OpenCV.** The installer removes every OpenCV build and installs exactly one.
- **Self-test before GPU time.** The setup runs the real pipeline end to end on fake data. If a library is wrong, you find out here, in minutes.
- **GPU check first.** Every GPU job starts by running a real computation on its GPU. If PyTorch cannot use that GPU, the job stops in the first minute with the reason, instead of failing stage by stage.
- **No downloads during jobs.** Models are downloaded in the setup and read from disk afterwards.
- **Clean Python.** Jobs use the environment's own `python` directly. Modules or other Python installs loaded in your login shell are cleared first.

## Results

Everything is in `<your folder>/project/yuagle_work/`:

| Where | What |
|---|---|
| `results/REPORT.md` | One line per stage: done/failed + the headline result |
| `results/SCORECARD.md` | Final numbers vs the proposal's targets (80% top-1, 90% top-5), detector mAP, recommendation scores, team ratings |
| `results/2_preprocessing/` … `results/6_evaluation/` | Figures and tables per stage |
| `models/`, `indexes/`, `config.json` | Trained detector, vector indexes, and which models were picked |
| `logs/` | One log per job |

Copy the results to your laptop:

```bash
scp -r NETID@bouchet.ycrc.yale.edu:<your folder>/project/yuagle_work/results ./yuagle_results
```

## Later: real photos, ratings, the web app

- **Real photos:** put them in `project/yuagle_work/real_photos/<object_id>/<condition>/IMG.jpg` (conditions such as `straight`, `angled`, `far`, `hard`), then `STAGES="5 6" go run`.
- **Ratings:** teammates fill in `results/3_embeddings/recommend_*/manual_ratings_template.csv` and save copies as `project/yuagle_work/ratings/<name>.csv`, then `STAGES="6" go run`.
- **Web app:** `SHARE=1 go app`, then `go status` shows a `gradio.live` link that opens on a phone.

## Options (put them in front of the command)

| Option | Example | Meaning |
|---|---|---|
| `PARTITION`, `GPUS` | `PARTITION=gpu_h100 GPUS=h100:1 go run` | Faster GPUs (default partition `gpu`) |
| `TIME`, `CPUS`, `MEM` | `TIME=1-00:00:00 go run` | Job size (default 12 h, 8 CPUs, 48 GB) |
| `STAGES` | `STAGES="3 4" go run` | Only some stages |
| `EXTRA` | `EXTRA="--epochs 40 --n-train 6000" go run` | Extra `run_all.py` options (`--generic-detector`, `--redo`, …) |
| `FRESH` | `FRESH=1 go setup` | Rebuild the environment from scratch |
| `DATA_TAR` | `DATA_TAR=/path/data.tar go quick` | Dataset somewhere else |

## If something goes wrong

| What you see | What to do |
|---|---|
| A `[FAIL]` line in the log | It names what is wrong and the fix. Most often: `go setup` again |
| `The setup has not finished successfully yet` | `go status`. If the setup failed, the end of its log says why |
| `A 'yuagle-…' job is already …` | That job is still queued or running. `go status`, or `go cancel` to start over |
| `GPU PROBLEM: this PyTorch build has no support for …` | `FRESH=1 go setup` (installs the CUDA 12.8 build that supports every Bouchet GPU) |
| `sbatch: error: … QOS … limit` / `invalid partition` | Your account cannot use that partition or size. Try `PARTITION=gpu_devel TIME=06:00:00 go run`, and check `sinfo -s` |
| The job ran out of time | `go run` again. It continues where it stopped |
| `CUDA out of memory` | `EXTRA="--yolo-batch 16 --batch-size 64" go run` |
| A stage says FAILED in `REPORT.md` | The error is in the job's log (`go status`). After fixing: `STAGES="N" go run` |
