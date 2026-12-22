#!/bin/bash
# One launcher for everything on the cluster. Run it on the LOGIN node, from any folder:
#
#     bash <yuagle folder>/hpc/go.sh setup     # 1. environment + downloads + self-test   (job, ~25-40 min, once)
#     bash <yuagle folder>/hpc/go.sh quick     # 2. short test on the real data, on a GPU  (job, ~15-20 min)
#     bash <yuagle folder>/hpc/go.sh run       # 3. the full pipeline                      (job, a few hours)
#     bash <yuagle folder>/hpc/go.sh status    # what is queued/running + the end of the newest log
#     bash <yuagle folder>/hpc/go.sh log       # follow the newest log live (Ctrl+C stops watching, not the job)
#     bash <yuagle folder>/hpc/go.sh app       # the web app (after the full run)
#     bash <yuagle folder>/hpc/go.sh cancel    # cancel all YUAGle jobs
#     bash <yuagle folder>/hpc/go.sh all       # setup -> quick -> run, each starting only if the one before passed
#
# Every step is a batch job, so nothing depends on keeping the terminal open.
# It works out all paths from its own location (see `go.sh paths`). Options go in front, e.g.
#     PARTITION=gpu_h100 GPUS=h100:1 bash .../go.sh run        STAGES="5 6" bash .../go.sh run
set -eo pipefail
HPC_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
export REPO="$(dirname "$HPC_DIR")"
source "$HPC_DIR/paths.sh"
CMD=${1:-help}
ME="bash $HPC_DIR/go.sh"

need_slurm() { command -v sbatch >/dev/null 2>&1 || { echo "sbatch not found: run this on the cluster's login node."; exit 1; }; }
job_of() { { squeue -h -u "$USER" -n "$1" -o "%i %T" 2>/dev/null || true; } | head -1; }
sb() { mkdir -p "$WORK/logs"; sbatch --parsable --chdir="$WORK" --output="$WORK/logs/%x-%j.out" --export=ALL "$@"; }
newest_log() { ls -t "$WORK"/logs/*.out 2>/dev/null | head -1; }
check_files() {
  [ -f "$REPO/run_all.py" ] || { echo "ERROR: $REPO does not look like the yuagle code folder."; exit 1; }
}
check_data() {
  if [ -z "$DATA_TAR" ] && [ ! -f "$WORK/data/metadata.csv" ]; then
    echo "ERROR: dataset not found. Put data.tar in $(dirname "$REPO")/  (or run with DATA_TAR=/path/to/data.tar in front)."; exit 1
  fi
}
check_setup() {
  if [ ! -f "$WORK/.setup_ok" ]; then
    local j; j=$(job_of yuagle-setup)
    if [ -n "$j" ]; then echo "The setup job is still ${j#* } (job ${j%% *}). Wait for it:  $ME status"; else
      echo "The setup has not finished successfully yet. Run:  $ME setup   (if it already ran, see:  $ME status)"; fi
    exit 1
  fi
}
no_duplicate() {
  local j; j=$(job_of "$1")
  if [ -n "$j" ]; then echo "A '$1' job is already ${j#* } (job ${j%% *}). Check it with:  $ME status   (or cancel:  $ME cancel)"; exit 1; fi
}
submit_setup() { sb --job-name=yuagle-setup --partition="${SETUP_PARTITION:-devel}" --cpus-per-task=4 --mem=15G --time=02:00:00 "$@" "$HPC_DIR/setup_env.sh"; }
submit_quick() { sb --job-name=yuagle-quick --partition="${QUICK_PARTITION:-gpu_devel}" --gpus="${QUICK_GPUS:-1}" --cpus-per-task=8 --mem=32G --time=01:00:00 "$@" "$HPC_DIR/run_all.sbatch" quick; }
submit_run()   { sb --job-name=yuagle-all --partition="${PARTITION:-gpu}" --gpus="${GPUS:-1}" --cpus-per-task="${CPUS:-8}" --mem="${MEM:-48G}" --time="${TIME:-12:00:00}" "$@" "$HPC_DIR/run_all.sbatch" full; }

case "$CMD" in
  paths)
    echo "code (REPO)        : $REPO"
    echo "dataset (DATA_TAR) : ${DATA_TAR:-NOT FOUND}"
    echo "environment        : $YUAGLE_ENV $([ -x "$YUAGLE_ENV/bin/python" ] && echo '(exists)' || echo '(not created yet)')"
    echo "work folder (WORK) : $WORK"
    echo "setup finished     : $([ -f "$WORK/.setup_ok" ] && echo "yes ($(cat "$WORK/.setup_ok"))" || echo no)"
    ;;
  setup)
    need_slurm; check_files; no_duplicate yuagle-setup
    jid=$(submit_setup)
    echo "Setup submitted (job $jid). It takes about 25-40 minutes."
    echo "  watch it : $ME log        (Ctrl+C stops watching, not the job)"
    echo "  check it : $ME status     -> it must end with 'SETUP OK'"
    echo "  then     : $ME quick"
    ;;
  quick)
    need_slurm; check_files; check_data; check_setup; no_duplicate yuagle-quick
    jid=$(submit_quick)
    echo "Quick test submitted (job $jid): tiny settings on the real data, ~15-20 minutes on a GPU."
    echo "  check it : $ME status     -> it must end with 'QUICK TEST PASSED'"
    echo "  then     : $ME run"
    ;;
  run)
    need_slurm; check_files; check_data; check_setup; no_duplicate yuagle-all
    jid=$(submit_run)
    echo "Full run submitted (job $jid) on partition ${PARTITION:-gpu}. It is resumable: if it stops, run '$ME run' again."
    echo "  check it : $ME status"
    echo "  results  : $WORK/results/REPORT.md and SCORECARD.md"
    ;;
  all)
    need_slurm; check_files; check_data
    for n in yuagle-setup yuagle-quick yuagle-all; do no_duplicate $n; done
    j1=$(submit_setup)
    j2=$(submit_quick --dependency=afterok:"$j1" --kill-on-invalid-dep=yes)
    j3=$(submit_run --dependency=afterok:"$j2" --kill-on-invalid-dep=yes)
    echo "Submitted: setup (job $j1) -> quick test (job $j2) -> full run (job $j3)."
    echo "Each one starts only if the one before it succeeded; otherwise the rest are cancelled automatically."
    echo "  check it : $ME status"
    ;;
  app)
    need_slurm; check_files; check_setup; no_duplicate yuagle-app
    jid=$(sb --job-name=yuagle-app --partition="${PARTITION:-gpu}" --gpus="${GPUS:-1}" --cpus-per-task=4 --mem=24G --time="${TIME:-04:00:00}" "$HPC_DIR/05_app.sbatch")
    echo "App submitted (job $jid). When it is running:  $ME status   shows the address (a gradio.live link if you used SHARE=1)."
    ;;
  status)
    need_slurm
    echo "--- your jobs (ST: PD = waiting, R = running; no rows = nothing queued or running) ---"
    squeue -u "$USER" -o "%.10i %.11P %.14j %.3t %.10M %.11l  %R"
    if command -v sacct >/dev/null 2>&1; then
      echo "--- finished today ---"
      sacct -u "$USER" -X --starttime today --format=JobID%10,JobName%14,State%14,Elapsed%10,ExitCode%8 2>/dev/null | grep -i -E "JobID|yuagle" || true
    fi
    L=$(newest_log)
    if [ -n "$L" ]; then echo "--- end of the newest log: $L ---"; tail -n "${LINES_SHOWN:-25}" "$L"; fi
    [ -f "$WORK/results/REPORT.md" ] && { echo "--- $WORK/results/REPORT.md ---"; cat "$WORK/results/REPORT.md"; }
    true
    ;;
  log)
    L=$(newest_log); [ -n "$L" ] || { echo "No log yet in $WORK/logs (job still waiting?). Try:  $ME status"; exit 0; }
    echo "Following $L   (Ctrl+C stops watching; the job keeps running)"; tail -n 40 -f "$L"
    ;;
  cancel)
    need_slurm
    scancel -u "$USER" -n yuagle-setup,yuagle-quick,yuagle-all,yuagle-app && echo "Cancelled all YUAGle jobs."
    ;;
  *)
    sed -n '2,15p' "$HPC_DIR/go.sh" | sed 's/^# \{0,1\}//'
    ;;
esac
