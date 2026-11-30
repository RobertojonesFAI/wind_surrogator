#!/bin/bash
# Evaluate several trained models on the same split of one snapshot, so their numbers are
# comparable (the validation loss printed during training is not: each snapshot has its own
# validation cases).
#
#   mkdir -p logs
#   PROJECT=/path/to/global SNAPSHOT=b2 RUNS="b1_e300 b2 b2_e300" EXTRA_CONFIG=config/global.yaml \
#     sbatch -p gpu hpc/evaluate_gpu.slurm
#
# Writes $PROJECT/checkpoints/<run>/eval_<split>_<snapshot>/{metrics_<split>.json,cases_<split>.csv}
# and prints the metrics of each run (overall, per height, per region and relief).
#
# Settings (environment variables):
#   PROJECT       project folder (contains snapshots/ and checkpoints/)
#   SNAPSHOT      snapshot whose split is used, e.g. b2 (use the newest: its test split
#                 contains the older snapshots' test cases)
#   RUNS          checkpoint folders to evaluate, e.g. "b1_e300 b2"
#   SPLIT         test (default) or val
#   EXTRA_CONFIG  YAML merged after hpc/cluster.yaml, e.g. config/global.yaml
#   ENV_NAME      micromamba env with PyTorch (default ml)
#SBATCH -J windeval
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH -t 02:00:00
#SBATCH -o logs/windeval_%j.out

set -euo pipefail

PROJECT="${PROJECT:?set PROJECT}"
SNAPSHOT="${SNAPSHOT:?set SNAPSHOT}"
RUNS="${RUNS:?set RUNS, e.g. \"b1_e300 b2\"}"
SPLIT="${SPLIT:-test}"
ENV_NAME="${ENV_NAME:-ml}"
SNAP="$PROJECT/snapshots/$SNAPSHOT"

[ -f "$SNAP/MANIFEST.txt" ] || { echo "no finished snapshot at $SNAP" >&2; exit 1; }
[ -f "$SNAP/$SPLIT.tar" ] || { echo "no $SPLIT.tar in $SNAP" >&2; exit 1; }

export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/mamba}"
eval "$("$HOME/bin/micromamba" shell hook -s bash)"
micromamba activate "$ENV_NAME"
export PYTHONUNBUFFERED=1

cd "${SLURM_SUBMIT_DIR:-$PWD}"
LOCAL="${TMPDIR:-/tmp}/windeval_${SLURM_JOB_ID:-local}"
mkdir -p "$LOCAL/dataset"
trap 'rm -rf "$LOCAL"' EXIT
tar -C "$LOCAL/dataset" -xf "$SNAP/$SPLIT.tar"

EXTRA_ARGS=()
if [ -n "${EXTRA_CONFIG:-}" ]; then EXTRA_ARGS+=(--config "$EXTRA_CONFIG"); fi

for run in $RUNS; do
  echo "===== $run"
  python -m windsurrogate --config hpc/cluster.yaml ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    --set project_dir="$PROJECT" --set output.dataset_dir="$LOCAL/dataset" \
    evaluate --checkpoint "$PROJECT/checkpoints/$run/best.pt" --split "$SPLIT" \
    --out "$PROJECT/checkpoints/$run/eval_${SPLIT}_${SNAPSHOT}" --figures 0
done
