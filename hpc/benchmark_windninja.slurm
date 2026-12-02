#!/bin/bash
# Big Southern Butte benchmark on Borah: compare wind_surrogator separately against
# WindNinja-COM (momentum_flag=false) and WindNinja-CFD (momentum_flag=true, NinjaFOAM).
#
# Prepare inputs once on the login node (compute nodes have no internet):
#   python tools/benchmark_windninja.py --config config/global.yaml fetch \
#     --out-dir $PROJECT/bench_bsb --cases-jsonl $PROJECT/cases.jsonl
#
# Then submit the three independent runs and the report (use -p short when bsudfq is at its CPU QOS cap):
#   mkdir -p logs
#   MODE=surrogate PROJECT=$PROJECT RUN=b2_e300_last BENCH_CPU_THREADS=8 \
#     sbatch -p gpu-l40 --gres=gpu:L40:1 -c 8 --mem=32G -t 00:30:00 hpc/benchmark_windninja.slurm
#   MODE=com PROJECT=$PROJECT \
#     sbatch -p short -c 24 --mem=64G -t 01:00:00 hpc/benchmark_windninja.slurm
#   MODE=cfd NUM_SHARDS=6 PROJECT=$PROJECT \
#     sbatch -p short --array=0-5 -c 24 --mem=96G -t 06:00:00 hpc/benchmark_windninja.slurm
#   MODE=report PROJECT=$PROJECT \
#     sbatch -p short -c 4 --mem=16G -t 00:15:00 hpc/benchmark_windninja.slurm
#
# Environment variables:
#   PROJECT            project folder (contains checkpoints/, containers/, bench_bsb/)
#   MODE               surrogate | com | cfd | report
#   BENCH_DIR          benchmark folder (default: $PROJECT/bench_bsb)
#   RUN                checkpoint folder under $PROJECT/checkpoints/ (for MODE=surrogate)
#   SIF                Apptainer image path (default: $PROJECT/containers/windninja.sif)
#   THREADS            CPU threads per WindNinja job (default: SLURM_CPUS_PER_TASK or 24)
#   CFD_ITERS          NinjaFOAM iterations (default: 300)
#   NUM_SHARDS         number of Slurm array tasks for MODE=cfd or MODE=com (default: 1)
#   BENCH_CPU_THREADS  if >0 in MODE=surrogate, also time one CPU pass (default: 24)
#   ENV_NAME           micromamba env with Python + PyTorch + scipy + matplotlib (default: ml)
#SBATCH -J wn_bench
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -c 24
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/wn_bench_%x_%A_%a.out

set -euo pipefail

PROJECT="${PROJECT:?set PROJECT}"
MODE="${MODE:?set MODE to surrogate, com, cfd or report}"
BENCH_DIR="${BENCH_DIR:-$PROJECT/bench_bsb}"
SIF="${SIF:-$PROJECT/containers/windninja.sif}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-24}}"
CFD_ITERS="${CFD_ITERS:-300}"
NUM_SHARDS="${NUM_SHARDS:-1}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
BENCH_CPU_THREADS="${BENCH_CPU_THREADS:-24}"
ENV_NAME="${ENV_NAME:-ml}"

export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/mamba}"
eval "$("$HOME/bin/micromamba" shell hook -s bash)"
micromamba activate "$ENV_NAME"
export PYTHONUNBUFFERED=1

cd "${SLURM_SUBMIT_DIR:-$PWD}"

case "$MODE" in
  surrogate)
    RUN="${RUN:?set RUN for MODE=surrogate, e.g. b2_e300_last}"
    python tools/benchmark_windninja.py run-surrogate \
      --out-dir "$BENCH_DIR" \
      --checkpoint "$PROJECT/checkpoints/$RUN/best.pt" \
      --bench-cpu-threads "$BENCH_CPU_THREADS"
    ;;
  com|cfd)
    [ -f "$SIF" ] || { echo "WindNinja container not found at $SIF (run hpc/setup_windninja.sh)" >&2; exit 1; }
    if ! command -v apptainer >/dev/null 2>&1 && ! command -v singularity >/dev/null 2>&1; then
      [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
      module load apptainer/1.2.5 2>/dev/null || module load apptainer 2>/dev/null || module load singularity 2>/dev/null || true
    fi
    python tools/benchmark_windninja.py run-windninja \
      --out-dir "$BENCH_DIR" \
      --solver "$MODE" \
      --sif "$SIF" \
      --num-threads "$THREADS" \
      --cfd-iters "$CFD_ITERS" \
      --shard "$SHARD" \
      --num-shards "$NUM_SHARDS"
    ;;
  report)
    python tools/benchmark_windninja.py report --out-dir "$BENCH_DIR"
    ;;
  *)
    echo "unknown MODE=$MODE (expected surrogate, com, cfd or report)" >&2
    exit 1
    ;;
esac
