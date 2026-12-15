#!/bin/bash
# Run wind_surrogator v2 Phase F1 analytical & canonical benchmarks on Borah (-p short).
#
# Examples:
#   PROJECT_V2=/bsuscratch/$USER/windsurrogate/v2 SUITE=sponge_decay,flat,agnesi,schar \
#     PROCS=4 sbatch hpc/v2_benchmarks.slurm
#   PROJECT_V2=/bsuscratch/$USER/windsurrogate/v2 SUITE=hunt_snyder,durran_jump \
#     PROCS=8 sbatch hpc/v2_benchmarks.slurm
#SBATCH -J v2_f1
#SBATCH -p short
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/v2_f1_%j.out

set -euo pipefail

export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/mamba}"
eval "$("$HOME/bin/micromamba" shell hook -s bash)"
micromamba activate foam
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

PROJECT_V2="${PROJECT_V2:-/bsuscratch/$USER/windsurrogate/v2}"
SUITE="${SUITE:-sponge_decay,flat,agnesi,schar}"
PROCS="${PROCS:-4}"
OUT_DIR="${OUT_DIR:-$PROJECT_V2/benchmarks_f1}"
WORK="${TMPDIR:-/tmp}/windsurrogate_v2_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT_DIR" "$WORK" logs

echo "node=$(hostname) suite=$SUITE procs=$PROCS out=$OUT_DIR work=$WORK"
python tools/run_v2_benchmarks.py \
  --suite "$SUITE" \
  --out-dir "$OUT_DIR" \
  --work-dir "$WORK" \
  --procs "$PROCS"

rm -rf "$WORK"
