#!/bin/bash
# Wind maps of a trained model over the demo sites of tools/demo_sites.py (README figures).
# Fetch the terrain first on the login node (compute nodes have no internet access):
#
#   python tools/demo_sites.py --config config/global.yaml fetch --out-dir $PROJECT/demo
#   mkdir -p logs
#   PROJECT=/path/to/global RUN=b2_e300_last sbatch -p gpu hpc/demo_sites.slurm
#
# Writes the figures to docs/examples/ of this checkout and the predictions to $PROJECT/demo.
#
# Settings (environment variables):
#   PROJECT    project folder (contains checkpoints/ and demo/)
#   RUN        checkpoint folder, e.g. b2_e300_last (its best.pt is used)
#   SITES      default: all sites of tools/demo_sites.py
#   ENV_NAME   micromamba env with PyTorch (default ml)
#SBATCH -J winddemo
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH -t 00:30:00
#SBATCH -o logs/winddemo_%j.out

set -euo pipefail

PROJECT="${PROJECT:?set PROJECT}"
RUN="${RUN:?set RUN, e.g. b2_e300_last}"
ENV_NAME="${ENV_NAME:-ml}"

export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/mamba}"
eval "$("$HOME/bin/micromamba" shell hook -s bash)"
micromamba activate "$ENV_NAME"
export PYTHONUNBUFFERED=1

cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck disable=SC2086  # SITES is split on purpose
python tools/demo_sites.py predict --out-dir "$PROJECT/demo" --sites ${SITES:-} \
  --checkpoint "$PROJECT/checkpoints/$RUN/best.pt" --figures docs/examples
