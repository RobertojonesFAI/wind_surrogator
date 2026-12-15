#!/bin/bash
# Phase F0 read-only probe of the OpenFOAM v2412 `foam` environment on a Borah compute node.
# Usage: sbatch -p short -c 4 -t 00:05:00 -o logs/v2_probe_%j.out hpc/v2_probe.sh
set -euo pipefail

export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/mamba}"
eval "$("$HOME/bin/micromamba" shell hook -s bash)"
micromamba activate foam

echo "=== Host & OpenFOAM version ==="
hostname
echo "WM_PROJECT_VERSION=${WM_PROJECT_VERSION:-unset}"
echo "FOAM_LIBBIN=${FOAM_LIBBIN:-unset}"
echo "FOAM_SRC=${FOAM_SRC:-unset}"

echo "=== Required v2 binaries ==="
for b in buoyantBoussinesqSimpleFoam buoyantBoussinesqPimpleFoam blockMesh checkMesh decomposePar reconstructPar mpirun wmake g++; do
  printf "%-32s %s\n" "$b" "$(command -v "$b" || echo MISSING)"
done

echo "=== atmBuoyancyTurbSource & fvOptions symbols ==="
strings "$FOAM_LIBBIN/libatmosphericModels.so" | grep -m 6 atmBuoyancyTurbSource || true
strings "$FOAM_LIBBIN/libfvOptions.so" | grep -m 10 -E "Damping|CodedSource" || true

echo "=== OpenFOAM headers check (for codedSource) ==="
ls -d "${FOAM_SRC:-/nonexistent}/finiteVolume" 2>&1 || true
