#!/bin/bash
# Build the WindNinja + NinjaFOAM (OpenFOAM 8) Apptainer image on a Borah compute session
# with internet access (e.g. dev-session; conda-forge's windninja build disables NINJAFOAM).
#
#   PROJECT=/scratch/$USER/windsurrogate_runs/global bash hpc/setup_windninja.sh
#
# Optional environment variables:
#   SIF          output image path (default: $PROJECT/containers/windninja.sif)
#   DOCKER_URI   if set (e.g. docker://user/windninja:tag), pull instead of building windninja.def
set -euo pipefail

PROJECT="${PROJECT:?set PROJECT}"
SIF="${SIF:-$PROJECT/containers/windninja.sif}"
mkdir -p "$(dirname "$SIF")"

if ! command -v apptainer >/dev/null 2>&1 && ! command -v singularity >/dev/null 2>&1; then
  [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
  module load apptainer/1.2.5 2>/dev/null || module load apptainer 2>/dev/null || module load singularity 2>/dev/null || true
fi

if command -v apptainer >/dev/null 2>&1; then
  RT=apptainer
elif command -v singularity >/dev/null 2>&1; then
  RT=singularity
else
  echo "neither apptainer nor singularity found in PATH (try: module load apptainer)" >&2
  exit 1
fi

export APPTAINER_CACHEDIR="${TMPDIR:-/tmp}/apptainer_cache_$USER"
export SINGULARITY_CACHEDIR="$APPTAINER_CACHEDIR"
mkdir -p "$APPTAINER_CACHEDIR"

if [ -n "${DOCKER_URI:-}" ]; then
  echo "pulling $DOCKER_URI -> $SIF"
  "$RT" pull --force "$SIF" "$DOCKER_URI"
else
  DEF="$(cd "$(dirname "$0")" && pwd)/windninja.def"
  echo "building $SIF from $DEF using $RT --fakeroot"
  "$RT" build --fakeroot --force "$SIF" "$DEF"
fi

echo "verifying WindNinja_cli inside $SIF"
"$RT" exec --cleanenv "$SIF" WindNinja_cli --version
echo "ready: $SIF"
