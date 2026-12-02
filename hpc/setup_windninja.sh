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

if [ ! -f "$SIF" ] || [ "${FORCE_PULL:-0}" = "1" ]; then
  if [ -n "${DOCKER_URI:-}" ]; then
    echo "pulling $DOCKER_URI -> $SIF"
    "$RT" pull --force "$SIF" "$DOCKER_URI"
  else
    DEF="$(cd "$(dirname "$0")" && pwd)/windninja.def"
    echo "building $SIF from $DEF using $RT --fakeroot"
    "$RT" build --fakeroot --force "$SIF" "$DEF"
  fi
else
  echo "container already exists: $SIF (set FORCE_PULL=1 to replace)"
fi

echo "verifying WindNinja_cli inside $SIF"
"$RT" exec --cleanenv --no-home "$SIF" WindNinja_cli --version || true

# Some prebuilt Docker images leave custom NinjaFOAM libs/bins (libWindNinja.so, applyInit)
# under /root, which is unreadable without root in Apptainer. If src/ninjafoam is readable
# inside the SIF, compile them once into a sibling foam_user/{lib,bin} directory.
FU="$(dirname "$SIF")/foam_user"
if ! "$RT" exec --cleanenv --no-home "$SIF" bash -c '
  export FOAM_INST_DIR=/opt/src/OpenFOAM
  for b in /opt/openfoam8/etc/bashrc /opt/src/OpenFOAM/OpenFOAM-2.2.0/etc/bashrc /opt/openfoam4/etc/bashrc; do
    [ -f "$b" ] && source "$b" >/dev/null 2>&1 || true
    command -v applyInit >/dev/null 2>&1 && exit 0
  done
  exit 1
'; then
  if "$RT" exec --cleanenv --no-home "$SIF" test -d /opt/src/windninja/src/ninjafoam; then
    echo "compiling NinjaFOAM user library and applyInit into $FU"
    rm -rf "$FU/src"
    mkdir -p "$FU/lib" "$FU/bin" "$FU/src"
    "$RT" exec --cleanenv --no-home -B "$FU:/foam_user" "$SIF" bash -c '
      set -e
      export FOAM_INST_DIR=/opt/src/OpenFOAM
      for b in /opt/openfoam8/etc/bashrc /opt/src/OpenFOAM/OpenFOAM-2.2.0/etc/bashrc /opt/openfoam4/etc/bashrc; do
        if [ -f "$b" ]; then source "$b" >/dev/null 2>&1 || true; break; fi
      done
      export FOAM_USER_LIBBIN=/foam_user/lib
      export FOAM_USER_APPBIN=/foam_user/bin
      export LD_LIBRARY_PATH="/foam_user/lib:${LD_LIBRARY_PATH:-}"
      export PATH="/foam_user/bin:$PATH"
      cp -r /opt/src/windninja/src/ninjafoam/* /foam_user/src/
      cd /foam_user/src && wmake libso
      cd /foam_user/src/utility/applyInit && wmake
    '
    ls -la "$FU/lib" "$FU/bin"
  fi
fi

echo "ready: $SIF"
