#!/usr/bin/env bash
#
# download_scenes.sh — Download SOGS pre-trained, compressed scenes (ECCV 2024 release).
#
# These are the compressed 2D Gaussian grids (per-attribute .jxl files) plus the
# cfg_args / cameras.json needed for decompression and rendering. This download is
# CPU-only and works on any machine. Rendering the decompressed scenes still needs
# a CUDA GPU (see setup_env.sh).
#
# The release publishes two monolithic zips (each bundles all 21 scenes):
#   - Scenes_SOGS_ECCV_without_SH.zip  (~187 MB)  spherical harmonics disabled
#   - Scenes_SOGS_ECCV_with_SH.zip     (~453 MB)  full "Baseline" with SH
#
# Usage:
#   bash download_scenes.sh [dest_dir] [without_SH|with_SH|both]
#
set -euo pipefail

DEST_DIR="${1:-$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/data}"
WHICH="${2:-without_SH}"
BASE="https://github.com/fraunhoferhhi/Self-Organizing-Gaussians/releases/download/eccv-2024-data"

mkdir -p "$DEST_DIR"
cd "$DEST_DIR"

fetch() {
  local zip="$1"
  if [ -f "$zip" ]; then
    echo ">> $zip already present, skipping download."
  else
    echo ">> Downloading $zip ..."
    curl -C - -# -L "$BASE/$zip" -o "$zip"
  fi
  echo ">> Extracting $zip ..."
  python - "$zip" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    z.extractall(".")
print("extracted", sys.argv[1])
PY
}

case "$WHICH" in
  without_SH) fetch "Scenes_SOGS_ECCV_without_SH.zip" ;;
  with_SH)    fetch "Scenes_SOGS_ECCV_with_SH.zip" ;;
  both)       fetch "Scenes_SOGS_ECCV_without_SH.zip"; fetch "Scenes_SOGS_ECCV_with_SH.zip" ;;
  *) echo "Unknown selection '$WHICH' (use without_SH | with_SH | both)" >&2; exit 1 ;;
esac

echo ">> Scenes available under: $DEST_DIR/results_SOGS_ECCV/"
