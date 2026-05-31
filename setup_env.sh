#!/usr/bin/env bash
#
# setup_env.sh — Set up the Self-Organizing-Gaussians (SOGS) environment.
#
# IMPORTANT: this script MUST be run on a machine with an NVIDIA CUDA GPU.
# The SOGS rendering/evaluation pipeline depends on the CUDA differentiable
# rasterizer (submodules/diff-gaussian-rasterization) and simple-knn, both of
# which are compiled with nvcc and only run on NVIDIA hardware. It cannot run on
# an Intel/AMD integrated GPU.
#
# What it does:
#   1. Fetches the git submodules (rasterizer, simple-knn, PLAS, SIBR_viewers).
#   2. Creates the `sogs` conda/micromamba env from environment.yml
#      (Python 3.10 + CUDA 11.8 + PyTorch 2.4 + the pip submodules).
#   3. Sanity-checks that torch.cuda is available.
#
# Usage:
#   bash setup_env.sh [path-to-Self-Organizing-Gaussians]
#
set -euo pipefail

REPO_DIR="${1:-$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/Self-Organizing-Gaussians}"
echo ">> SOGS repo: $REPO_DIR"

if [ ! -f "$REPO_DIR/environment.yml" ]; then
  echo "ERROR: environment.yml not found in $REPO_DIR" >&2
  echo "Clone first:  git clone https://github.com/fraunhoferhhi/Self-Organizing-Gaussians.git --recursive" >&2
  exit 1
fi

cd "$REPO_DIR"

# --- 1. Submodules (the CUDA extensions live here) ---------------------------
echo ">> Fetching submodules (diff-gaussian-rasterization, simple-knn, PLAS, SIBR_viewers)..."
git submodule update --init --recursive

# --- 2. Conda / micromamba env ----------------------------------------------
# Prefer micromamba (recommended by the upstream README); fall back to conda/mamba.
if command -v micromamba >/dev/null 2>&1; then
  MGR=micromamba
elif command -v mamba >/dev/null 2>&1; then
  MGR=mamba
elif command -v conda >/dev/null 2>&1; then
  MGR=conda
else
  echo "ERROR: none of micromamba/mamba/conda found on PATH." >&2
  echo "Install micromamba: https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html" >&2
  exit 1
fi
echo ">> Using package manager: $MGR"

echo ">> Creating the 'sogs' environment from environment.yml (this compiles the CUDA submodules)..."
$MGR env create --file environment.yml --channel-priority flexible -y

# --- 3. Sanity check ---------------------------------------------------------
echo ">> Verifying CUDA + rasterizer import inside the env..."
$MGR run -n sogs python - <<'PY'
import torch
print("torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
import diff_gaussian_rasterization  # noqa: F401
import simple_knn                   # noqa: F401
print("diff_gaussian_rasterization + simple_knn import OK")
PY

echo ">> Done. Activate with:  micromamba activate sogs   (or: conda activate sogs)"
