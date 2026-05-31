#!/usr/bin/env python
"""
ksvd_compress.py — K-SVD / learned-dictionary sparse compression of SOGS grids.

Proposed method (Phase 3). We learn an *overcomplete* dictionary directly on the
2D Gaussian attribute grids and represent each grid patch by a sparse
combination of a few dictionary atoms. K-SVD itself is expensive on large
images, so — as specified in the proposal — we approximate it with
scikit-learn's MiniBatchDictionaryLearning (online dictionary learning), which
solves the same sparse-coding objective and scales to large grids.

Per attribute:
  1. Each channel is min-max normalized to [0, 1] (min/max kept as side info).
  2. The grid is split into non-overlapping p x p patches (flattened to p*p
     vectors), padded to a multiple of p.
  3. MiniBatchDictionaryLearning learns `--n_atoms` atoms (overcomplete when
     n_atoms > p*p), and OMP encodes every patch with at most `--sparsity`
     non-zero coefficients.
  4. Patches are reconstructed (codes @ dictionary), de-tiled and de-normalized.

Compressed payload = quantized dictionary (float16) + sparse codes (atom index +
float16 value per non-zero) + per-channel min/max. Compression ratio = raw
float32 grid size / payload size.

Both --n_atoms and --sparsity are command-line arguments so different
compression ratios can be swept (more atoms / higher sparsity -> higher quality,
larger payload).

Examples:
  python ksvd_compress.py --scenes_root data/results_SOGS_ECCV/without_SH \\
         --scene drums --n_atoms 256 --sparsity 4 --out_csv results/ksvd.csv

  # sweep several operating points:
  for s in 1 2 4 8; do
    python ksvd_compress.py --scenes_root data/results_SOGS_ECCV/without_SH \\
           --n_atoms 256 --sparsity $s --out_csv results/ksvd.csv --append
  done
"""

from __future__ import annotations

import argparse
import math
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import MiniBatchDictionaryLearning
from sklearn.exceptions import ConvergenceWarning

# OMP/LARS on overcomplete dictionaries routinely emit "degenerate regressor" /
# "linear dependence" warnings; they are expected here and only add noise.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

import sogs_grids as sg
from render_eval import maybe_render


def parse_args():
    p = argparse.ArgumentParser(description="K-SVD (MiniBatchDictionaryLearning) compression of SOGS grids")
    p.add_argument("--scenes_root", required=True)
    p.add_argument("--scene", action="append", default=None)
    p.add_argument("--out_csv", default="results/ksvd.csv")
    p.add_argument("--src_dirname", default=sg.JXL_DIRNAME)
    # --- core K-SVD knobs (the two requested terminal arguments) ---
    p.add_argument("--n_atoms", type=int, default=256,
                   help="Number of dictionary atoms (overcomplete when > patch_size^2).")
    p.add_argument("--sparsity", type=int, default=4,
                   help="Max non-zero coefficients per patch (OMP sparsity level).")
    # --- secondary knobs ---
    p.add_argument("--patch_size", type=int, default=8, help="Patch side length (default 8).")
    p.add_argument("--max_train_patches", type=int, default=20000,
                   help="Subsample this many patches for dictionary fitting (speed).")
    p.add_argument("--max_iter", type=int, default=20, help="MiniBatch dictionary-learning iterations.")
    p.add_argument("--value_bits", type=int, default=16, help="Bits per stored coefficient value.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--append", action="store_true", help="Append to out_csv instead of overwriting.")
    # GPU-only rendering options
    p.add_argument("--render", action="store_true")
    p.add_argument("--code_dir", default="Self-Organizing-Gaussians")
    p.add_argument("--source_root", default=None)
    return p.parse_args()


def patchify(img2d: np.ndarray, p: int):
    """Split a 2D array into non-overlapping p x p patches. Returns (patches, padded_shape)."""
    h, w = img2d.shape
    ph, pw = math.ceil(h / p) * p, math.ceil(w / p) * p
    padded = np.zeros((ph, pw), dtype=img2d.dtype)
    padded[:h, :w] = img2d
    patches = (padded.reshape(ph // p, p, pw // p, p)
                     .transpose(0, 2, 1, 3)
                     .reshape(-1, p * p))
    return patches, (ph, pw)


def unpatchify(patches: np.ndarray, padded_shape, p: int, orig_shape):
    """Inverse of patchify; crops back to orig_shape."""
    ph, pw = padded_shape
    grid = (patches.reshape(ph // p, pw // p, p, p)
                   .transpose(0, 2, 1, 3)
                   .reshape(ph, pw))
    h, w = orig_shape
    return grid[:h, :w]


def compress_channel(plane: np.ndarray, p: int, n_atoms: int, sparsity: int,
                     max_train: int, max_iter: int, rng: np.random.Generator):
    """K-SVD round-trip on one [0,1]-normalized 2D plane.

    Returns (recon_plane, n_patches, dict_atoms_array, n_nonzero_total)."""
    patches, padded_shape = patchify(plane, p)
    n_patches = patches.shape[0]

    # Fit the dictionary on a (subsampled) set of patches.
    if n_patches > max_train:
        idx = rng.choice(n_patches, size=max_train, replace=False)
        train = patches[idx]
    else:
        train = patches

    dico = MiniBatchDictionaryLearning(
        n_components=n_atoms,
        alpha=1.0,
        max_iter=max_iter,
        batch_size=256,
        transform_algorithm="omp",
        transform_n_nonzero_coefs=sparsity,
        fit_algorithm="cd",
        random_state=int(rng.integers(0, 2**31 - 1)),
    )
    dico.fit(train)
    codes = dico.transform(patches)          # (n_patches, n_atoms), sparse rows
    recon_patches = codes @ dico.components_  # (n_patches, p*p)
    recon = unpatchify(recon_patches, padded_shape, p, plane.shape)
    n_nonzero = int(np.count_nonzero(codes))
    return np.clip(recon, 0.0, 1.0), n_patches, dico.components_, n_nonzero


def estimate_payload_bytes(n_atoms, patch_dim, n_nonzero_total, n_channels, value_bits):
    """Storage model: float16 dictionary (per attribute) + sparse codes + side info."""
    dict_bytes = n_atoms * patch_dim * 2                       # float16 atoms
    index_bits = max(1, math.ceil(math.log2(n_atoms)))         # atom index per nonzero
    code_bytes = n_nonzero_total * (index_bits + value_bits) / 8.0
    side_bytes = n_channels * 8                                # per-channel min/max (float32)
    return int(math.ceil(dict_bytes + code_bytes + side_bytes))


def ksvd_attr(grid: np.ndarray, args, rng):
    """Compress one attribute grid (HxW or HxWxC). Returns (recon_grid, payload_bytes)."""
    g = grid.astype(np.float32)
    squeeze = g.ndim == 2
    if squeeze:
        g = g[:, :, None]
    h, w, c = g.shape
    p = args.patch_size
    patch_dim = p * p

    recon = np.empty_like(g)
    total_nonzero = 0
    for ch in range(c):
        plane = g[:, :, ch]
        lo, hi = float(plane.min()), float(plane.max())
        rngsz = hi - lo if hi > lo else 1.0
        norm = (plane - lo) / rngsz
        r, _, _, nnz = compress_channel(
            norm, p, args.n_atoms, args.sparsity,
            args.max_train_patches, args.max_iter, rng)
        recon[:, :, ch] = r * rngsz + lo
        total_nonzero += nnz

    # One dictionary per attribute (shared across its channels) -> count once.
    payload = estimate_payload_bytes(
        args.n_atoms, patch_dim, total_nonzero, c, args.value_bits)
    if squeeze:
        recon = recon[:, :, 0]
    return recon.astype(np.float32), payload


def run_scene(compressed_dir, args, rng):
    dataset, scene = sg.scene_label(compressed_dir)
    print(f"\n=== K-SVD: {dataset}/{scene} (n_atoms={args.n_atoms}, sparsity={args.sparsity}) ===")
    src = sg.load_scene(compressed_dir)
    raw_bytes = sg.raw_float_bytes(src.grids)
    iter_dir = os.path.dirname(compressed_dir)

    recon = {}
    per_attr = {}
    payload = 0
    for name, grid in src.grids.items():
        r, pbytes = ksvd_attr(grid, args, rng)
        recon[name] = r
        payload += pbytes
        per_attr[name] = sg.grid_psnr_ssim(grid, r)

    g_psnr, g_ssim = sg.aggregate_metrics(per_attr)
    tag = f"ksvd_a{args.n_atoms}_s{args.sparsity}_p{args.patch_size}"
    out_dir = os.path.join(iter_dir, tag)
    sg.write_recompressed_scene(
        src, recon, out_dir, payload,
        method_label=f"K-SVD a{args.n_atoms} s{args.sparsity}",
        extra_meta={"n_atoms": args.n_atoms, "sparsity": args.sparsity,
                    "patch_size": args.patch_size})

    row = {
        "dataset": dataset, "scene": scene, "method": "K-SVD",
        "param": args.sparsity, "param_name": "sparsity",
        "n_atoms": args.n_atoms, "sparsity": args.sparsity, "patch_size": args.patch_size,
        "payload_bytes": payload, "size_mb": payload / 1e6,
        "raw_float_bytes": raw_bytes, "jxl_ref_bytes": src.jxl_size_bytes,
        "compression_ratio": raw_bytes / payload if payload else float("nan"),
        "grid_psnr": g_psnr, "grid_ssim": g_ssim, "out_dir": out_dir,
    }
    for name, (pp, ss) in per_attr.items():
        row[f"psnr{name}"] = pp
        row[f"ssim{name}"] = ss
    r_psnr, r_ssim = maybe_render(out_dir, dataset, scene, args)
    row["render_psnr"] = r_psnr
    row["render_ssim"] = r_ssim

    print(f"  {row['size_mb']:.3f} MB | ratio "
          f"{row['compression_ratio']:.1f}x | grid PSNR {g_psnr:.2f} dB SSIM {g_ssim:.3f}"
          + (f" | render PSNR {r_psnr:.2f}" if r_psnr == r_psnr else ""))
    return row


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    scenes = sg.find_scenes(args.scenes_root, dirname=args.src_dirname)
    if args.scene:
        wanted = set(args.scene)
        scenes = [s for s in scenes if sg.scene_label(s)[1] in wanted]
    if not scenes:
        raise SystemExit(f"No compressed scenes found under {args.scenes_root}")
    print(f"Found {len(scenes)} scene(s).")

    rows = [run_scene(cdir, args, rng) for cdir in scenes]

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    df = pd.DataFrame(rows)
    if args.append and os.path.exists(args.out_csv):
        df.to_csv(args.out_csv, mode="a", header=False, index=False)
    else:
        df.to_csv(args.out_csv, index=False)
    print(f"\nWrote {len(df)} rows to {args.out_csv} (append={args.append})")


if __name__ == "__main__":
    main()
