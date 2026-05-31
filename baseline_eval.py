#!/usr/bin/env python
"""
baseline_eval.py — JPEG compression baseline for SOGS Gaussian grids.

Pipeline (Phase 2 of the project):
  1. Load a pre-trained, compressed SOGS scene's 2D attribute grids.
  2. Apply standard JPEG compression to the grids at varying quality levels.
  3. Reconstruct the grids and write a repo-compatible scene directory so the
     reconstruction can be rendered with the official SOGS pipeline.
  4. Record the compression ratio, PSNR and SSIM to a CSV file.

Two evaluation modes for PSNR/SSIM:
  * grid-domain (always available, CPU-only): error between the original and the
    JPEG-reconstructed 2D grids — a fast proxy for fidelity.
  * rendered (requires a CUDA GPU + the source dataset, --render): runs the
    repo's decompress.py / render.py / metrics.py to measure PSNR/SSIM on the
    rendered test views, exactly like eval/download_eval.sh.

Compression ratio = raw float32 grid size / JPEG payload size.

Examples:
  # CPU, grid-domain proxy on every downloaded scene:
  python baseline_eval.py --scenes_root data/results_SOGS_ECCV/without_SH \\
         --qualities 10 30 50 70 90 --out_csv results/jpeg.csv

  # On a CUDA cluster, also render the real test views:
  python baseline_eval.py --scenes_root data/results_SOGS_ECCV/without_SH \\
         --qualities 10 30 50 70 90 --out_csv results/jpeg.csv \\
         --render --code_dir Self-Organizing-Gaussians \\
         --source_root /data/datasets
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

import sogs_grids as sg
from render_eval import maybe_render  # GPU-only helper, imported lazily-safe


def parse_args():
    p = argparse.ArgumentParser(description="JPEG baseline for SOGS grids")
    p.add_argument("--scenes_root", required=True,
                   help="Root holding compressed scenes (…/<dataset>/<scene>/compression/...)")
    p.add_argument("--scene", action="append", default=None,
                   help="Restrict to scene name(s) (e.g. --scene drums --scene chair). Default: all.")
    p.add_argument("--qualities", type=int, nargs="+", default=[10, 30, 50, 70, 90],
                   help="JPEG quality levels to sweep (1-95 effective).")
    p.add_argument("--out_csv", default="results/jpeg.csv")
    p.add_argument("--src_dirname", default=sg.JXL_DIRNAME,
                   help="Name of the source compressed dir to read (default: jxl_quant).")
    # GPU-only rendering options
    p.add_argument("--render", action="store_true",
                   help="Also render test views and compute rendered PSNR/SSIM (needs CUDA).")
    p.add_argument("--code_dir", default="Self-Organizing-Gaussians",
                   help="Path to the SOGS repo (for decompress/render/metrics).")
    p.add_argument("--source_root", default=None,
                   help="Root of the original datasets; <source_root>/<scene> must exist for rendering.")
    return p.parse_args()


def run_scene(compressed_dir, qualities, args):
    dataset, scene = sg.scene_label(compressed_dir)
    print(f"\n=== JPEG baseline: {dataset}/{scene} ===")
    src = sg.load_scene(compressed_dir)
    raw_bytes = sg.raw_float_bytes(src.grids)
    iter_dir = os.path.dirname(compressed_dir)  # .../iteration_30000

    rows = []
    for q in qualities:
        recon = {}
        per_attr = {}
        payload = 0
        for name, grid in src.grids.items():
            r, pbytes = sg.jpeg_roundtrip(grid, q)
            recon[name] = r
            payload += pbytes
            per_attr[name] = sg.grid_psnr_ssim(grid, r)

        g_psnr, g_ssim = sg.aggregate_metrics(per_attr)
        out_dir = os.path.join(iter_dir, f"jpeg_q{q}")
        sg.write_recompressed_scene(src, recon, out_dir, payload, method_label=f"JPEG q{q}")

        row = {
            "dataset": dataset, "scene": scene, "method": "JPEG",
            "param": q, "param_name": "quality",
            "payload_bytes": payload, "size_mb": payload / 1e6,
            "raw_float_bytes": raw_bytes,
            "jxl_ref_bytes": src.jxl_size_bytes,
            "compression_ratio": raw_bytes / payload if payload else float("nan"),
            "grid_psnr": g_psnr, "grid_ssim": g_ssim,
            "out_dir": out_dir,
        }
        # per-attribute grid metrics (useful detail)
        for name, (pp, ss) in per_attr.items():
            row[f"psnr{name}"] = pp
            row[f"ssim{name}"] = ss

        r_psnr, r_ssim = maybe_render(out_dir, dataset, scene, args)
        row["render_psnr"] = r_psnr
        row["render_ssim"] = r_ssim

        print(f"  q={q:>3} | {row['size_mb']:.3f} MB | ratio {row['compression_ratio']:.1f}x "
              f"| grid PSNR {g_psnr:.2f} dB SSIM {g_ssim:.3f}"
              + (f" | render PSNR {r_psnr:.2f}" if r_psnr == r_psnr else ""))
        rows.append(row)
    return rows


def main():
    args = parse_args()
    scenes = sg.find_scenes(args.scenes_root, dirname=args.src_dirname)
    if args.scene:
        wanted = set(args.scene)
        scenes = [s for s in scenes if sg.scene_label(s)[1] in wanted]
    if not scenes:
        raise SystemExit(f"No compressed scenes found under {args.scenes_root}")
    print(f"Found {len(scenes)} scene(s).")

    all_rows = []
    for cdir in scenes:
        all_rows.extend(run_scene(cdir, args.qualities, args))

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(args.out_csv, index=False)
    print(f"\nWrote {len(df)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
