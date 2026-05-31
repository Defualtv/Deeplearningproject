"""
render_eval.py — optional CUDA rendering hook for the compression experiments.

`maybe_render` reproduces what eval/download_eval.sh does for a single scene:
decompress the (re-compressed) scene to .ply, render the test views with the
official CUDA rasterizer, and compute rendered PSNR/SSIM with the repo's
metrics.py. It only runs when --render is passed; otherwise it returns
(NaN, NaN) so the rest of the pipeline runs fine on a CPU-only machine.

This module imports nothing CUDA at import time, so it is safe to import
anywhere; the GPU work happens in subprocesses against the SOGS repo.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

NAN = float("nan")


def _run(cmd, code_dir):
    env = dict(os.environ)
    env["PYTHONPATH"] = code_dir + os.pathsep + env.get("PYTHONPATH", "")
    print("    $", " ".join(cmd))
    subprocess.run(cmd, cwd=code_dir, env=env, check=True)


def _read_metrics(model_path):
    """Read PSNR/SSIM from <model_path>/results.json (written by metrics.py)."""
    results_path = os.path.join(model_path, "results.json")
    with open(results_path) as fh:
        data = json.load(fh)
    # data: {scene_dir: {method: {"SSIM":..,"PSNR":..,"LPIPS":..}}}
    scene_block = next(iter(data.values()))
    method_block = next(iter(scene_block.values()))
    return float(method_block["PSNR"]), float(method_block["SSIM"])


def maybe_render(out_dir, dataset, scene, args):
    """Return (render_psnr, render_ssim) or (NaN, NaN) if rendering is disabled/failed."""
    if not getattr(args, "render", False):
        return NAN, NAN

    code_dir = os.path.abspath(args.code_dir)
    if args.source_root is None:
        print("    [render] --source_root not set; skipping rendered eval.")
        return NAN, NAN
    source_path = os.path.join(args.source_root, scene)
    if not os.path.isdir(source_path):
        print(f"    [render] source dataset not found: {source_path}; skipping.")
        return NAN, NAN

    out_dir = os.path.abspath(out_dir)
    model_path = os.path.join(out_dir, "decompressed_model")
    py = sys.executable
    try:
        _run([py, os.path.join(code_dir, "compression", "decompress.py"),
              "--compressed_model_path", out_dir], code_dir)
        _run([py, os.path.join(code_dir, "render.py"),
              "--source_path", source_path,
              "--model_path", model_path,
              "--skip_train", "--eval",
              "--data_device", "cuda",
              "--disable_xyz_log_activation"], code_dir)
        _run([py, os.path.join(code_dir, "metrics.py"),
              "--model_paths", model_path], code_dir)
        return _read_metrics(model_path)
    except (subprocess.CalledProcessError, FileNotFoundError, KeyError, StopIteration) as e:
        print(f"    [render] failed for {dataset}/{scene}: {e}")
        return NAN, NAN
