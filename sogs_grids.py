"""
sogs_grids.py — shared utilities for the SOGS grid-compression experiments.

The Self-Organizing-Gaussians (SOGS) method maps the unstructured set of 3D
Gaussians onto square 2D "attribute grids" (one image per attribute), so that
the scene can be stored with image codecs. A pre-trained, compressed scene on
disk looks like:

    <scene>/compression/iteration_30000/jxl_quant/
        _xyz.jxl  _features_dc.jxl  _scaling.jxl  _rotation.jxl  _opacity.jxl
        compression_info.csv          # per-attribute min / max / file
        compression_config.yml        # codec + normalize/quantize per attribute

This module reads those grids back into float numpy arrays (CUDA-free, via
imagecodecs), and writes *re-compressed* scenes in a form the upstream repo can
decompress and render. Because the repo only ships jpeg-xl / png / exr / npz
codecs (no plain JPEG, no dictionary codec), we decouple two things:

  * the actual compressed *payload* (real JPEG bytes / learned dictionary+codes)
    — this is what the compression ratio is measured from; and
  * a lossless *carrier* (.npz) holding the reconstructed grid, plus a rewritten
    compression_config.yml using the `npz` codec, so that the repo's
    decompress.py + render.py reproduce exactly the reconstructed Gaussians on a
    CUDA box for the rendered PSNR/SSIM.

This keeps the reported size honest (= payload) while still feeding the real
renderer the reconstructed signal.
"""

from __future__ import annotations

import io
import os
import shutil
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from skimage.metrics import structural_similarity

# Attribute channel counts for the without-SH scenes (max_sh_degree = 0).
# _features_rest is absent without SH; included for completeness if SH is on.
ATTR_ORDER = ["_xyz", "_features_dc", "_scaling", "_rotation", "_opacity"]

JXL_DIRNAME = "jxl_quant"  # upstream dir name for the without-SH release


@dataclass
class SceneGrids:
    """A loaded SOGS compressed scene, as float grids in *stored* space."""
    scene_dir: str                      # .../<scene>
    compressed_dir: str                 # .../<scene>/compression/iteration_30000/jxl_quant
    grids: dict[str, np.ndarray]        # attr -> HxW[xC] float32 grid
    info: pd.DataFrame                  # index=attr, cols: min,max,file
    config: dict                        # parsed compression_config.yml
    jxl_size_bytes: int                 # size of the original .jxl payload (reference)
    attr_files: dict[str, str] = field(default_factory=dict)

    @property
    def attrs(self) -> list[str]:
        return [a["name"] for a in self.config["attributes"]]


def load_scene(compressed_dir: str) -> SceneGrids:
    """Load a pre-trained compressed scene's grids from its jxl_quant directory."""
    import imagecodecs

    info = pd.read_csv(os.path.join(compressed_dir, "compression_info.csv"), index_col=0)
    with open(os.path.join(compressed_dir, "compression_config.yml")) as fh:
        config = yaml.safe_load(fh)

    grids: dict[str, np.ndarray] = {}
    attr_files: dict[str, str] = {}
    jxl_size = 0
    for attr in config["attributes"]:
        name = attr["name"]
        fname = info.loc[name, "file"]
        path = os.path.join(compressed_dir, fname)
        grids[name] = imagecodecs.imread(path).astype(np.float32)
        attr_files[name] = fname
        jxl_size += os.path.getsize(path)

    scene_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.normpath(compressed_dir))))
    return SceneGrids(
        scene_dir=scene_dir,
        compressed_dir=compressed_dir,
        grids=grids,
        info=info,
        config=config,
        jxl_size_bytes=jxl_size,
        attr_files=attr_files,
    )


def raw_float_bytes(grids: dict[str, np.ndarray]) -> int:
    """Uncompressed size if grids were stored as raw float32 (compression baseline)."""
    return int(sum(g.astype(np.float32).nbytes for g in grids.values()))


# --------------------------------------------------------------------------- #
# Quality metrics (computed in a per-attribute [0,1]-normalized space so that
# attributes on different scales contribute comparably).
# --------------------------------------------------------------------------- #
def _to_unit(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    rng = hi - lo
    if rng == 0:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr.astype(np.float64) - lo) / rng


def grid_psnr_ssim(orig: np.ndarray, recon: np.ndarray) -> tuple[float, float]:
    """PSNR (dB) and SSIM between two grids, normalized to [0,1] over `orig`'s range."""
    lo, hi = float(orig.min()), float(orig.max())
    o = _to_unit(orig, lo, hi)
    r = _to_unit(recon, lo, hi)
    mse = float(np.mean((o - r) ** 2))
    psnr = float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)
    # SSIM channel-wise (skimage handles 2D; for multi-channel use channel_axis)
    if o.ndim == 2:
        ssim = float(structural_similarity(o, r, data_range=1.0))
    else:
        ssim = float(structural_similarity(o, r, data_range=1.0, channel_axis=-1))
    return psnr, ssim


def aggregate_metrics(per_attr: dict[str, tuple[float, float]]) -> tuple[float, float]:
    """Mean PSNR / SSIM across attributes (infinite PSNR clipped to 100 dB)."""
    psnrs = [min(p, 100.0) for p, _ in per_attr.values()]
    ssims = [s for _, s in per_attr.values()]
    return float(np.mean(psnrs)), float(np.mean(ssims))


# --------------------------------------------------------------------------- #
# Standard JPEG round-trip on a single grid (per-channel 8-bit grayscale JPEG).
# JPEG supports only 1/3 8-bit channels, while SOGS grids have 1/3/4/45 float
# channels, so we encode each channel independently as an 8-bit grayscale JPEG.
# --------------------------------------------------------------------------- #
def jpeg_roundtrip(grid: np.ndarray, quality: int) -> tuple[np.ndarray, int]:
    """Return (reconstructed_grid_float32, payload_bytes) for a JPEG round-trip.

    Each channel is min-max scaled to [0,255] uint8, JPEG-encoded at `quality`,
    decoded, and rescaled back. The per-channel (min,max) floats are counted as
    side information in the payload size (8 bytes/channel)."""
    g = grid.astype(np.float32)
    if g.ndim == 2:
        g = g[:, :, None]
    h, w, c = g.shape
    recon = np.empty_like(g)
    payload = 0
    for ch in range(c):
        plane = g[:, :, ch]
        lo, hi = float(plane.min()), float(plane.max())
        rng = hi - lo if hi > lo else 1.0
        q8 = np.clip(np.round((plane - lo) / rng * 255.0), 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(q8, mode="L").save(buf, format="JPEG", quality=int(quality))
        payload += buf.getbuffer().nbytes
        payload += 8  # store lo,hi as float32 side info for dequantization
        dec = np.asarray(Image.open(io.BytesIO(buf.getvalue())), dtype=np.float32)
        recon[:, :, ch] = dec / 255.0 * rng + lo
    if grid.ndim == 2:
        recon = recon[:, :, 0]
    return recon.astype(np.float32), payload


# --------------------------------------------------------------------------- #
# Write a re-compressed scene the upstream repo can decompress + render.
# We store the reconstructed grids as lossless .npz carriers and rewrite the
# compression_config.yml to use the `npz` codec (keeping each attribute's
# normalize flag + min/max so decompression reproduces the same values).
# --------------------------------------------------------------------------- #
def write_recompressed_scene(
    src: SceneGrids,
    recon_grids: dict[str, np.ndarray],
    out_dir: str,
    payload_bytes: int,
    method_label: str,
    extra_meta: dict | None = None,
) -> None:
    """Write reconstructed grids + repo-compatible metadata into `out_dir`.

    `out_dir` should be a sibling of the original jxl_quant directory (i.e.
    <scene>/compression/iteration_30000/<setting>) so that the repo's
    decompress.py finds cfg_args / cameras.json three levels up.
    """
    os.makedirs(out_dir, exist_ok=True)

    new_files: dict[str, str] = {}
    for attr in src.config["attributes"]:
        name = attr["name"]
        fname = f"{name}.npz"
        np.savez_compressed(os.path.join(out_dir, fname), recon_grids[name].astype(np.float32))
        new_files[name] = fname

    # compression_info.csv: keep original min/max (same normalize space), new file names
    info_out = src.info.copy()
    for name, fname in new_files.items():
        info_out.loc[name, "file"] = fname
    info_out.to_csv(os.path.join(out_dir, "compression_info.csv"))

    # compression_config.yml: switch codec to npz, keep normalize flags, drop
    # quantize/params (decompression ignores quantize; npz needs no params).
    new_cfg = {
        k: v for k, v in src.config.items() if k != "attributes"
    }
    new_attrs = []
    for attr in src.config["attributes"]:
        new_attrs.append({
            "name": attr["name"],
            "method": "npz",
            "normalize": bool(attr.get("normalize", False)),
            "contract": bool(attr.get("contract", False)),
        })
    new_cfg["attributes"] = new_attrs
    new_cfg["name"] = os.path.basename(out_dir)
    with open(os.path.join(out_dir, "compression_config.yml"), "w") as fh:
        yaml.dump(new_cfg, fh)

    # Record the *real* payload size + provenance for honest ratio reporting.
    meta = {
        "method": method_label,
        "payload_bytes": int(payload_bytes),
        "carrier": "npz (lossless, for rendering only — not counted in ratio)",
    }
    if extra_meta:
        meta.update(extra_meta)
    with open(os.path.join(out_dir, "payload_meta.yml"), "w") as fh:
        yaml.dump(meta, fh)


def find_scenes(root: str, dirname: str = JXL_DIRNAME) -> list[str]:
    """Find all compressed-scene directories (…/<setting>) named `dirname` under root."""
    found = []
    for dirpath, dirnames, _ in os.walk(root):
        if os.path.basename(dirpath) == dirname and "iteration_" in dirpath:
            found.append(dirpath)
    return sorted(found)


def scene_label(compressed_dir: str) -> tuple[str, str]:
    """Return (dataset, scene) names inferred from the path layout."""
    # .../<dataset>/<scene>/compression/iteration_XXXXX/<setting>
    parts = os.path.normpath(compressed_dir).split(os.sep)
    try:
        i = parts.index("compression")
        return parts[i - 2], parts[i - 1]
    except (ValueError, IndexError):
        return "unknown", os.path.basename(os.path.dirname(compressed_dir))
