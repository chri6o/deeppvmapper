"""EarthPV (Open Energy Transition, github.com/open-energy-transition/earthpv) as a third coarse-search candidate next to
Eurac and the own model (decision Christoph, 16.12.2026: test it in the Brandenburg comparison).

EarthPV's released segmentation model (v28: ResNet-50 + UNet, 224×224 px windows at 10 m, CC BY 4.0 weights) reads a
10-band Sentinel-2 L2A median composite (B02 … B8A, B11, B12) as Planetary-Computer digital numbers / 10 000 – including the
+1000 offset of processing baseline ≥ 04.00. Earth Search serves the bands with that offset already removed (STAC property
`earthsearch:boa_offset_applied`), so it is added back per scene, exactly as EarthPV's own Earth-Search fallback does.
Composite as in EarthPV's `annual_composite`: the 12 least-cloudy scenes (scene cloud < 60 %), SCL 4–7 valid, 20-m bands
bilinear, median.

The model runs in its own Python environment (torch + terratorch + the earthpv package; `ground_earthpv_python`), called as
a subprocess with tools/earthpv_infer.py, so the service's environment stays untouched.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import local_s2

BANDS20 = {"rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22"}
SCL_VALID = (4, 5, 6, 7)
MAX_ITEMS = 12
MAX_CLOUD = 60
THRESHOLD = 0.3                      # EarthPV's production threshold


def composite(g: dict, bbox: list, start: str, end: str, cfg: dict, cancel=None) -> np.ndarray:
    """(10, h, w) uint16 median composite in EarthPV's scale (0 = no data)"""
    from rasterio.enums import Resampling
    items = local_s2.search(bbox, start, end, MAX_CLOUD)
    items = sorted(items, key=lambda i: i["properties"].get("eo:cloud_cover", 100))[: int(cfg.get("ground_earthpv_items", MAX_ITEMS))]
    H, W = g["height"], g["width"]

    def one(it):
        a = it["assets"]
        scl = local_s2.read_retry(a["scl"]["href"], g)
        ok = np.isin(scl, SCL_VALID)
        if not ok.any():
            return None
        add = 1000 if it["properties"].get("earthsearch:boa_offset_applied") else 0
        x = np.full((len(local_s2.BANDS), H, W), np.nan, np.float32)
        for k, b in enumerate(local_s2.BANDS):
            rs = Resampling.bilinear if b in BANDS20 else Resampling.nearest
            v = local_s2.read_retry(a[b]["href"], g, resampling=rs).astype(np.float32)
            x[k] = np.where(ok & (v > 0), v + add, np.nan)
        return x
    stack = []
    with ThreadPoolExecutor(min(len(items), 12) or 1) as ex:
        for x in ex.map(one, items):
            if x is not None:
                stack.append(x)
            if cancel:
                cancel()
    if not stack:
        return np.zeros((len(local_s2.BANDS), H, W), np.uint16)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.stack(stack), axis=0)
    return np.nan_to_num(med, nan=0).round().clip(0, 65535).astype(np.uint16)


def predict(comp: np.ndarray, cfg: dict, timeout_s: int = 1800) -> np.ndarray:
    """PV probability 0–1 per pixel (NaN without data), via the EarthPV environment"""
    py = cfg.get("ground_earthpv_python") or os.path.expanduser("~pvmapper/earthpv/.venv/bin/python")
    ckpt = cfg.get("ground_earthpv_checkpoint") or os.path.expanduser("~pvmapper/earthpv/earthpv_segmentation_v28.ckpt")
    script = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "earthpv_infer.py")
    with tempfile.TemporaryDirectory() as d:
        i, o = os.path.join(d, "in.npy"), os.path.join(d, "out.npy")
        np.save(i, comp)
        env = dict(os.environ)
        if not cfg.get("ground_earthpv_gpu"):         # CPU: 0.1 s per window, about a minute per tile; keeps the GPU free
            env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
        if cfg.get("ground_earthpv_gfx"):              # ROCm: e.g. 11.0.0 for a Radeon RX 7600 (gfx1102) on older wheels
            env["HSA_OVERRIDE_GFX_VERSION"] = str(cfg["ground_earthpv_gfx"])
        r = subprocess.run([py, "-I", os.path.abspath(script), ckpt, i, o], capture_output=True, text=True,
                           timeout=timeout_s, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"EarthPV: {(r.stderr or r.stdout)[-400:]}")
        p = np.load(o).astype(np.float32) / 255
    p[(comp > 0).sum(axis=0) == 0] = np.nan
    return p


def tile_prob(t: dict, start: str, end: str, cfg: dict, cancel=None) -> tuple[np.ndarray, dict]:
    t0 = time.time()
    g = local_s2.grid(t["bbox"])
    comp = composite(g, t["bbox"], start, end, cfg, cancel)
    t1 = time.time()
    p = predict(comp, cfg)
    return p, {"lesen_s": round(t1 - t0), "modell_s": round(time.time() - t1)}
