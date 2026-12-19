"""Sentinel-1 on the PV-Mapper PC: radiometrically terrain-corrected backscatter (gamma0, VV and VH) from Microsoft's
Planetary Computer, collection `sentinel-1-rtc` (2017 to now, S1A/B/C/D, COGs; access with a free anonymous SAS token).

Used by the own coarse-search model (coarse_model.py, decision Christoph 04.12.2026) and – later – by the radar history.
Read at 20 m (first overview of the 10-m COGs: a quarter of the bytes, speckle averaged), resampled bilinearly to the
caller's grid. Values are converted to dB.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import local_s2

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
COLLECTION = "sentinel-1-rtc"
TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/" + COLLECTION
NODATA = -32768.0
FEATURES = ["vv_med", "vh_med", "vv_std", "vh_std", "vv_ctr", "vh_ctr", "vv_vh"]

_toks: dict[str, dict] = {}
_lock = threading.Lock()


def token(collection: str = COLLECTION) -> str:
    """anonymous SAS token of a Planetary Computer collection, renewed 5 minutes before it expires"""
    import requests
    with _lock:
        _tok = _toks.setdefault(collection, {"token": None, "until": 0.0})
        if _tok["token"] is None or time.time() > _tok["until"] - 300:
            js = requests.get(TOKEN_URL.rsplit("/", 1)[0] + "/" + collection, timeout=30).json()
            _tok["token"] = js["token"]
            exp = js.get("msft:expiry", "")
            try:
                import datetime as dt
                _tok["until"] = dt.datetime.fromisoformat(exp.replace("Z", "+00:00")).timestamp()
            except ValueError:
                _tok["until"] = time.time() + 1800
        return _tok["token"]


def search(bbox: list, start: str, end: str, session=None) -> list[dict]:
    import requests
    s = session or requests
    body = {"collections": [COLLECTION], "bbox": bbox, "datetime": f"{start}T00:00:00Z/{end}T00:00:00Z", "limit": 200}
    url, items = STAC, []
    while url:
        for k in range(5):
            try:
                r = s.post(url, json=body, timeout=60)
                r.raise_for_status()
                break
            except Exception:                                           # noqa: BLE001
                if k == 4:
                    raise
                time.sleep(5 * (k + 1))
        js = r.json()
        items += js.get("features", [])
        nxt = [lk for lk in js.get("links", []) if lk.get("rel") == "next"]
        url, body = (nxt[0]["href"], nxt[0].get("body", body)) if nxt else (None, None)
    return sorted(items, key=lambda i: i["properties"]["datetime"])


def read_db(href: str, g: dict) -> np.ndarray:
    """one polarisation on grid g in dB (NaN where no data); the 20-m overview, resampled bilinearly by GDAL"""
    from rasterio.enums import Resampling
    v = local_s2.read_retry(f"{href}?{token()}", g, nodata=NODATA, resampling=Resampling.bilinear,
                            overview=0 if g["transform"].a < 40 else None).astype(np.float32)
    v[(v == NODATA) | ~(v > 0)] = np.nan
    return 10 * np.log10(v)


def nan_mean_filter(a: np.ndarray, size: int) -> np.ndarray:
    from scipy import ndimage
    ok = np.isfinite(a)
    s = ndimage.uniform_filter(np.where(ok, a, 0).astype(np.float32), size, mode="constant")
    n = ndimage.uniform_filter(ok.astype(np.float32), size, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0.05, s / n, np.nan)


def stats(g: dict, bbox: list, start: str, end: str, cfg: dict, cancel=None) -> tuple[np.ndarray, int]:
    """(len(FEATURES), h, w) per-pixel radar features over [start, end) and the number of scenes used:
    median and standard deviation (dB, over time, both orbit directions), contrast to the surroundings (median minus the
    mean within `ground_s1_context_m`), VV−VH"""
    import warnings
    items = search(bbox, start, end)
    H, W = g["height"], g["width"]
    stack = {"vv": [], "vh": []}

    def one(it):
        a = it["assets"]
        if "vv" not in a or "vh" not in a:
            return None
        return read_db(a["vv"]["href"], g), read_db(a["vh"]["href"], g)
    with ThreadPoolExecutor(int(cfg.get("ground_local_threads", 24)) // 2 or 1) as ex:
        for r in ex.map(one, items):
            if r is not None and np.isfinite(r[0]).mean() > 0.01:
                stack["vv"].append(r[0])
                stack["vh"].append(r[1])
            if cancel:
                cancel()
    out = np.full((len(FEATURES), H, W), np.nan, np.float32)
    n = len(stack["vv"])
    if not n:
        return out, 0
    size = max(3, int(float(cfg.get("ground_s1_context_m", 300)) / g["transform"].a) | 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, pol in enumerate(("vv", "vh")):
            st = np.stack(stack[pol])
            med = np.nanmedian(st, axis=0)
            out[k] = med
            out[2 + k] = np.nanstd(st, axis=0)
            out[4 + k] = med - nan_mean_filter(med, size)
            del st
    out[6] = out[0] - out[1]
    return out, n
