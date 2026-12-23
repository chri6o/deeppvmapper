"""Coarse search on the PV-Mapper PC instead of openEO (decision Christoph, 04.12.2026; docs/freiflaechen.md).

Replays the Eurac process `eurac_pv_farm_detection` step by step on free Sentinel-2 L2A COGs (Earth Search, AWS):
SCL dilation mask → weekly mean → linear gap filling over the weeks → temporal median → random forest per pixel (ONNX, the
authors' model) → 3×3 opening. Only the windows of the tile are read (HTTP range requests), nothing is kept but the result.
The result GeoTIFF has the layout of the openEO tiles (band 1 PV 0/1, band 2 ESA WorldCover 2021, NaN where there is no
data), so coarse.py processes both alike.

Trial 04.12.2026 (tile E4840N3280): same plants as openEO, 3.5 min per 20-km tile on the PC, reading the imagery dominates.
The model takes harmonised values (as openEO on CDSE delivers them). The Earth Search COGs are already harmonised although
their metadata still names the −1000 offset of processing baseline ≥ 04.00 (summer blue around 500, not 1500); applying it
breaks the classifier (nothing, or a quarter of all fields, is PV). So the offset is only applied when the blue band of the
scene shows it is still in the data (2nd percentile ≥ 1000).
"""

from __future__ import annotations

import datetime as dt
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

STAC = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-l2a"
BANDS = ["blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16", "swir22"]  # B02 … B8A, B11, B12
MODEL_URL = ("https://github.com/clausmichele/openEO_photovoltaic/raw/main/models/temporal_models/"
             "random_forest_median_depth_15.onnx")
WORLDCOVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_MULTIRANGE="YES",
                GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff", GDAL_HTTP_MAX_RETRY="4",
                GDAL_HTTP_RETRY_DELAY="2", GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20")
# timeouts (19.12.2026): without them a read stalled by a WLAN dropout hung forever and the whole job with it


# -- catalogue ---------------------------------------------------------------------------------------------------------

# Sentinel-2 source (19.12.2026): Microsoft Planetary Computer stores the COGs in Azure West Europe – from the PC in Germany
# the reads run about twice as fast as from Earth Search (AWS Oregon), where the round trips, not the 250-Mbit line, limited
# them to 15 MB/s. Same data; the PC copy keeps the +1000 offset of baseline ≥ 04.00 (Earth Search removed it).
PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_BANDS = {"blue": "B02", "green": "B03", "red": "B04", "rededge1": "B05", "rededge2": "B06", "rededge3": "B07",
            "nir": "B08", "nir08": "B8A", "swir16": "B11", "swir22": "B12", "scl": "SCL"}
SOURCE = {"name": "pc"}


def set_source(cfg: dict):
    SOURCE["name"] = cfg.get("ground_s2_source") or "pc"


def pc_item(it: dict) -> dict:
    """a Planetary Computer item in the Earth Search shape used here: asset names, offset metadata, dedup key"""
    pr = it["properties"]
    base = pr.get("s2:processing_baseline") or "00.00"
    off = [{"scale": 0.0001, "offset": -0.1}] if base >= "04.00" else []
    assets = {k: {"href": it["assets"][v]["href"], "raster:bands": off} for k, v in PC_BANDS.items() if v in it["assets"]}
    parts = it["id"].split("_")                                # S2A_MSIL2A_20260814T100041_R122_T33UXU_20260814T151116
    key = (parts[0], parts[2][:8], parts[4] if len(parts) > 4 else "") if len(parts) >= 6 else (it["id"],)
    return {"id": it["id"], "properties": dict(pr, **{"earthsearch:boa_offset_applied": False}), "assets": assets,
            "_key": key, "_ver": parts[5] if len(parts) >= 6 else ""}


def search(bbox: list, start: str, end: str, max_cloud: float = 85, session=None, source: str | None = None) -> list[dict]:
    """STAC items over bbox (WGS84) in [start, end); per tile and day the newest processing (…_1_L2A beats …_0_L2A)"""
    import requests
    s = session or requests
    pc = (source or SOURCE["name"]) == "pc"
    body = {"collections": ["sentinel-2-l2a" if pc else COLLECTION], "bbox": bbox, "datetime": f"{start}T00:00:00Z/{end}T00:00:00Z",
            "query": {"eo:cloud_cover": {"lte": max_cloud}}, "limit": 200 if not pc else 1000}
    url, items = (PC_STAC if pc else STAC), []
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
    return dedup([pc_item(i) for i in items] if pc else items)


def dedup(items: list[dict]) -> list[dict]:
    best: dict[tuple, dict] = {}
    for it in items:
        if "_key" in it:                                    # Planetary Computer: newest processing time wins
            key, ver = it["_key"], it["_ver"]
            if key not in best or ver > best[key][0]:
                best[key] = (ver, it)
            continue
        parts = it["id"].split("_")                         # S2B_33UXU_20180607_1_L2A
        key = (parts[0], parts[1], parts[2]) if len(parts) >= 5 else (it["id"],)
        ver = int(parts[3]) if len(parts) >= 5 and parts[3].isdigit() else 0
        if key not in best or ver > best[key][0]:
            best[key] = (ver, it)
    return sorted((v[1] for v in best.values()), key=lambda i: i["properties"]["datetime"])


def item_date(it: dict) -> dt.date:
    return dt.date.fromisoformat(it["properties"]["datetime"][:10])


def offset_dn(asset: dict) -> float:
    """offset in DN named in the item's raster:bands (baseline ≥ 04.00: −1000)"""
    rb = (asset.get("raster:bands") or [{}])[0]
    return rb.get("offset", 0) / rb["scale"] if rb.get("scale") else 0.0


def shift_of(blue: np.ndarray, asset: dict) -> float:
    """offset to apply: the named one only if the data still carry it (dark pixels of the blue band ≥ 1000 DN)"""
    off = offset_dn(asset)
    v = blue[blue > 0]
    if not off or v.size < 100:
        return 0.0
    return off if np.percentile(v, 2) >= -off else 0.0


# -- grid and reading --------------------------------------------------------------------------------------------------

def grid(bbox_wgs84: list, res: float = 10) -> dict:
    """north-up grid in the UTM zone of the bbox centre covering the bbox, snapped to `res`"""
    import rasterio
    from pyproj import Transformer
    lon, lat = (bbox_wgs84[0] + bbox_wgs84[2]) / 2, (bbox_wgs84[1] + bbox_wgs84[3]) / 2
    epsg = (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1
    t = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = t.transform([bbox_wgs84[0], bbox_wgs84[2], bbox_wgs84[0], bbox_wgs84[2]],
                         [bbox_wgs84[1], bbox_wgs84[1], bbox_wgs84[3], bbox_wgs84[3]])
    x0, y1 = np.floor(min(xs) / res) * res, np.ceil(max(ys) / res) * res
    w, h = int(np.ceil((max(xs) - x0) / res)), int(np.ceil((y1 - min(ys)) / res))
    return dict(crs=rasterio.crs.CRS.from_epsg(epsg), transform=rasterio.Affine(res, 0, x0, 0, -res, y1), width=w, height=h)


def coarser(g: dict, f: int) -> dict:
    return dict(g, transform=g["transform"] * g["transform"].scale(f, f), width=-(-g["width"] // f), height=-(-g["height"] // f))


def read(href: str, g: dict, nodata=0, resampling=None, overview: int | None = None) -> np.ndarray:
    """one band of a COG on grid g (only the needed blocks are fetched); `overview` reads that overview level instead of the
    full resolution (0 = half resolution)"""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    kw = {} if overview is None else {"overview_level": overview}
    if "sentinel2l2a01.blob.core.windows.net" in href and "?" not in href:          # Planetary Computer: SAS token
        from . import local_s1
        href = f"{href}?{local_s1.token('sentinel-2-l2a')}"
    with rasterio.Env(**GDAL_ENV), rasterio.open(href, **kw) as src, \
            WarpedVRT(src, crs=g["crs"], transform=g["transform"], width=g["width"], height=g["height"],
                      resampling=resampling or Resampling.nearest, nodata=nodata) as v:
        return v.read(1)


def read_retry(href, g, tries: int = 4, **kw):
    for k in range(tries):
        try:
            return read(href, g, **kw)
        except Exception:                                               # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))


def scl_bad(scl: np.ndarray) -> np.ndarray:
    """openEO to_scl_dilation_mask with its defaults, at 20 m: not in [2,4,5,6,7] dilated by a 17-px disc, [3,8,9,10,11]
    (cloud shadow, clouds, cirrus, snow) by a 77-px disc"""
    from scipy import ndimage

    def dil(m, k):
        return ndimage.distance_transform_edt(~m) <= k // 2 if m.any() else m
    return dil(~np.isin(scl, [2, 4, 5, 6, 7]), 17) | dil(np.isin(scl, [3, 8, 9, 10, 11]), 77)


def up2(m: np.ndarray, h: int, w: int) -> np.ndarray:
    return np.repeat(np.repeat(m, 2, 0), 2, 1)[:h, :w]


def interp_nan(a: np.ndarray) -> np.ndarray:
    """linear interpolation along axis 0 between valid values, no extrapolation (openEO array_interpolate_linear)"""
    n = a.shape[0]
    idx = np.arange(n).reshape((n,) + (1,) * (a.ndim - 1))
    ok = ~np.isnan(a)
    prev = np.maximum.accumulate(np.where(ok, idx, -1), axis=0)
    nxt = np.flip(np.minimum.accumulate(np.flip(np.where(ok, idx, n), 0), axis=0), 0)
    fill = (~ok) & (prev >= 0) & (nxt < n)
    pv = np.take_along_axis(a, np.clip(prev, 0, n - 1), 0)
    nv = np.take_along_axis(a, np.clip(nxt, 0, n - 1), 0)
    w = (idx - prev) / np.maximum(nxt - prev, 1)
    return np.where(fill, pv + (nv - pv) * w, a)


def opening(lab: np.ndarray) -> np.ndarray:
    """apply_kernel 3×3 (zero border) ≥ 1 → erosion, then 3×3 > 0 → dilation"""
    from scipy import ndimage
    ero = ndimage.uniform_filter(lab.astype(np.float32), 3, mode="constant") * 9 >= 8.999
    return (ndimage.uniform_filter(ero.astype(np.float32), 3, mode="constant") > 0.001).astype(np.uint8)


def weeks_of(start: str, end: str) -> list[dt.date]:
    s, e = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    w, out = s - dt.timedelta(days=s.weekday()), []
    while w < e:
        out.append(w)
        w += dt.timedelta(days=7)
    return out


# -- model -------------------------------------------------------------------------------------------------------------

_sessions: dict[str, object] = {}


def model_path(cfg: dict) -> str:
    """the Eurac random forest (ONNX), downloaded once into <ground_dir>/models"""
    from . import inventory
    d = os.path.join(os.path.dirname(inventory.workdir(cfg, "x")), "models")
    os.makedirs(d, exist_ok=True)
    url = cfg.get("ground_local_model_url") or MODEL_URL
    p = os.path.join(d, os.path.basename(url))
    if not os.path.exists(p):
        import requests
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        with open(p + ".part", "wb") as f:
            f.write(r.content)
        os.replace(p + ".part", p)
    return p


def predict(med: np.ndarray, path: str, threads: int = 0) -> np.ndarray:
    """(bands, h, w) median → 0/1 per pixel; NaN → −999999 as in the UDF"""
    import onnxruntime as ort
    if path not in _sessions:
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        _sessions[path] = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    s = _sessions[path]
    b, h, w = med.shape
    x = np.nan_to_num(med.reshape(b, -1).T, nan=-999999).astype(np.float32)
    out = [s.run(["output_label"], {s.get_inputs()[0].name: x[i:i + 500_000]})[0] for i in range(0, len(x), 500_000)]
    return np.concatenate(out).reshape(h, w).astype(np.uint8)


# -- WorldCover --------------------------------------------------------------------------------------------------------

def worldcover(g: dict, bbox: list) -> np.ndarray | None:
    """ESA WorldCover 2021 classes on grid g (3° tiles, NaN where none); None if it cannot be read"""
    import math
    out = np.full((g["height"], g["width"]), np.nan, np.float32)
    try:
        for lat in range(math.floor(bbox[1] / 3) * 3, math.floor(bbox[3] / 3) * 3 + 1, 3):
            for lon in range(math.floor(bbox[0] / 3) * 3, math.floor(bbox[2] / 3) * 3 + 1, 3):
                name = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
                a = read_retry(WORLDCOVER.format(name), g)
                out = np.where(a > 0, a.astype(np.float32), out)
    except Exception:                                                   # noqa: BLE001
        return None
    return out


# -- one tile ----------------------------------------------------------------------------------------------------------

def s2_median(g: dict, bbox: list, start: str, end: str, cfg: dict, cancel=None, keep_epv: int = 0) -> tuple[np.ndarray, dict]:
    """the Eurac input: per pixel the temporal median (weekly means, gaps filled) of the 10 bands, NaN without data.
    keep_epv > 0: also EarthPV's composite from the same reads (median of the `keep_epv` least cloudy scenes, SCL 4–7,
    values with the +1000 offset as EarthPV expects) in info['earthpv_komposit'] – no second download (19.12.2026)"""
    T, t0 = {}, time.time()
    g20 = coarser(g, 2)
    H, W = g["height"], g["width"]
    items = search(bbox, start, end, float(cfg.get("ground_local_max_cloud", 85)))
    T["katalog"] = round(time.time() - t0, 1)
    weeks = weeks_of(start, end)
    threads = int(cfg.get("ground_local_threads", 24))

    t0 = time.time()                                    # 1. cloud masks (SCL, 20 m)
    def mask(it):
        scl = read_retry(it["assets"]["scl"]["href"], g20)
        if not (scl > 0).any():
            return None
        bad = scl_bad(scl) | (scl == 0)
        if bad.all():
            return None
        blue = read_retry(it["assets"]["blue"]["href"], g20)
        return bad, shift_of(blue[~bad], it["assets"]["blue"]), np.isin(scl, (4, 5, 6, 7))
    with ThreadPoolExecutor(threads) as ex:
        masks = list(ex.map(mask, items))
    use = [(it, m[0], m[1]) for it, m in zip(items, masks) if m is not None]
    epv_ok = {it["id"]: m[2] for it, m in zip(items, masks) if m is not None}
    epv_ids = [it["id"] for it in sorted((u[0] for u in use), key=lambda i: i["properties"].get("eo:cloud_cover", 100))
               if float(it["properties"].get("eo:cloud_cover", 100)) < 60][:keep_epv]
    epv = {i: np.zeros((len(BANDS), H, W), np.uint16) for i in epv_ids}
    shifted = sum(1 for u in use if u[2])
    if cancel:
        cancel()

    acc = np.zeros((len(weeks), len(BANDS), H, W), np.float32)    # 2. bands, weekly sums
    cnt = np.zeros((len(weeks), H, W), np.uint16)
    lock = threading.Lock()

    def band(task):
        k, b = task
        it, bad20, shift = use[k]
        a = it["assets"][BANDS[b]]
        v = read_retry(a["href"], g).astype(np.float32)
        ok = (v > 0) & ~up2(bad20, H, W)
        if it["id"] in epv:                                                # EarthPV: SCL 4–7, value incl. the +1000 offset
            okp = (v > 0) & up2(epv_ok[it["id"]], H, W)
            epv[it["id"]][b] = np.where(okp, np.clip(np.maximum(v + shift, 0) + 1000, 0, 65535), 0).astype(np.uint16)
        v = np.where(ok, np.maximum(v + shift, 0), 0)                      # model input: harmonised value
        wk = (item_date(it) - weeks[0]).days // 7
        with lock:
            acc[wk, b] += v
            if b == 0:
                cnt[wk] += ok
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(band, [(k, b) for k in range(len(use)) for b in range(len(BANDS))]))
    T["lesen"] = round(time.time() - t0, 1)
    if cancel:
        cancel()

    t0 = time.time()                                    # 3. weekly mean, gap filling, median
    med = np.full((len(BANDS), H, W), np.nan, np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        for b in range(len(BANDS)):
            wk = np.where(cnt > 0, acc[:, b] / np.maximum(cnt, 1), np.nan)
            med[b] = np.nanmedian(interp_nan(wk), axis=0) if len(weeks) else np.nan
    info = {"szenen": len(items), "szenen_genutzt": len(use), "offset_abgezogen": shifted, "sekunden": T}
    if epv:
        import warnings
        st = np.stack(list(epv.values())).astype(np.float32)
        st[st == 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            info["earthpv_komposit"] = np.nan_to_num(np.nanmedian(st, axis=0), nan=0).round().astype(np.uint16)
        del st
    T["median"] = round(time.time() - t0, 1)
    return med, info


def eurac(med: np.ndarray, cfg: dict) -> np.ndarray:
    """Eurac random forest and 3×3 opening → 0/1"""
    return opening(predict(med, model_path(cfg), int(cfg.get("ground_local_onnx_threads", 0))))


def two_of_three(g: dict, bbox: list, start: str, end: str, med: np.ndarray, cfg: dict, cancel=None, comp=None):
    """PV where at least two of Eurac, EarthPV (≥ 0.3) and the own Sentinel-1/-2 model (≥ its threshold) agree.
    Brandenburg and Wielkopolskie 12/2026: as many plants as Eurac with a third of its false alarms; with the building
    exclusion 97–99 % of the final list real."""
    from . import coarse_model, earthpv
    t0 = time.time()
    eu = eurac(med, cfg).astype(bool)
    name = cfg.get("ground_kette_model") or "grob-s1s2-v2-2026-12-05.joblib"
    m = coarse_model.load(name, cfg)
    feat, _, info = coarse_model.stack(g, bbox, start, end, cfg, med, cancel)
    own = opening(np.nan_to_num(coarse_model.predict_proba(m, feat)) >= float(m["threshold"])).astype(bool)
    t1 = time.time()
    if comp is None:
        comp = earthpv.composite(g, bbox, start, end, cfg, cancel)
    pe = earthpv.predict(comp, cfg)
    epv = opening(np.nan_to_num(pe) >= float(cfg.get("ground_earthpv_threshold", earthpv.THRESHOLD))).astype(bool)
    vote = (eu.astype(np.uint8) + own + epv) >= 2
    info.update(eurac_px=int(eu.sum()), eigen_px=int(own.sum()), earthpv_px=int(epv.sum()),
                s1_und_eigen_s=round(t1 - t0), earthpv_s=round(time.time() - t1))
    return vote.astype(np.float32), info


def prepare_tile(bbox: list, start: str, end: str, cfg: dict, cancel=None):
    """the download part of a tile (search, reads, median): runs ahead for the next tile while the models of the current
    one compute (Christoph, 19.12.2026: preload the next images during the evaluation)"""
    g = grid(bbox)
    set_source(cfg)
    model = cfg.get("ground_scan_model") or "eurac"
    med, info = s2_median(g, bbox, start, end, cfg, cancel, keep_epv=12 if model == "kette" else 0)
    return g, med, info


def finish_tile(bbox: list, start: str, end: str, out: str, cfg: dict, prep, cancel=None) -> dict:
    """the model part of a tile → GeoTIFF `out` (band 1 PV, band 2 WorldCover)"""
    import rasterio
    g, med, info = prep
    model = cfg.get("ground_scan_model") or "eurac"
    T = info["sekunden"]
    t0 = time.time()                                    # classifier and clean-up
    if model == "eurac":
        pv = eurac(med, cfg).astype(np.float32)
    elif model == "kette":                              # two of three (18.12.2026, docs/freiflaechen.md)
        pv, extra = two_of_three(g, bbox, start, end, med, cfg, cancel, info.pop("earthpv_komposit", None))
        info.update(extra)
    else:
        from . import coarse_model
        pv, extra = coarse_model.scan(g, bbox, start, end, med, model, cfg, cancel)
        info.update(extra)
    valid = ~np.isnan(med[0]) if model in ("eurac", "kette") else np.isfinite(pv)
    T["modell"] = round(time.time() - t0, 1)

    wc = worldcover(g, bbox) if cfg.get("ground_scan_worldcover", True) else None
    if wc is not None:
        wc[~valid] = np.nan
    pv[~valid] = np.nan
    tmp = out + ".part"
    with rasterio.open(tmp, "w", driver="GTiff", dtype="float32", count=1 if wc is None else 2, compress="deflate",
                       nodata=np.nan, **g) as o:
        o.write(pv, 1)
        if wc is not None:
            o.write(wc, 2)
    os.replace(tmp, out)
    return dict(info, pv_px=int(np.nansum(pv)), gueltig=round(float(valid.mean()), 3), modell=model)


def scan_tile(bbox: list, start: str, end: str, out: str, cfg: dict, log=print, cancel=None) -> dict:
    """the coarse search for one tile, without overlap. `ground_scan_model`: 'eurac' (default), 'kette' or the file name
    of an own model (coarse_model.py, with Sentinel-1)."""
    return finish_tile(bbox, start, end, out, cfg, prepare_tile(bbox, start, end, cfg, cancel), cancel)


def trim_memory() -> None:
    """hand freed heap memory back to the system (glibc): the reader threads leave tile-sized holes in many malloc arenas,
    the resident size grew to 26–28 GB between tiles and the service died 17 times on 22.12.2026"""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def mem_gb() -> tuple[float, float]:
    """(this process's resident memory, memory still available on the machine) in GB, from /proc; (0, inf) elsewhere"""
    rss, avail = 0.0, float("inf")
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 1048576
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) / 1048576
    except OSError:
        pass
    return rss, avail


def run_tiles(job, cfg: dict, todo: list[dict], start: str, end: str, d: str, state: dict, save_state):
    """local counterpart of coarse.run_tiles, restartable (finished tiles are kept). The downloads of the next tile run
    while the models of the current one compute (`ground_scan_prefetch`, default on)."""
    from concurrent.futures import ThreadPoolExecutor
    pending = [t for t in todo if not os.path.exists(os.path.join(d, t["id"] + ".tif"))]
    ahead = bool(cfg.get("ground_scan_prefetch", True))
    # the service died 50 times on 21.12.2026 with 31 GB resident during a scan: the next tile is only read ahead while
    # enough memory is free, otherwise after the current one
    min_free = float(cfg.get("ground_scan_prefetch_min_gb", 14))
    ex = ThreadPoolExecutor(1)
    prep = lambda t: ex.submit(prepare_tile, t["bbox"], start, end, cfg, job.check_cancel)    # noqa: E731
    fut = prep(pending[0]) if pending and ahead else None
    import gc
    t0 = time.time()
    try:
        for i, t in enumerate(pending):
            f = os.path.join(d, t["id"] + ".tif")
            job.check_cancel()
            try:
                p = fut.result() if fut is not None else prepare_tile(t["bbox"], start, end, cfg, job.check_cancel)
            except Exception as e:                                      # noqa: BLE001
                p = e
            fut = None
            if ahead and i + 1 < len(pending):
                gc.collect()
                trim_memory()
                rss, avail = mem_gb()
                if avail >= min_free:
                    fut = prep(pending[i + 1])
                else:
                    job.log(f"Kachel {t['id']}: nur {avail:.0f} GB frei (Dienst {rss:.0f} GB) – nächste Kachel erst danach laden")
            try:
                if isinstance(p, Exception):
                    raise p
                r = finish_tile(t["bbox"], start, end, f, cfg, p, job.check_cancel)
            except Exception as e:                                      # noqa: BLE001
                if type(e).__name__ in ("Cancelled", "JobCancelled") or job._cancel.is_set():
                    raise
                job.log(f"Kachel {t['id']}: {type(e).__name__}: {str(e)[:200]}")
                state.setdefault("failed", []).append(t["id"])
                job.step(fehler=1)
                save_state()
                t0 = time.time()
                continue
            del p
            gc.collect()
            trim_memory()
            rss, avail = mem_gb()
            r["speicher_gb"] = round(rss, 1)
            state.setdefault("seconds", {})[t["id"]] = round(time.time() - t0)
            state.setdefault("done", []).append(t["id"])
            state.setdefault("lokal", {})[t["id"]] = r
            job.step(kacheln=1)
            save_state()
            if len(state["done"]) <= 2 or len(state["done"]) % 10 == 0 or rss > 20:
                s = r["sekunden"]
                job.log(f"Kachel {t['id']}: {r['szenen_genutzt']}/{r['szenen']} Szenen, {r['pv_px']} PV-Pixel, "
                        f"{(time.time() - t0) / 60:.1f} min (lesen {s['lesen']:.0f} s, Median {s['median']:.0f} s, "
                        f"Modell {s['modell']:.0f} s, Dienst {rss:.0f} GB" + (", Bilder der nächsten Kachel parallel)" if ahead else ")"))
            t0 = time.time()
    finally:
        ex.shutdown(wait=True, cancel_futures=True)     # a running read stops at its next cancel check
