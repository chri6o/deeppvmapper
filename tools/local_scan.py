"""Trial: reproduce the Eurac openEO PV-farm coarse search locally on one reference tile.

Reads Sentinel-2 L2A COGs from Earth Search (AWS, no credits), replays the UDP steps
(SCL dilation mask, weekly mean, linear gap filling, temporal median, ONNX RF, 3x3 opening)
on the exact grid of an openEO result GeoTIFF and compares both. Prints timings per step.

usage: python local_scan.py REF.tif START END MODEL.onnx OUT.tif
"""
import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from scipy import ndimage

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_MULTIRANGE="YES",
                  GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", VSI_CACHE="TRUE")

STAC = "https://earth-search.aws.element84.com/v1/search"
BANDS = ["blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16", "swir22"]  # B02..B12
T = {}


def tick(name, t0):
    T[name] = round(T.get(name, 0) + time.time() - t0, 1)
    print(f"{name}: {T[name]} s", flush=True)


def search(bbox, start, end):
    feats, body = [], {"collections": ["sentinel-2-l2a"], "bbox": bbox, "datetime": f"{start}T00:00:00Z/{end}T00:00:00Z",
                       "query": {"eo:cloud_cover": {"lte": 85}}, "limit": 100}
    url = STAC
    while url:
        r = requests.post(url, json=body, timeout=60).json()
        feats += r["features"]
        nxt = [l for l in r.get("links", []) if l.get("rel") == "next"]
        url, body = (nxt[0]["href"], nxt[0].get("body", body)) if nxt else (None, None)
    return feats


def read(href, prof, resampling=Resampling.nearest):
    with rasterio.open(href) as src, WarpedVRT(src, crs=prof["crs"], transform=prof["transform"], width=prof["width"],
                                               height=prof["height"], resampling=resampling, nodata=0) as v:
        return v.read(1)


def scl_bad(scl):
    """openEO to_scl_dilation_mask defaults at 20 m: not in [2,4,5,6,7] dilated by 17 px, [3,8,9,10,11] by 77 px"""
    def dil(m, k):
        return ndimage.distance_transform_edt(~m) <= k // 2 if m.any() else m
    return dil(~np.isin(scl, [2, 4, 5, 6, 7]), 17) | dil(np.isin(scl, [3, 8, 9, 10, 11]), 77)


def interp_nan(a):
    """linear interpolation along axis 0 between valid values (no extrapolation), like array_interpolate_linear"""
    n = a.shape[0]
    idx = np.arange(n).reshape((n,) + (1,) * (a.ndim - 1))
    ok = ~np.isnan(a)
    prev = np.where(ok, idx, -1)
    prev = np.maximum.accumulate(prev, axis=0)
    nxt = np.where(ok, idx, n)
    nxt = np.flip(np.minimum.accumulate(np.flip(nxt, 0), axis=0), 0)
    fill = (~ok) & (prev >= 0) & (nxt < n)
    pv = np.take_along_axis(a, np.clip(prev, 0, n - 1), 0)
    nv = np.take_along_axis(a, np.clip(nxt, 0, n - 1), 0)
    w = (idx - prev) / np.maximum(nxt - prev, 1)
    return np.where(fill, pv + (nv - pv) * w, a)


def main(ref, start, end, model, out):
    with rasterio.open(ref) as r:
        prof = dict(crs=r.crs, transform=r.transform, width=r.width, height=r.height)
        ref_pv = r.read(1)
        bbox = list(transform_bounds(r.crs, "EPSG:4326", *r.bounds))
    prof20 = dict(prof, transform=prof["transform"] * prof["transform"].scale(2, 2),
                  width=(prof["width"] + 1) // 2, height=(prof["height"] + 1) // 2)
    t0 = time.time()
    items = search(bbox, start, end)
    tick("stac", t0)
    print(len(items), "scenes", sorted({i["properties"]["s2:mgrs_tile"] if "s2:mgrs_tile" in i["properties"] else i["id"].split("_")[1] for i in items}))

    # weekly bins (ISO weeks overlapping the window)
    s, e = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    w0 = s - dt.timedelta(days=s.weekday())
    weeks = []
    while w0 < e:
        weeks.append(w0)
        w0 += dt.timedelta(days=7)
    H, W = prof["height"], prof["width"]
    acc = np.zeros((len(weeks), len(BANDS), H, W), np.float32)
    cnt = np.zeros((len(weeks), H, W), np.uint16)

    def load(it):
        a = it["assets"]
        scl = read(a["scl"]["href"], prof20)
        if not (scl > 0).any():
            return it, None, None
        bad = scl_bad(scl)
        bad = np.kron(bad, np.ones((2, 2), bool))[:H, :W] | np.kron(scl == 0, np.ones((2, 2), bool))[:H, :W]
        if bad.all():
            return it, None, None
        x = np.empty((len(BANDS), H, W), np.float32)
        for k, b in enumerate(BANDS):
            v = read(a[b]["href"], prof).astype(np.float32)
            rb = (a[b].get("raster:bands") or [{}])[0]
            off = rb.get("offset", 0) / rb.get("scale", 1e-4) if rb.get("scale") else 0   # -0.1/1e-4 = -1000 DN
            x[k] = np.where(v > 0, np.maximum(v + off, 0), np.nan)
        x[:, bad] = np.nan
        return it, x, bad

    t0 = time.time()
    nbytes_scenes = 0
    with ThreadPoolExecutor(8) as ex:
        for it, x, bad in ex.map(load, items):
            if x is None:
                continue
            d = dt.datetime.fromisoformat(it["properties"]["datetime"].replace("Z", "+00:00")).date()
            wk = (d - weeks[0]).days // 7
            ok = ~np.isnan(x[0])
            acc[wk] += np.nan_to_num(x)
            cnt[wk] += ok
            nbytes_scenes += 1
    tick("download+mask", t0)
    print(nbytes_scenes, "scenes with valid pixels")

    t0 = time.time()
    with np.errstate(invalid="ignore", divide="ignore"):
        wk = acc / cnt[:, None]
    wk[np.broadcast_to(cnt[:, None] == 0, wk.shape)] = np.nan
    del acc
    med = np.empty((len(BANDS), H, W), np.float32)
    for k in range(len(BANDS)):
        med[k] = np.nanmedian(interp_nan(wk[:, k]), axis=0)
    del wk
    tick("weekly+interp+median", t0)

    t0 = time.time()
    so = ort.SessionOptions()
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    feat = np.nan_to_num(med.reshape(len(BANDS), -1).T, nan=-999999).astype(np.float32)
    lab = np.concatenate([sess.run(["output_label"], {"input": feat[i:i + 500000]})[0]
                          for i in range(0, len(feat), 500000)]).reshape(H, W).astype(np.uint8)
    tick("onnx", t0)

    t0 = time.time()
    ero = ndimage.uniform_filter(lab.astype(np.float32), 3, mode="constant") * 9 >= 8.999
    pv = (ndimage.uniform_filter(ero.astype(np.float32), 3, mode="constant") > 0).astype(np.uint8)
    tick("kernel", t0)

    with rasterio.open(out, "w", driver="GTiff", dtype="uint8", count=2, compress="deflate", **prof) as o:
        o.write(pv, 1)
        o.write(lab, 2)

    # comparison with the openEO result
    a, b = pv == 1, ref_pv == 1
    inter, union = (a & b).sum(), (a | b).sum()
    la, na = ndimage.label(a)
    lb, nb = ndimage.label(b)
    def comps(l, n, other, min_px=20):
        sz = ndimage.sum(np.ones_like(l), l, range(1, n + 1))
        hit = ndimage.maximum(other.astype(np.uint8), l, range(1, n + 1))
        big = sz >= min_px
        return int(big.sum()), int((big & (hit > 0)).sum())
    ca, ha = comps(la, na, b)
    cb, hb = comps(lb, nb, a)
    res = dict(pixels_local=int(a.sum()), pixels_openeo=int(b.sum()), iou=round(inter / max(union, 1), 3),
               areas_local=ca, areas_local_also_openeo=ha, areas_openeo=cb, areas_openeo_also_local=hb,
               raw_label_agree=round(float((lab == 1)[b].mean()), 3) if b.any() else None,
               valid_median=round(float((~np.isnan(med[0])).mean()), 3), timings_s=T, scenes=len(items),
               px=H * W)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:6])
