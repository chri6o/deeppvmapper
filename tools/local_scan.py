"""Trial: reproduce the Eurac openEO PV-farm coarse search locally on one reference tile.

Reads Sentinel-2 L2A COGs from Earth Search (AWS, no credits), replays the UDP steps
(SCL dilation mask, weekly mean, linear gap filling, temporal median, ONNX RF, 3x3 opening)
on the exact grid of an openEO result GeoTIFF and compares both. Prints timings per step.

usage: python local_scan.py REF START END MODEL.onnx OUT.tif [STRIPS]
REF is an openEO result GeoTIFF or "utm33:minx,miny,maxx,maxy" (grid only, no comparison).
STRIPS > 1 processes the tile in horizontal strips (with an 800 m overlap for the SCL dilation) to save memory.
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
import rasterio.crs
import rasterio.transform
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


def grid(ref):
    if ref.startswith("utm33:"):
        x0, y0, x1, y1 = (float(v) for v in ref[6:].split(","))
        x0, y1 = x0 // 10 * 10, -(-y1 // 10) * 10
        w, h = int(-(-(x1 - x0) // 10)), int(-(-(y1 - y0) // 10))
        return dict(crs=rasterio.crs.CRS.from_epsg(32633), transform=rasterio.Affine(10, 0, x0, 0, -10, y1),
                    width=w, height=h), None
    with rasterio.open(ref) as r:
        return dict(crs=r.crs, transform=r.transform, width=r.width, height=r.height), r.read(1)


def main(ref, start, end, model, out, strips="1"):
    full, ref_pv = grid(ref)
    strips, pad = int(strips), 80
    FH = full["height"]
    lab = np.zeros((FH, full["width"]), np.uint8)
    valid = np.zeros((FH, full["width"]), bool)
    items = None
    for k in range(strips):
        r0, r1 = FH * k // strips, FH * (k + 1) // strips
        a0, a1 = max(r0 - pad, 0), min(r1 + pad, FH)
        prof = dict(full, height=a1 - a0, transform=full["transform"] * full["transform"].translation(0, a0))
        l, v, items = strip(prof, start, end, model, items)
        lab[r0:r1], valid[r0:r1] = l[r0 - a0:r1 - a0], v[r0 - a0:r1 - a0]
        print(f"strip {k + 1}/{strips} done", flush=True)
    finish(full, lab, valid, ref_pv, out, len(items))


def strip(prof, start, end, model, items):
    bbox = list(transform_bounds(prof["crs"], "EPSG:4326", *rasterio.transform.array_bounds(prof["height"], prof["width"], prof["transform"])))
    prof20 = dict(prof, transform=prof["transform"] * prof["transform"].scale(2, 2),
                  width=(prof["width"] + 1) // 2, height=(prof["height"] + 1) // 2)
    if items is None:
        t0 = time.time()
        items = search(bbox, start, end)
        tick("stac", t0)
        print(len(items), "scenes", sorted({i["id"].split("_")[1] for i in items}))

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
            off = 0 if os.environ.get("LS_RAW_DN") else off                                 # keep the +1000 offset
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
    return lab, ~np.isnan(med[0]), items


def finish(prof, lab, valid, ref_pv, out, n_items):
    t0 = time.time()
    ero = ndimage.uniform_filter(lab.astype(np.float32), 3, mode="constant") * 9 >= 8.999
    pv = (ndimage.uniform_filter(ero.astype(np.float32), 3, mode="constant") > 0).astype(np.uint8)
    tick("kernel", t0)

    with rasterio.open(out, "w", driver="GTiff", dtype="uint8", count=2, compress="deflate", **prof) as o:
        o.write(pv, 1)
        o.write(lab, 2)

    res = dict(pixels_local=int(pv.sum()), valid_median=round(float(valid.mean()), 3), timings_s=T, scenes=n_items,
               px=int(pv.size))
    if ref_pv is None:
        print(json.dumps(res, indent=1))
        return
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
    res.update(pixels_openeo=int(b.sum()), iou=round(inter / max(union, 1), 3),
               areas_local=ca, areas_local_also_openeo=ha, areas_openeo=cb, areas_openeo_also_local=hb,
               raw_label_agree=round(float((lab == 1)[b].mean()), 3) if b.any() else None)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:7])
