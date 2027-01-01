"""Sentinel-2 history of known fences on the PV-Mapper PC instead of openEO (decision Christoph, 04.12.2026).

Same result as history.build on openEO: per fence and its ring, per month the median of the bands B02, B03, B04, B08, B11, B12
(SCL classes 0, 1, 3, 8, 9, 10, 11 masked), averaged over the polygon – written as openEO's JSON ({date: [[bands] per
geometry]}), so history.parse_result, features and change_point work unchanged.

Cheaper than reading every scene: per group (fences within `ground_history_local_cell_km`) the bands are read at 20 m (the
first COG overview of the 10-m bands, ample for fence means) and only the `ground_history_local_per_month` clearest scenes of
each month. Measured 04.12.2026 on the PC: about 3–5 min per group, mostly waiting for the reads. Values are
harmonised (Earth Search COGs already are; local_s2.shift_of).
"""

from __future__ import annotations

import json
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import local_s2

BANDS = ["blue", "green", "red", "nir", "swir16", "swir22"]        # B02, B03, B04, B08, B11, B12 (history.BANDS)
BAD_SCL = [0, 1, 3, 8, 9, 10, 11]


def period_of(date: str, period: str = "monat") -> str:
    """'2026-08-14…' → '2026-08' (month) or '2026-07' (first month of the quarter)"""
    if period == "quartal":
        return f"{date[:4]}-{(int(date[5:7]) - 1) // 3 * 3 + 1:02d}"
    return date[:7]


def pick(items: list[dict], per_month: int, period: str = "monat") -> list[dict]:
    """the clearest `per_month` scenes of every month (or quarter)"""
    by: dict[str, list] = {}
    for it in items:
        by.setdefault(period_of(it["properties"]["datetime"], period), []).append(it)
    out = []
    for m in sorted(by):
        out += sorted(by[m], key=lambda i: i["properties"].get("eo:cloud_cover", 100))[:per_month]
    return out


def masks_for(fc: dict, g: dict) -> list[np.ndarray]:
    """one boolean mask per feature on grid g (all_touched for small polygons)"""
    from rasterio.features import rasterize
    from shapely.geometry import shape
    from .. import geo
    out = []
    epsg = f"EPSG:{g['crs'].to_epsg()}"
    for f in fc["features"]:
        p = geo.reproject(shape(f["geometry"]), "EPSG:4326", epsg)
        m = rasterize([(p, 1)], out_shape=(g["height"], g["width"]), transform=g["transform"], fill=0, dtype="uint8")
        if not m.any():
            m = rasterize([(p, 1)], out_shape=(g["height"], g["width"]), transform=g["transform"], fill=0, dtype="uint8",
                          all_touched=True)
        out.append(m.astype(bool))
    return out


def scene(it: dict, g: dict) -> np.ndarray | None:
    """(bands, h, w) harmonised values of one scene on grid g, NaN where masked; None without valid pixels"""
    from rasterio.enums import Resampling
    scl = local_s2.read_retry(it["assets"]["scl"]["href"], g)
    ok = ~np.isin(scl, BAD_SCL)
    if not ok.any():
        return None
    x = np.full((len(BANDS), g["height"], g["width"]), np.nan, np.float32)
    shift = None
    for k, b in enumerate(BANDS):
        a = it["assets"][b]
        res = (a.get("raster:bands") or [{}])[0].get("spatial_resolution") or a.get("gsd") or 10
        ov = 0 if res <= 10 and g["transform"].a >= 20 else None        # 10-m bands: their 20-m overview, a quarter of the bytes
        v = local_s2.read_retry(a["href"], g, resampling=Resampling.average, overview=ov).astype(np.float32)
        if shift is None:
            shift = local_s2.shift_of(v[ok], it["assets"][b])
        x[k] = np.where(ok & (v > 0), np.maximum(v + shift, 0), np.nan)
    return x


def group_series(fc: dict, start: str, end: str, cfg: dict, cancel=None, period: str = "monat", per_period: int | None = None) -> str:
    """openEO-style JSON for the features of fc"""
    from shapely.geometry import shape
    from shapely.ops import unary_union
    b = unary_union([shape(f["geometry"]) for f in fc["features"]]).bounds
    m = 0.001
    bbox = [b[0] - m, b[1] - m, b[2] + m, b[3] + m]
    g = local_s2.grid(bbox, 20)
    masks = masks_for(fc, g)
    items = local_s2.search(bbox, start, end, float(cfg.get("ground_history_local_max_cloud", 60)))
    items = pick(items, per_period or int(cfg.get("ground_history_local_per_month", 4)), period)
    by_month: dict[str, list] = {}
    with ThreadPoolExecutor(int(cfg.get("ground_local_threads", 24))) as ex:
        for it, x in zip(items, ex.map(lambda i: scene(i, g), items)):
            if x is not None:
                by_month.setdefault(period_of(it["properties"]["datetime"], period), []).append(x)
            if cancel:
                cancel()
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                  # all-NaN slices: masked everywhere that month
        for mon in sorted(by_month):
            st = np.stack(by_month[mon])
            med = np.nanmedian(st, axis=0) if len(st) > 1 else st[0]
            row = []
            for mk in masks:
                v = med[:, mk]
                vals = [float(np.nanmean(v[k])) if np.isfinite(v[k]).any() else None for k in range(len(BANDS))]
                row.append(vals if all(a is not None for a in vals) else [None] * len(BANDS))
            out[f"{mon}-01T00:00:00Z"] = row
    return json.dumps(out)


def pick_spread(items: list[dict], n: int, period: str) -> list[dict]:
    """radar has no clouds: `n` scenes per period spread over it (every k-th by date)"""
    by: dict[str, list] = {}
    for it in items:
        by.setdefault(period_of(it["properties"]["datetime"], period), []).append(it)
    out = []
    for m in sorted(by):
        lst = sorted(by[m], key=lambda i: i["properties"]["datetime"])
        k = max(1, len(lst) // n)
        out += lst[::k][:n]
    return out


def group_series_s1(fc: dict, start: str, end: str, cfg: dict, cancel=None, period: str = "quartal",
                    per_period: int | None = None) -> str:
    """Sentinel-1 (Planetary Computer, RTC) per period: median of the scenes in dB, mean over each mask → {date: [[vv, vh], …]}
    (Christoph, 20.12.2026: radar back into the retrospective; sees through clouds and in winter, module fields ~3 dB lower in VV)"""
    from shapely.geometry import shape
    from shapely.ops import unary_union
    from . import local_s1
    b = unary_union([shape(f["geometry"]) for f in fc["features"]]).bounds
    m = 0.001
    bbox = [b[0] - m, b[1] - m, b[2] + m, b[3] + m]
    g = local_s2.grid(bbox, 20)
    masks = masks_for(fc, g)
    items = pick_spread(local_s1.search(bbox, start, end), int(per_period or cfg.get("ground_history_s1_per_quarter", 6)), period)

    def read(it):
        try:
            a = it["assets"]
            return np.stack([local_s1.read_db(a["vv"]["href"], g), local_s1.read_db(a["vh"]["href"], g)])
        except Exception:                                               # noqa: BLE001 – one scene less
            return None
    by: dict[str, list] = {}
    with ThreadPoolExecutor(int(cfg.get("ground_local_threads", 24))) as ex:
        for it, x in zip(items, ex.map(read, items)):
            if x is not None and np.isfinite(x).any():
                by.setdefault(period_of(it["properties"]["datetime"], period), []).append(x)
            if cancel:
                cancel()
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for mon in sorted(by):
            med = np.nanmedian(np.stack(by[mon]), axis=0)
            row = []
            for mk in masks:
                v = med[:, mk]
                vals = [float(np.nanmean(v[k])) if np.isfinite(v[k]).any() else None for k in range(2)]
                row.append(vals if all(a is not None for a in vals) else [None, None])
            out[f"{mon}-01T00:00:00Z"] = row
    return json.dumps(out)


def _next_start(key: str, period: str) -> str:
    """start of the period after the one that begins at key ('2026-07-01T…' + quarter → '2026-10-01')"""
    import datetime as _dt
    y, m = int(key[:4]), int(key[5:7]) + (3 if period == "quartal" else 1)
    while m > 12:
        m -= 12
        y += 1
    return _dt.date(y, m, 1).isoformat()


def _extend(job, cfg, grp, p: str, end: str, period: str, per_period, fn, i: int, n: int):
    """a cached group ends before `end` (a new quarter has completed): read only the missing periods and add them
    (1.1.2027: unchanged groups kept their series to Q3 and never got Q4)"""
    from .rerank import geometries
    try:
        js = json.load(open(p))
    except (OSError, ValueError):
        return
    if not js:
        return
    nxt = _next_start(max(js), period)
    if nxt >= end:
        return
    job.check_cancel()
    try:
        text = (fn or group_series)(geometries(grp), nxt, end, cfg, job.check_cancel, period, per_period)
    except Exception as e:                                              # noqa: BLE001
        if type(e).__name__ == "Cancelled":
            raise
        job.log(f"Teil {i + 1}/{n} verlängern: {type(e).__name__}: {str(e)[:200]}")
        return
    js.update(json.loads(text))
    with open(p + ".part", "w") as f:
        json.dump(js, f)
    os.replace(p + ".part", p)
    if i < 2 or (i + 1) % 10 == 0:
        job.log(f"Teil {i + 1}/{n} um {nxt[:7]} bis {end[:7]} verlängert")


def run_groups(job, cfg: dict, groups: list, d: str, start: str, end: str, period: str = "monat",
               per_period: int | None = None, fn=None) -> dict[int, str]:
    """one group after the other, results kept as <d>/teil<i>.json (restartable; another grouping starts afresh)"""
    from .rerank import geometries
    os.makedirs(d, exist_ok=True)
    sp = os.path.join(d, "state.json")
    state = json.load(open(sp)) if os.path.exists(sp) else {}
    want = [[f for f, _ in g] for g in groups]
    if state.get("groups") != want or state.get("start") != start:
        # same start: groups whose plants did not change keep their results under the new number (20.12.2026: a few new
        # plants regrouped a region and forced a full re-read)
        old = {tuple(g): j for j, g in enumerate(state.get("groups") or [])} if state.get("start") == start else {}
        keep = {}
        for i, g in enumerate(want):
            j = old.get(tuple(g))
            src = os.path.join(d, f"teil{j}.json") if j is not None else None
            if src and os.path.exists(src):
                os.replace(src, os.path.join(d, f"keep{i}.json"))
                keep[i] = True
        for f in os.listdir(d):
            if f.startswith("teil"):
                os.remove(os.path.join(d, f))
        for i in keep:
            os.replace(os.path.join(d, f"keep{i}.json"), os.path.join(d, f"teil{i}.json"))
        if keep:
            job.log(f"{len(keep)} von {len(want)} Teilen unverändert, Ergebnisse übernommen")
        state = {"groups": want, "start": start}
        json.dump(state, open(sp, "w"))
    results = {}
    for i, grp in enumerate(groups):
        p = os.path.join(d, f"teil{i}.json")
        if os.path.exists(p):
            _extend(job, cfg, grp, p, end, period, per_period, fn, i, len(groups))
        if not os.path.exists(p):
            job.check_cancel()
            t0 = time.time()
            try:
                text = (fn or group_series)(geometries(grp), start, end, cfg, job.check_cancel, period, per_period)
            except Exception as e:                                      # noqa: BLE001
                if type(e).__name__ == "Cancelled":
                    raise
                job.log(f"Teil {i + 1}/{len(groups)}: {type(e).__name__}: {str(e)[:200]}")
                job.step(fehler=1)
                continue
            with open(p + ".part", "w") as f:
                f.write(text)
            os.replace(p + ".part", p)
            if i < 2 or (i + 1) % 10 == 0:
                job.log(f"Teil {i + 1}/{len(groups)} ({len(grp)} Flächen) fertig nach {(time.time() - t0) / 60:.1f} min")
        results[i] = open(p).read()
        job.step()
    return results
