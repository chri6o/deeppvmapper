"""Outline editing of ground-mounted areas in the training editor (decision Christoph, 20.12.2026: "the edit tool should be very
similar to the one in the training view, with far more editing functions").

The training editor works on an image in pixels; this module gives it one per area: a window around the area (plus its extension
proposal, plus 60 m) from the newest official orthophoto at the location (`sources.yml`; Poland GUGiK with its acquisition
month), or from Sentinel-2 (clearest scene of the last 200 days, for plants newer than the photo). The image is stored like a
dataset image (`<ground>/editor/<name>.jpg`), so the editor's tools – snapping to image corners, "find outline", tolerance –
run unchanged on it (annotate.py). Saved pixel polygons go back to WGS84 and through extend.apply_geometry (cut at other areas,
added part as its own construction phase, training example).
"""

from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np
from shapely import wkb
from shapely.geometry import box, shape
from shapely.ops import unary_union

from .. import geo

MAX_PX = 2048
BUFFER_M = 60


def workdir(cfg: dict) -> str:
    from . import inventory
    d = os.path.join(os.path.dirname(inventory.workdir(cfg, "x")), "editor")
    os.makedirs(d, exist_ok=True)
    return d


def item_name(fid: str, bg: str) -> str:
    return f"{fid}__{bg}"


def _poly_px(g, win: geo.Window) -> list[list[list[float]]]:
    """exterior rings of a WGS84 (multi)polygon in window pixels"""
    p = geo.reproject(g, "EPSG:4326", win.crs)
    gt = win.geotransform
    out = []
    for part in getattr(p, "geoms", [p]):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        out.append([[round((x - gt[0]) / gt[1], 1), round((y - gt[3]) / gt[5], 1)] for x, y in list(part.exterior.coords)[:-1]])
    return out


def px_to_geom(polys: list, meta: dict):
    """pixel polygons of the editor → WGS84 (multi)polygon"""
    from shapely.geometry import Polygon
    gt = meta["geotransform"]
    parts = [Polygon([(gt[0] + x * gt[1], gt[3] + y * gt[5]) for x, y in q]).buffer(0) for q in polys if len(q) >= 3]
    parts = [p for p in parts if not p.is_empty]
    if not parts:
        raise ValueError("Keine Fläche gezeichnet.")
    return geo.reproject(unary_union(parts), meta["crs"], "EPSG:4326")


def _s2_image(bbox: list, win: geo.Window) -> tuple[np.ndarray, str]:
    """clearest Sentinel-2 scene of the last 200 days on the window's grid (RGB, bilinear)"""
    import rasterio
    from rasterio.enums import Resampling
    from pyproj import CRS
    from . import local_s2, s2chip
    start, end, cloud = s2chip.window("neu")
    items = local_s2.search(bbox, start, end, cloud)
    if not items:
        raise LookupError("keine wolkenarme Sentinel-2-Szene")
    gt = win.geotransform
    g = dict(crs=rasterio.crs.CRS.from_wkt(CRS.from_user_input(win.crs).to_wkt()),
             transform=rasterio.Affine(gt[1], 0, gt[0], 0, gt[5], gt[3]), width=win.width, height=win.height)
    small = dict(g, transform=rasterio.Affine(gt[1] * 8, 0, gt[0], 0, gt[5] * 8, gt[3]),
                 width=max(1, win.width // 8), height=max(1, win.height // 8))
    best, score = None, -1.0
    for it in sorted(items, key=lambda i: i["properties"].get("eo:cloud_cover", 100))[:8]:
        scl = local_s2.read_retry(it["assets"]["scl"]["href"], small)
        clear = float(np.isin(scl, (4, 5, 6)).mean())
        if clear > score + 0.02 or (clear >= 0.97 and best is not None and score >= 0.97
                                     and it["properties"]["datetime"] > best["properties"]["datetime"]):
            best, score = it, clear
    rgb = np.dstack([local_s2.read_retry(best["assets"][k]["href"], g, resampling=Resampling.bilinear)
                     for k in ("red", "green", "blue")]).astype(np.float32)
    return (np.clip(rgb / 2000, 0, 1) ** 0.8 * 255).astype(np.uint8), best["properties"]["datetime"][:10]


def prepare(con, cfg: dict, fid: str, bg: str = "luftbild") -> dict:
    """image and metadata for the editor; cached until the area's outline changes"""
    from PIL import Image
    from .. import runtime
    from . import extend, fine, inventory
    extend.schema(con)
    row = con.execute("SELECT ST_AsBinary(geom_zaun), region, quellen, updated_at FROM freiflaeche WHERE id = %s", [fid]).fetchone()
    if row is None:
        raise KeyError(fid)
    area = wkb.loads(bytes(row[0]))
    q = row[2] or {}
    prop = shape(q["erweiterung"]["geojson"]) if (q.get("erweiterung") or {}).get("geojson") else None
    d = workdir(cfg)
    name = item_name(fid, bg)
    mp = os.path.join(d, name + ".json")
    stamp = str(row[3])
    if os.path.exists(mp) and os.path.exists(os.path.join(d, name + ".jpg")):
        meta = json.load(open(mp))
        if meta.get("stamp") == stamp:
            return _payload(con, meta, area, prop, fid)
    ext = unary_union([area] + ([prop] if prop is not None else []))
    m = geo.reproject(ext, "EPSG:4326", "EPSG:3035")
    x0, y0, x1, y1 = m.bounds
    frame = geo.reproject(box(x0 - BUFFER_M, y0 - BUFFER_M, x1 + BUFFER_M, y1 + BUFFER_M), "EPSG:3035", "EPSG:4326")
    side = max(x1 - x0, y1 - y0) + 2 * BUFFER_M
    month, src_id = None, None
    if bg == "s2":
        res = max(2.5, side / MAX_PX)
        c = frame.centroid
        crs = f"EPSG:{(32600 if c.y >= 0 else 32700) + int((c.x + 180) // 6) + 1}"
        win = geo.window_around(frame, crs, res, 0, 64)
        img, month = _s2_image(list(frame.bounds), win)
        src_id = "sentinel-2"
    else:
        cc = (inventory.regions(cfg).get(row[1]) or {}).get("cc")
        if cc == "PL":
            month, kind = q.get("luftbild_monat"), q.get("luftbild_quelle")
            if not month:
                month, kind = fine.newest_photo(area)
            src = fine.time_source(kind or "std")
        else:
            cat = runtime.catalog(cfg)
            c = area.centroid
            alts = {a for x in cat.sources.values() for a in x.alt}
            cands = [s for s in cat.candidates(c.x, c.y) if s.id not in alts]
            if not cands:
                raise LookupError("kein Luftbild für diesen Ort im Quellenkatalog")
            src = cands[0]
        res = max(src.native_resolution_m, side / MAX_PX)
        win = geo.window_around(frame, src.crs, res, 0, 64)
        img = src.fetch(win)
        src_id = src.id
    Image.fromarray(img).save(os.path.join(d, name + ".jpg"), quality=90)
    meta = {"name": name, "crs": win.crs, "geotransform": list(win.geotransform), "width": int(img.shape[1]),
            "height": int(img.shape[0]), "res_m": round(res, 3), "quelle": src_id, "monat": month, "bg": bg, "stamp": stamp,
            "erstellt": dt.datetime.now().isoformat(timespec="seconds")}
    json.dump(meta, open(mp, "w"))
    return _payload(con, meta, area, prop, fid)


def _payload(con, meta: dict, area, prop, fid: str) -> dict:
    gt = meta["geotransform"]
    win = geo.Window(meta["crs"], gt[0], gt[3] + gt[5] * meta["height"], gt[0] + gt[1] * meta["width"], gt[3],
                     meta["width"], meta["height"])
    frame = geo.reproject(box(win.minx, win.miny, win.maxx, win.maxy), win.crs, "EPSG:4326")
    others = [(r[0], wkb.loads(bytes(r[1]))) for r in con.execute(
        """SELECT id, ST_AsBinary(geom_zaun) FROM freiflaeche WHERE id <> %s AND pruefstatus <> 'verworfen'
           AND geom_zaun && ST_GeomFromWKB(%s, 4326)""", [fid, frame.wkb]).fetchall()]
    return {**{k: meta[k] for k in ("name", "width", "height", "res_m", "quelle", "monat", "bg")},
            "polygons": _poly_px(area, win), "ghost": _poly_px(prop, win) if prop is not None else [],
            "others": [{"id": i, "rings": _poly_px(o, win)} for i, o in others]}


def save(con, cfg: dict, fid: str, name: str, polys: list, adopt: list | None = None) -> dict:
    from . import extend
    mp = os.path.join(workdir(cfg), os.path.basename(name) + ".json")
    if not os.path.exists(mp):
        raise KeyError(name)
    meta = json.load(open(mp))
    return extend.apply_geometry(con, fid, px_to_geom(polys, meta), None, "editor", adopt)
