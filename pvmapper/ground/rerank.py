"""Second check of the coarse search ("Nachprüf-Modell", docs/freiflaechen.md › Trainingsprogramm).

The coarse search (Eurac model on Sentinel-2) finds ground-mounted PV but also many look-alikes. This module scores every polygon
of a scan with a small gradient-boosting model:

1. `polys`: all PV polygons of the stored scan rasters of a region and month (known plants included: the model must learn on the
   same kind of geometry it later scores), with shape and context features (WorldCover shares, building share, distance to
   substations and high-voltage lines from the OSM extract).
2. `s2`: Sentinel-2 features per polygon and a ring around it via openEO (only the polygons are read, `extent=geojson`):
   monthly medians of the scan window → NDVI, brightness and SWIR contrast to the surroundings, NDVI spread over the months.
   (The year before was dropped on 30.11.2026: a second job per group halved the speed, and it separates new from old plants,
   not PV from look-alikes.)
   `s1`: the same for Sentinel-1 (VV/VH backscatter, sigma0) → level, contrast to the ring, VH/VV ratio and spread in dB;
   radar sees the steel racks and is independent of clouds (step added 30.11.2026, polygons without it count as missing).
3. Labels: Germany from the MaStR (units on open land are complete there): a polygon with a unit in operation before the window
   inside or ≤ 20 m → 1; no unit ≤ 300 m and no known plant → 0; anything else (construction, later units) is left out.
   Poland: Global Renewables Watch plants built before the window → 1 (grw.py); the polygons that overlap a plant checked by hand
   (confirmed → 1, rejected → 0) win over that.
4. `train`: HistGradientBoosting on the German labels; test = spatial hold-out (10-km blocks, `inventory.split_of`); threshold
   from out-of-fold scores so that ≥ 90 % of the plants from 1 ha are kept. Model and report under <ground_dir>/rerank/.
5. `apply`: scores the polygons of a region and writes them to the candidates (`konfidenz`, `quellen.nachpruefung`).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import pickle
import time

import numpy as np
from shapely import wkb
from shapely.geometry import MultiPolygon, shape

from .. import geo
from . import budget, coarse, grw, history, inventory, store

FEATURES_SHAPE = ["log_ha", "rect", "compact", "elong", "holes", "orient", "bld_share"]
WC_KEYS = ["acker", "gras", "baum", "strauch", "bebaut", "kahl", "wasser", "feucht"]
FEATURES_CTX = [f"wc_{k}" for k in WC_KEYS] + ["log_d_sub", "log_d_line"]
FEATURES_S2 = ["ndvi", "ndvi_ring", "d_ndvi", "d_bright", "d_swir", "blue_nir", "ndvi_std", "n_months"]
FEATURES_S1 = ["s1_vv", "s1_vh", "s1_d_vv", "s1_d_vh", "s1_ratio", "s1_vv_std"]
FEATURES = FEATURES_SHAPE + FEATURES_CTX + FEATURES_S2 + FEATURES_S1
UNIT_IN_M, UNIT_NEAR_M = 20, 300     # 20–100 m was half wrong by hand review (BB, 30.11.2026): unlabelled
TARGET_RECALL = 0.9


def schema(con):
    con.execute("""
      CREATE TABLE IF NOT EXISTS ground_scan_poly (
        region   text NOT NULL,
        month    text NOT NULL,                  -- scan window end (YYYY-MM)
        idx      integer NOT NULL,               -- order within the scan (tile, polygon)
        geom     geometry(MultiPolygon,4326) NOT NULL,
        area_m2  real,
        feats    jsonb NOT NULL DEFAULT '{}'::jsonb,
        label    smallint,                       -- 1 PV, 0 no PV, NULL unknown
        label_src text,                          -- mastr | osm | review | NULL
        split    text,
        score    real,
        model    text,
        PRIMARY KEY (region, month, idx))""")
    con.execute("CREATE INDEX IF NOT EXISTS ground_scan_poly_geom ON ground_scan_poly USING gist(geom)")


# -- shape and context -------------------------------------------------------------------------------------------------

def shape_features(g_wgs) -> dict:
    """rectangularity, compactness, elongation, holes, edge orientation (0 = north-south/east-west, 1 = 45°) in a metric CRS"""
    g = geo.reproject(g_wgs, "EPSG:4326", "EPSG:3035")
    a, p = g.area, g.length
    mrr = g.minimum_rotated_rectangle
    xs, ys = mrr.exterior.coords.xy
    e1 = math.hypot(xs[1] - xs[0], ys[1] - ys[0])
    e2 = math.hypot(xs[2] - xs[1], ys[2] - ys[1])
    ang = math.degrees(math.atan2(ys[1] - ys[0], xs[1] - xs[0])) % 90
    holes = sum(len(q.interiors) for q in getattr(g, "geoms", [g]))
    return {"log_ha": round(math.log10(max(a, 1) / 1e4), 4), "rect": round(a / mrr.area, 4) if mrr.area else 0,
            "compact": round(4 * math.pi * a / p ** 2, 4) if p else 0, "elong": round(max(e1, e2) / max(min(e1, e2), 1), 3),
            "holes": holes, "orient": round(min(ang, 90 - ang) / 45, 3)}


def power_lines(pbf: str, d: str) -> tuple[list, list]:
    """OSM substations (points/areas) and lines of the transmission and distribution grid (≥ 20 kV where tagged)"""
    os.makedirs(d, exist_ok=True)
    tag = os.path.basename(pbf).replace(".osm.pbf", "")               # cache per source extract
    out_pbf, out_js = os.path.join(d, f"power-{tag}.osm.pbf"), os.path.join(d, f"power-{tag}.geojsonseq")
    if not os.path.exists(out_js):
        inventory.osmium("tags-filter", pbf, "nwr/power=substation,line,minor_line", "-o", out_pbf, "--overwrite")
        inventory.osmium("export", out_pbf, "-f", "geojsonseq", "-a", "type,id", "-o", out_js, "--overwrite")
    subs, lines = [], []
    with open(out_js) as f:
        for ln in f:
            ln = ln.strip().lstrip("\x1e")
            if not ln:
                continue
            ft = json.loads(ln)
            pr = ft.get("properties") or {}
            g = shape(ft["geometry"])
            if pr.get("power") == "substation":
                subs.append(g.centroid)
            elif pr.get("power") in ("line", "minor_line"):
                lines.append(g)
    return subs, lines


def _dist_m(g, tree, items) -> float:
    if tree is None:
        return 50000.0
    c = g.centroid
    i = tree.nearest(c)
    k = 1 / max(math.cos(math.radians(c.y)), 0.2)
    return min(50000.0, items[i].distance(c) * 111320 / math.sqrt(k))       # rough metres (enough for a log feature)


def in_core(g_wgs, tile_id: str, km: float) -> bool:
    """the scan tiles overlap by their 100-m margin, so a plant on a tile border is traced twice (Wielkopolskie: 557 of 2,740
    polygons were doubles): a polygon belongs to the tile whose core (EPSG:3035 grid cell) holds its centroid"""
    import re
    m = re.match(r"E(-?\d+)N(-?\d+)$", tile_id)
    if not m:
        return True
    c = geo.reproject(g_wgs.centroid, "EPSG:4326", "EPSG:3035")
    x0, y0, s = int(m.group(1)) * 1000, int(m.group(2)) * 1000, km * 1000
    return x0 <= c.x < x0 + s and y0 <= c.y < y0 + s


def scan_dir(cfg: dict, region: str, month: str) -> str:
    return os.path.join(inventory.workdir(cfg, region), "scan", month)


def polys(con, cfg: dict, region: str, month: str, log=print) -> int:
    """all polygons of the stored scan rasters → ground_scan_poly with shape and context features (replaces the month)"""
    from shapely.strtree import STRtree
    d = scan_dir(cfg, region, month)
    tifs = sorted(f for f in os.listdir(d) if f.endswith(".tif")) if os.path.isdir(d) else []
    if not tifs:
        raise RuntimeError(f"Keine Rasterdateien der Grobsuche {region} {month} (erst ground_scan).")
    base = inventory.workdir(cfg, region)
    pbf = inventory.region_pbf(base)
    subs, lines = power_lines(pbf, os.path.join(base, "rerank")) if pbf else ([], [])
    st, lt = (STRtree(subs) if subs else None), (STRtree(lines) if lines else None)
    min_m2 = float(cfg.get("ground_min_ha", 0.5)) * 1e4
    km = float(cfg.get("ground_tile_km", 20))
    rows, idx = [], 0
    for t in tifs:
        arr, aff, crs = coarse.read_geotiff(os.path.join(d, t))
        pv = np.nan_to_num(arr[0] if arr.ndim == 3 else arr, nan=0.0)
        wc = arr[1] if arr.ndim == 3 and arr.shape[0] > 1 else None
        ps = [g for g in coarse.polygons(pv, aff, crs) if geo.ground_area_m2(g) >= min_m2 and in_core(g, t[:-4], km)]
        if not ps:
            continue
        bld = inventory.extract_buildings(pbf, os.path.join(base, "rerank", t[:-4]), ps) if pbf else []
        btree = STRtree(bld) if bld else None
        for g in ps:
            f = shape_features(g)
            f["bld_share"] = round(inventory.building_share(g, bld, btree), 3)
            shares = coarse.worldcover_shares(wc, coarse.raster_mask(g, pv.shape, aff, crs)) if wc is not None else {}
            for k in WC_KEYS:
                f[f"wc_{k}"] = shares.get(k, 0.0)
            f["log_d_sub"] = round(math.log10(1 + _dist_m(g, st, subs)), 3)
            f["log_d_line"] = round(math.log10(1 + _dist_m(g, lt, lines)), 3)
            gm = g if g.geom_type == "MultiPolygon" else MultiPolygon([g])
            rows.append((region, month, idx, gm.wkb_hex, geo.ground_area_m2(g), json.dumps(f), inventory.split_of(g)))
            idx += 1
    with con.transaction():
        con.execute("DELETE FROM ground_scan_poly WHERE region = %s AND month = %s", [region, month])
        for r in rows:
            con.execute("INSERT INTO ground_scan_poly (region, month, idx, geom, area_m2, feats, split) VALUES "
                        "(%s,%s,%s, ST_Multi(ST_SetSRID(ST_GeomFromWKB(decode(%s,'hex')),4326)), %s, %s::jsonb, %s)", list(r))
    log(f"{len(rows)} Flächen ab {min_m2 / 1e4:g} ha aus {len(tifs)} Kacheln ({region}, {month}); Netz aus OSM: "
        f"{len(subs)} Umspannwerke, {len(lines)} Leitungen")
    return len(rows)


# -- Sentinel-2 --------------------------------------------------------------------------------------------------------

def s2_features(fence: dict[str, list], ring: dict[str, list], window: list[str], prev: list[str]) -> dict:
    """band medians per month of polygon and ring → contrast features (B02, B03, B04, B08, B11, B12)"""
    def ndvi(v):
        return (v[3] - v[2]) / (v[3] + v[2]) if (v[3] + v[2]) else 0.0

    def bright(v):
        return sum(v[:4]) / 4

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None
    w = [m for m in window if m in fence and m in ring]
    pr = [m for m in prev if m in fence and m in ring]
    if not w:
        return {"n_months": 0}
    nd = [ndvi(fence[m]) for m in w]
    nr = [ndvi(ring[m]) for m in w]
    out = {"ndvi": mean(nd), "ndvi_ring": mean(nr), "d_ndvi": mean([b - a for a, b in zip(nd, nr)]),
           "d_bright": mean([bright(fence[m]) - bright(ring[m]) for m in w]) / 1000,
           "d_swir": mean([(fence[m][4] - fence[m][5]) / max(fence[m][4] + fence[m][5], 1) -
                           (ring[m][4] - ring[m][5]) / max(ring[m][4] + ring[m][5], 1) for m in w]),
           "blue_nir": mean([fence[m][0] / max(fence[m][3], 1) for m in w]),
           "ndvi_std": float(np.std(nd)) if len(nd) > 1 else 0.0, "n_months": len(w)}
    if pr:
        out["d_ndvi_prev"] = out["d_ndvi"] - mean([ndvi(ring[m]) - ndvi(fence[m]) for m in pr])
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def s1_features(fence: dict[str, list], ring: dict[str, list], window: list[str]) -> dict:
    """Sentinel-1 monthly medians (VV, VH, sigma0 linear) of polygon and ring → backscatter in dB and the contrast to the
    surroundings. Panel rows on racks scatter strongly in VV (dihedral reflection, independent of clouds); fields, meadows
    and greenhouses differ in level, VH/VV ratio and the change over the months."""
    def db(x):
        return 10 * math.log10(max(float(x), 1e-6))
    w = [m for m in window if m in fence and m in ring and min(fence[m][:2] + ring[m][:2]) > 0]
    if not w:
        return {"s1_n": 0}
    vv = [db(fence[m][0]) for m in w]
    vh = [db(fence[m][1]) for m in w]
    rvv = [db(ring[m][0]) for m in w]
    rvh = [db(ring[m][1]) for m in w]
    out = {"s1_vv": float(np.mean(vv)), "s1_vh": float(np.mean(vh)), "s1_d_vv": float(np.mean(vv) - np.mean(rvv)),
           "s1_d_vh": float(np.mean(vh) - np.mean(rvh)), "s1_ratio": float(np.mean(vh) - np.mean(vv)),
           "s1_vv_std": float(np.std(vv)) if len(vv) > 1 else 0.0, "s1_n": len(w)}
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def edge_features(inner: dict[str, list], outer: dict[str, list], window: list[str], radar: bool) -> dict:
    """the flank at the fence: a narrow band inside against a narrow band outside (instead of the wide ring). A plant ends
    abruptly at its fence – a step from one 10-m pixel to the next; fields, meadows and fallow grade into their
    surroundings. Mean difference over the window (S2: brightness, NDVI, SWIR index; S1: VV, VH in dB)."""
    w = [m for m in window if m in inner and m in outer]
    if radar:
        w = [m for m in w if min(inner[m][:2] + outer[m][:2]) > 0]
        if not w:
            return {"e1_n": 0}
        db = lambda x: 10 * math.log10(max(float(x), 1e-6))          # noqa: E731
        out = {"e_d_vv": float(np.mean([db(inner[m][0]) - db(outer[m][0]) for m in w])),
               "e_d_vh": float(np.mean([db(inner[m][1]) - db(outer[m][1]) for m in w])), "e1_n": len(w)}
    else:
        if not w:
            return {"e2_n": 0}
        bright = lambda v: sum(v[:4]) / 4                            # noqa: E731
        ndvi = lambda v: (v[3] - v[2]) / (v[3] + v[2]) if (v[3] + v[2]) else 0.0       # noqa: E731
        swir = lambda v: (v[4] - v[5]) / max(v[4] + v[5], 1)          # noqa: E731
        out = {"e_d_bright": float(np.mean([bright(inner[m]) - bright(outer[m]) for m in w])) / 1000,
               "e_d_ndvi": float(np.mean([ndvi(inner[m]) - ndvi(outer[m]) for m in w])),
               "e_d_swir": float(np.mean([swir(inner[m]) - swir(outer[m]) for m in w])), "e2_n": len(w)}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def add_sharpness(f: dict) -> dict:
    """share of the contrast to the wide ring that already shows across the fence (1 = sharp step, 0 = gradual)"""
    out = {}
    if f.get("e_d_bright") is not None and f.get("d_bright"):
        out["e_sharp_bright"] = round(max(-2.0, min(2.0, f["e_d_bright"] / f["d_bright"])), 3) if abs(f["d_bright"]) > 0.005 else 0.0
    if f.get("e_d_vv") is not None and f.get("s1_d_vv"):
        out["e_sharp_vv"] = round(max(-2.0, min(2.0, f["e_d_vv"] / f["s1_d_vv"])), 3) if abs(f["s1_d_vv"]) > 0.3 else 0.0
    return out


def edge_geometries(items: list[tuple[str, object]], band_m: float = 20, tol_m: float = 5) -> dict:
    """polygon i: inner band (up to `band_m` inside the outline) at 2i, outer band (up to `band_m` outside, minus every
    polygon of the group and the outer bands already taken) at 2i+1; same precautions as geometries()"""
    import shapely
    G = 0.1
    clean = lambda x: _polygonal(shapely.set_precision(shapely.make_valid(x), G))           # noqa: E731
    polys = []
    for fid, g in items:
        m = geo.reproject(g, "EPSG:4326", "EPSG:3035")
        polys.append((fid, clean(m.simplify(tol_m, preserve_topology=True)) or clean(m.convex_hull)))
    allp = shapely.set_precision(shapely.union_all([x for _, x in polys], grid_size=G), G)
    feats, taken = [], None
    for fid, x in polys:
        inner = clean(shapely.difference(x, x.buffer(-band_m, 4), grid_size=G)) or x
        o = clean(shapely.difference(clean(x.buffer(band_m, 4)), allp.buffer(1, 4), grid_size=G))
        if o is not None and taken is not None:
            o = clean(shapely.difference(o, taken, grid_size=G))
        if o is None:
            from shapely.geometry import box as _box
            b = x.bounds
            o = _box(b[2] + 2, b[1], b[2] + band_m, b[3])
        t = o.buffer(2, 4)
        # keep only the polygonal part: the union on the grid can leave slivers as lines → 'Overlay input is mixed-dimension'
        taken = t if taken is None else _polygonal(shapely.set_precision(shapely.union(taken, t, grid_size=G), G)) or taken
        for teil, y in (("innen", inner), ("aussen", o)):
            w = shapely.set_precision(geo.reproject(y, "EPSG:3035", "EPSG:4326"), 1e-7)
            feats.append({"type": "Feature", "properties": {"fid": fid, "teil": teil},
                          "geometry": (_polygonal(shapely.make_valid(w)) or w).__geo_interface__})
    return {"type": "FeatureCollection", "features": feats}


def _months(start: str, end: str) -> list[str]:
    a, b = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    out = []
    while a < b:
        out.append(a.strftime("%Y-%m"))
        a = (a.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return out


def geometries(items: list[tuple[str, object]], tol_m: float = 5, inner_m: float = 30, outer_m: float = 150) -> dict:
    """polygon i at 2i, its ring at 2i+1 (WGS84). Worked in EPSG:3035 on a 0.1-m grid: outlines simplified to `tol_m`
    (pixel-traced, hundreds of vertices; 150 raw ones exceeded the request size, 413) and made valid; the ring is the band up
    to `outer_m` around the polygon minus `inner_m` around *every* polygon of the group – one overlay, no nearly coinciding
    edges (openEO stopped with 'topology exception … intersection between two polygons', GEOS locally with 'ring edge
    missing' / 'unable to assign free hole' when rings were cut in degrees)."""
    import shapely
    G = 0.1
    clean = lambda x: _polygonal(shapely.set_precision(shapely.make_valid(x), G))           # noqa: E731
    polys = []
    for fid, g in items:
        m = geo.reproject(g, "EPSG:4326", "EPSG:3035")
        polys.append((fid, clean(m.simplify(tol_m, preserve_topology=True)) or clean(m.convex_hull)))
    keep_out = shapely.set_precision(shapely.union_all([x.buffer(inner_m, 4) for _, x in polys], grid_size=G), G)
    feats, taken = [], None
    for fid, x in polys:
        r = clean(shapely.difference(clean(x.buffer(outer_m, 4)), keep_out, grid_size=G))
        r = clean(r.simplify(tol_m)) if r is not None else None
        if r is not None:                         # simplifying may cross into the keep-out zone again: cut once more
            r = clean(shapely.difference(r, keep_out, grid_size=G))
        if r is not None and taken is not None:   # rings must not overlap each other either (backend: topology exception)
            r = clean(shapely.difference(r, taken, grid_size=G))
        if r is None:                             # boxed in by neighbours: a small square well outside, as a stand-in
            from shapely.geometry import box as _box
            b = x.bounds
            r = _box(b[2] + outer_m, b[3] + outer_m, b[2] + outer_m + 20, b[3] + outer_m + 20)
            if r.intersects(keep_out) or (taken is not None and r.intersects(taken)):
                r = _box(b[0] - outer_m - 20, b[1] - outer_m - 20, b[0] - outer_m, b[1] - outer_m)
        t = r.buffer(2, 4)
        taken = t if taken is None else _polygonal(shapely.set_precision(shapely.union(taken, t, grid_size=G), G)) or taken
        for teil, y in (("flaeche", x), ("ring", r)):
            w = shapely.set_precision(geo.reproject(y, "EPSG:3035", "EPSG:4326"), 1e-7)
            feats.append({"type": "Feature", "properties": {"fid": fid, "teil": teil},
                          "geometry": (_polygonal(shapely.make_valid(w)) or w).__geo_interface__})
    return {"type": "FeatureCollection", "features": feats}


def _polygonal(x):
    """valid polygonal part of a geometry (make_valid can return collections with lines and points), or None. openEO
    stopped on invalid outlines after simplification ('topology exception … intersection between two polygons')."""
    from shapely.geometry import MultiPolygon, Polygon
    if x is None or x.is_empty:
        return None
    if isinstance(x, (Polygon, MultiPolygon)):
        return x if x.is_valid else None
    ps = [q for q in getattr(x, "geoms", []) if isinstance(q, Polygon) and not q.is_empty]
    ps += [p for q in getattr(x, "geoms", []) if isinstance(q, MultiPolygon) for p in q.geoms]
    return MultiPolygon(ps) if ps else None


SENSORS = {"s2": {"done_key": "n_months", "name": "Sentinel-2"}, "s1": {"done_key": "s1_n", "name": "Sentinel-1"},
           "e2": {"done_key": "e2_n", "name": "Sentinel-2-Flanken"}, "e1": {"done_key": "e1_n", "name": "Sentinel-1-Flanken"}}
# edge ("Flanken") features, tested before they join FEATURES (decision Christoph 02.12.2026)
FEATURES_EDGE = ["e_d_bright", "e_d_ndvi", "e_d_swir", "e_d_vv", "e_d_vh", "e_sharp_bright", "e_sharp_vv"]


def s2(con, cfg: dict, region: str, month: str, job, chunk: int = 80, sensor: str = "s2") -> int:
    """openEO: monthly band medians of every polygon and its ring in the scan window (sensor s2: optical bands, s1: radar
    VV/VH). One job per group, two groups at a time (CDSE limit); results are stored under a key of the group's polygon ids,
    so a resumed run never mixes up groups; a group that fails is split in two and tried again (once per half)."""
    import hashlib
    sen = SENSORS[sensor]
    start, end = coarse.window(month, int(cfg.get("ground_scan_months", 3)))
    win = _months(start, end)
    lab = "AND label IS NOT NULL" if sensor in ("e1", "e2") and not cfg.get("_edges_all") else ""   # edge test: labelled ones
    rows = con.execute(f"SELECT idx, ST_AsBinary(geom) FROM ground_scan_poly WHERE region = %s AND month = %s "
                       f"AND NOT feats ? '{sen['done_key']}' {lab} ORDER BY md5(region || idx::text)", [region, month]).fetchall()
    if lab and cfg.get("_edges_max"):
        rows = sorted(rows[: int(cfg["_edges_max"])])
    else:
        rows = sorted(rows)
    items = [(str(i), wkb.loads(bytes(g))) for i, g in rows]
    if not items:
        job.log(f"{sen['name']}-Merkmale: nichts zu tun")
        return 0
    d = os.path.join(inventory.workdir(cfg, region), "rerank", f"{sensor}-{month}")
    os.makedirs(d, exist_ok=True)
    key = lambda g: hashlib.md5(",".join(i for i, _ in g).encode()).hexdigest()[:12]     # noqa: E731
    queue = [(g, 0) for g in history.spatial_groups(items, 1000, chunk)]
    job.log(f"{sen['name']}-Merkmale für {len(items)} Flächen in {len(queue)} openEO-Aufträgen ({start} – {end})")
    conn = coarse.connect(cfg, job.log)
    par = max(1, min(int(cfg.get("ground_openeo_parallel", 2)), 2))
    pending, done = {}, 0
    job.total, job.done = len(queue), 0
    while queue or pending:
        job.check_cancel()
        while queue and len(pending) < par:
            g, depth = queue.pop(0)
            f = os.path.join(d, f"g-{key(g)}.json")
            if os.path.exists(f):
                _store_group(con, region, month, g, f, win, sensor)
                job.step()
                continue
            fc = edge_geometries(g) if sensor in ("e1", "e2") else geometries(g)
            make = build_s1 if sensor in ("s1", "e1") else build
            budget.guard(job, cfg, float(cfg.get("ground_openeo_est_per_poly", 1.5)) * len(g))
            bj = coarse.retry(lambda: make(conn, fc, start, end).create_job(
                title=f"pvmapper Nachprüfung {sensor} {region} {key(g)}", out_format="JSON"), job, "Auftrag anlegen")
            coarse.retry(bj.start, job, "Auftrag starten")
            pending[key(g)] = (bj, g, depth, f)
            time.sleep(6)
        time.sleep(float(cfg.get("ground_openeo_poll_s", 30)))
        for k, (bj, g, depth, f) in list(pending.items()):
            st = coarse.retry(bj.status, job, f"Status {k}")
            if st in ("error", "canceled"):
                pending.pop(k)
                budget.book(cfg, bj)
                try:
                    msg = "; ".join(str(x.get("message", ""))[:160] for x in bj.logs(level="error")[:2])
                except Exception:                                    # noqa: BLE001
                    msg = ""
                if depth < 2 and len(g) > 1:
                    h = len(g) // 2
                    queue += [(g[:h], depth + 1), (g[h:], depth + 1)]
                    job.total += 1
                    job.log(f"Auftrag {k} ({len(g)} Flächen): {st} – geteilt, neuer Versuch. {msg}")
                else:
                    job.log(f"Auftrag {k} ({len(g)} Flächen): {st}, aufgegeben. {msg}")
                    job.step(fehler=1)
            elif st == "finished":
                assets = coarse.retry(lambda: bj.get_results().get_assets(), job, f"Ergebnis {k}")
                a = next((x for x in assets if x.name.endswith(".json")), assets[0])
                coarse.retry(lambda: a.download(f), job, f"Download {k}")
                budget.book(cfg, bj)
                _store_group(con, region, month, g, f, win, sensor)
                pending.pop(k)
                done += 1
                job.step()
    return done


def extent(fc: dict) -> dict:
    """load extent: the union of the bounding boxes of polygon and ring (EPSG:4326, a few metres larger). Passing the
    features themselves made the backend union rings that share edges with their neighbours' rings → 'topology exception
    … intersection between two polygons'; boxes are unioned here, robustly, and only data under them is read."""
    from shapely.geometry import box, mapping as _mapping
    from shapely.ops import unary_union
    u = unary_union([box(*shape(f["geometry"]).buffer(5e-5).bounds) for f in fc["features"]])
    return {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": _mapping(u)}]}


def build(conn, fc: dict, start: str, end: str):
    """monthly band medians (SCL-masked) of every feature of fc, read only within `extent(fc)`"""
    s2c = conn.load_collection("SENTINEL2_L2A", spatial_extent=extent(fc), temporal_extent=[start, end],
                               bands=history.BANDS + ["SCL"], max_cloud_cover=80)
    scl = s2c.band("SCL")
    bad = (scl == 3) | (scl == 8) | (scl == 9) | (scl == 10) | (scl == 11) | (scl == 0) | (scl == 1)
    m = s2c.filter_bands(history.BANDS).mask(bad).aggregate_temporal_period("month", reducer="median")
    return m.aggregate_spatial(geometries=fc, reducer="mean")


def build_s1(conn, fc: dict, start: str, end: str):
    """monthly VV/VH medians (sigma0, ellipsoid; no terrain flattening needed on the plains) of every feature of fc"""
    import openeo
    # dual-polarisation scenes only and an explicit DEM: without them the backend's Orfeo step failed on some S1C/S1D scenes
    # (01.12.2026, 'Error while running Orfeo toolbox'; CDSE forum: missing VH tiff, default DEM disabled)
    s1c = conn.load_collection("SENTINEL1_GRD", spatial_extent=extent(fc), temporal_extent=[start, end], bands=["VV", "VH"],
                               properties=[openeo.collection_property("polarisation") == "VV&VH"])
    m = s1c.sar_backscatter(coefficient="sigma0-ellipsoid", elevation_model="COPERNICUS_30").aggregate_temporal_period(
        "month", reducer="median")
    return m.aggregate_spatial(geometries=fc, reducer="mean")


def _store_group(con, region, month, group, path, win, sensor="s2"):
    res = history.parse_result(open(path).read(), 2 * len(group), 2 if sensor in ("s1", "e1") else None)
    for k, (idx, _) in enumerate(group):
        a, b = res[2 * k], res[2 * k + 1]
        f = (s1_features(a, b, win) if sensor == "s1" else edge_features(a, b, win, sensor == "e1") if sensor in ("e1", "e2")
             else s2_features(a, b, win, []))
        con.execute("UPDATE ground_scan_poly SET feats = feats || %s::jsonb WHERE region = %s AND month = %s AND idx = %s",
                    [json.dumps(f), region, month, int(idx)])


# -- labels ------------------------------------------------------------------------------------------------------------

def region_sql(cfg: dict, region: str, col: str) -> str:
    """SQL condition: centroid of `col` inside the region outline (region.poly of the inventory); TRUE without an outline"""
    path = os.path.join(inventory.workdir(cfg, region), "region.poly")
    if not os.path.exists(path):
        return "TRUE"
    g = inventory.read_poly(open(path).read()).simplify(0.001)
    return f"ST_Within(ST_Centroid({col}), ST_GeomFromText('{g.wkt}', 4326))"


def labels(con, cfg: dict, region: str, month: str) -> dict:
    """MaStR (DE) or hand review (PL) → label per polygon; see module text"""
    start, _ = coarse.window(month, int(cfg.get("ground_scan_months", 3)))
    reg = inventory.regions(cfg)[region]
    con.execute("UPDATE ground_scan_poly SET label = NULL, label_src = NULL WHERE region = %s AND month = %s", [region, month])
    if reg.get("register") == "mastr":
        inside = region_sql(cfg, region, "p.geom")        # the scan tiles reach over the border: Poland has no MaStR
        con.execute(f"""
          UPDATE ground_scan_poly p SET label = 1, label_src = 'mastr' WHERE region = %s AND month = %s AND {inside} AND EXISTS (
            SELECT 1 FROM ground_register r WHERE r.source = 'mastr' AND r.geom IS NOT NULL AND r.start_date < %s
              AND ST_DWithin(p.geom::geography, r.geom::geography, %s))""", [region, month, start, UNIT_IN_M])
        con.execute(f"""
          UPDATE ground_scan_poly p SET label = 0, label_src = 'mastr' WHERE region = %s AND month = %s AND label IS NULL AND {inside}
            AND NOT EXISTS (SELECT 1 FROM ground_register r WHERE r.source = 'mastr' AND r.geom IS NOT NULL
                            AND ST_DWithin(p.geom::geography, r.geom::geography, %s))
            AND NOT EXISTS (SELECT 1 FROM freiflaeche f WHERE f.herkunft <> 'suche' AND f.pruefstatus <> 'verworfen'
                            AND f.geom_zaun && p.geom AND ST_Intersects(f.geom_zaun, p.geom))""", [region, month, UNIT_NEAR_M])
    else:
        # no register (Poland): plants mapped in OpenStreetMap are positives (decision Christoph 02.12.2026; the extract is
        # newer than the scan window, a mapped plant existed then) …
        con.execute("""
          UPDATE ground_scan_poly p SET label = 1, label_src = 'osm' WHERE region = %s AND month = %s AND EXISTS (
            SELECT 1 FROM freiflaeche f WHERE f.region = p.region AND f.herkunft = 'bestand_osm' AND f.pruefstatus <> 'verworfen'
              AND f.geom_zaun && p.geom AND ST_Area(ST_Intersection(f.geom_zaun, p.geom)) > 0.3 * ST_Area(p.geom))""", [region, month])
    if reg.get("register") != "mastr" and con.execute("SELECT to_regclass('public.ground_grw')").fetchone()[0] is not None:
        # … and Global Renewables Watch plants built before the window; no negatives from either (GRW ends in 2024Q2, OSM
        # misses many). Test on the PL hand reviews, 30.11.2026: AUC 0.76 → 0.84 with GRW.
        cond, args = grw.label_sql(start)
        con.execute(f"UPDATE ground_scan_poly p SET label = 1, label_src = 'grw' WHERE region = %s AND month = %s AND {cond} "
                    f"AND label IS NULL", [region, month, *args])
    # hand reviews count everywhere and win over the register
    con.execute("""
      UPDATE ground_scan_poly p SET label = CASE WHEN f.pruefstatus = 'verworfen' THEN 0 ELSE 1 END, label_src = 'review'
      FROM freiflaeche f WHERE p.region = %s AND p.month = %s
        AND (f.pruefstatus = 'manuell_geprueft' OR f.pruefstatus = 'verworfen' AND f.verwurf_grund LIKE 'manuell:%%')
        AND f.geom_zaun && p.geom AND ST_Area(ST_Intersection(f.geom_zaun, p.geom)) > 0.3 * ST_Area(p.geom)""", [region, month])
    r = con.execute("SELECT label_src, label, count(*) FROM ground_scan_poly WHERE region = %s AND month = %s GROUP BY 1, 2",
                    [region, month]).fetchall()
    return {f"{s or 'ohne'}:{'' if lab is None else lab}": n for s, lab, n in r}


# -- model -------------------------------------------------------------------------------------------------------------

def _matrix(rows, features: list[str] | None = None) -> np.ndarray:
    rows = [{**f, **add_sharpness(f)} for f in rows]
    return np.array([[(f.get(k) if f.get(k) is not None else np.nan) for k in (features or FEATURES)] for f in rows], dtype=float)


def _recall_threshold(y, s, ha, target=TARGET_RECALL, min_ha=1.0) -> float:
    """highest threshold that keeps `target` of the positives from `min_ha`"""
    pos = np.sort(s[(y == 1) & (ha >= min_ha)])
    if not len(pos):
        return 0.5
    return float(pos[int(math.floor((1 - target) * len(pos)))])


def metrics(y, s, ha, thr) -> dict:
    big = ha >= 1.0
    keep = s >= thr
    tp, fp = int(((y == 1) & keep).sum()), int(((y == 0) & keep).sum())
    out = {"n": int(len(y)), "pos": int((y == 1).sum()), "neg": int((y == 0).sum()), "schwelle": round(thr, 3),
           "gefunden_ab_1ha": round(float(((y == 1) & big & keep).sum() / max(((y == 1) & big).sum(), 1)), 3),
           "fehlalarm_anteil": round(fp / max(tp + fp, 1), 3),
           "fehlalarme_weg": round(float(((y == 0) & ~keep).sum() / max((y == 0).sum(), 1)), 3)}
    try:
        from sklearn.metrics import roc_auc_score
        out["auc"] = round(float(roc_auc_score(y, s)), 3) if 0 < y.sum() < len(y) else None
    except Exception:                                                # noqa: BLE001
        pass
    return out


def train(con, cfg: dict, regions: list[str], name: str, log=print, features: list[str] | None = None) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    rows = con.execute("SELECT feats, label, split, area_m2, ST_X(ST_Centroid(geom)), ST_Y(ST_Centroid(geom)) FROM ground_scan_poly "
                       "WHERE region = ANY(%s) AND label IS NOT NULL AND feats ? 'n_months'", [regions]).fetchall()
    if len(rows) < 100:
        raise RuntimeError(f"Zu wenige Flächen mit Label und Sentinel-2-Merkmalen ({len(rows)}).")
    feats = features or FEATURES
    X = _matrix([r[0] for r in rows], feats)
    y = np.array([r[1] for r in rows])
    tr = np.array([r[2] != "test" for r in rows])
    ha = np.array([(r[3] or 0) / 1e4 for r in rows])
    blocks = np.array([f"{int(r[4] * 10)}_{int(r[5] * 10)}" for r in rows])
    mk = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,  # noqa: E731
                                                class_weight="balanced", random_state=1)
    oof = np.zeros(tr.sum())
    for a, b in GroupKFold(5).split(X[tr], y[tr], blocks[tr]):
        m = mk().fit(X[tr][a], y[tr][a])
        oof[b] = m.predict_proba(X[tr][b])[:, 1]
    thr = _recall_threshold(y[tr], oof, ha[tr])
    model = mk().fit(X[tr], y[tr])
    st = model.predict_proba(X[~tr])[:, 1] if (~tr).any() else np.array([])
    rep = {"name": name, "regionen": regions, "merkmale": feats, "schwelle": round(thr, 3),
           "training_oof": metrics(y[tr], oof, ha[tr], thr),
           "test": metrics(y[~tr], st, ha[~tr], thr) if len(st) else None, "erstellt": dt.datetime.now().isoformat(timespec="seconds")}
    try:
        from sklearn.inspection import permutation_importance
        if len(st):
            pi = permutation_importance(model, X[~tr], y[~tr], n_repeats=5, random_state=1, scoring="roc_auc")
            rep["wichtigkeit"] = dict(sorted(((k, round(float(v), 4)) for k, v in zip(feats, pi.importances_mean)),
                                             key=lambda kv: -kv[1])[:12])
    except Exception:                                                # noqa: BLE001
        pass
    d = os.path.join(cfg.get("ground_dir") or os.path.join(cfg.get("jobs_dir") or "jobs", "_ground"), "rerank")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{name}.pkl"), "wb") as f:
        pickle.dump({"model": model, "features": feats, "threshold": thr}, f)
    json.dump(rep, open(os.path.join(d, f"{name}.json"), "w"), ensure_ascii=False, indent=1)
    t, o = rep["test"] or {}, rep["training_oof"]
    log(f"Nachprüf-Modell {name}: {len(rows)} Flächen ({int(y.sum())} PV), Schwelle {thr:.2f}. "
        f"Training (kreuzvalidiert): ab 1 ha gefunden {o['gefunden_ab_1ha']:.0%}, Fehlalarme {o['fehlalarm_anteil']:.0%}, AUC {o.get('auc')}. "
        + (f"Testteil: ab 1 ha gefunden {t['gefunden_ab_1ha']:.0%}, Fehlalarme {t['fehlalarm_anteil']:.0%} (ohne Modell "
           f"{t['neg'] / max(t['n'], 1):.0%}), AUC {t.get('auc')}." if t else ""))
    return rep


def load_model(cfg: dict, name: str) -> dict:
    d = os.path.join(cfg.get("ground_dir") or os.path.join(cfg.get("jobs_dir") or "jobs", "_ground"), "rerank")
    with open(os.path.join(d, f"{name}.pkl"), "rb") as f:
        return pickle.load(f)


def apply(con, cfg: dict, region: str, month: str, name: str, log=print) -> dict:
    """scores of the polygons → candidates of the coarse search that overlap them (konfidenz, quellen.nachpruefung)"""
    m = load_model(cfg, name)
    rows = con.execute("SELECT idx, feats FROM ground_scan_poly WHERE region = %s AND month = %s AND feats ? 'n_months'",
                       [region, month]).fetchall()
    if not rows:
        raise RuntimeError("Keine Flächen mit Sentinel-2-Merkmalen (erst Schritte polys und s2).")
    s = m["model"].predict_proba(_matrix([r[1] for r in rows], m.get("features")))[:, 1]
    with con.transaction():
        for (idx, _), v in zip(rows, s):
            con.execute("UPDATE ground_scan_poly SET score = %s, model = %s WHERE region = %s AND month = %s AND idx = %s",
                        [round(float(v), 4), name, region, month, idx])
        n = con.execute("""
          UPDATE freiflaeche f SET konfidenz = x.s, updated_at = now(),
                 quellen = f.quellen || jsonb_build_object('nachpruefung', jsonb_build_object('modell', %s::text, 'wert', x.s, 'schwelle', %s::real,
                                                                                              'monat', %s::text, 'radar', x.radar))
          FROM (SELECT DISTINCT ON (f2.id) f2.id, p.score s,
                       -- radar contrast for the review dialog (Christoph 02.12.2026: Sentinel-1 should support the hand check)
                       jsonb_strip_nulls(jsonb_build_object('d_vv', p.feats->'s1_d_vv', 'd_vh', p.feats->'s1_d_vh',
                                         'ratio', p.feats->'s1_ratio', 'flanke_vv', p.feats->'e_d_vv')) radar
                FROM freiflaeche f2 JOIN ground_scan_poly p ON p.region = %s AND p.month = %s
                  AND p.geom && f2.geom_zaun AND ST_Area(ST_Intersection(p.geom, f2.geom_zaun)) > 0.3 * ST_Area(f2.geom_zaun)
                WHERE f2.region = %s AND f2.herkunft = 'suche' ORDER BY f2.id, p.score DESC NULLS LAST) x
          WHERE f.id = x.id""", [name, round(m["threshold"], 3), month, region, month, region]).rowcount
    keep = int((s >= m["threshold"]).sum())
    log(f"Nachprüfung {region} {month} mit {name}: {len(s)} Flächen, {keep} über der Schwelle {m['threshold']:.2f}; "
        f"{n} Kandidaten aktualisiert")
    return {"flaechen": len(s), "ueber_schwelle": keep, "kandidaten": n}


def reject_low(con, cfg: dict, region: str, max_score: float = 0.1, log=print) -> int:
    """Germany only: open candidates of the coarse search with a second-check score below `max_score` and no MaStR unit on open
    land within 300 m → 'verworfen' (grund 'modell:nachpruefung'), undoable with ↺ (decision Christoph 30.11.2026). Never
    used as a training label (labels() takes hand decisions only); areas set aside for missing imagery stay."""
    if inventory.regions(cfg)[region].get("register") != "mastr":
        raise ValueError("Automatisches Verwerfen nur mit vollständigem Register (Deutschland).")
    entry = json.dumps([{"aktion": "discard", "von": "nachpruefung", "neu": {"pruefstatus": "verworfen", "verwurf_grund": "modell:nachpruefung"},
                         "notiz": f"Nachprüf-Modell unter {max_score:g}, keine MaStR-Einheit ≤ 300 m"}], ensure_ascii=False)
    inside = region_sql(cfg, region, "f.geom_zaun")          # only inside the region: across the border there is no MaStR
    n = con.execute(f"""
      UPDATE freiflaeche f SET pruefstatus = 'verworfen', verwurf_grund = 'modell:nachpruefung', updated_at = now(),
             historie = historie || jsonb_set(%s::jsonb, '{{0,zeit}}', to_jsonb(now()::text))
      WHERE region = %s AND herkunft = 'suche' AND pruefstatus = 'kandidat' AND wartet_auf IS NULL AND {inside}
        AND (quellen->'nachpruefung'->>'wert')::real < %s
        AND NOT EXISTS (SELECT 1 FROM ground_register r WHERE r.source = 'mastr' AND r.geom IS NOT NULL
                        AND r.geom && ST_Expand(f.geom_zaun, 0.006) AND ST_DWithin(f.geom_zaun::geography, r.geom::geography, 300))""",
                    [entry, region, max_score]).rowcount
    log(f"{region}: {n} Kandidaten mit Nachprüf-Wert unter {max_score:g} und ohne MaStR-Einheit als verworfen markiert")
    return n


# -- job ---------------------------------------------------------------------------------------------------------------

def run(job, cfg: dict):
    """job kind 'ground_rerank': params step (polys | s2 | s1 | edges | e2 | e1 | labels | train | apply | reject_low | all), regions (list) or region, month,
    model (name for train/apply), chunk (polygons per openEO job, default 80)"""
    p = job.params
    regs = p.get("regions") or [p.get("region") or cfg.get("ground_pilot")]
    month = p.get("month") or coarse.last_month()
    step = p.get("step", "all")
    name = p.get("model") or f"nachpruefung-{dt.date.today().isoformat()}"
    con = store.connect(cfg)
    store.migrate(con)
    schema(con)
    out = {}
    for r in regs:
        if step in ("polys", "all"):
            out[f"{r}:flaechen"] = polys(con, cfg, r, month, job.log)
        if step in ("s2", "all"):
            s2(con, cfg, r, month, job, int(p.get("chunk") or 80))
        if step in ("s1", "all") and not p.get("no_s1"):
            s2(con, cfg, r, month, job, int(p.get("chunk") or 80), sensor="s1")
        if step in ("edges", "e1", "e2"):
            cfg = {**cfg, "_edges_all": bool(p.get("all_polys")), "_edges_max": p.get("max_per_region")}
        if step in ("edges", "e2"):                     # test step, not part of 'all' until it proves itself
            s2(con, cfg, r, month, job, int(p.get("chunk") or 80), sensor="e2")
        if step in ("edges", "e1"):
            s2(con, cfg, r, month, job, int(p.get("chunk") or 80), sensor="e1")
        if step in ("labels", "all", "train"):
            lab = labels(con, cfg, r, month)
            job.log(f"Labels {r}: " + ", ".join(f"{k} {v}" for k, v in sorted(lab.items())))
    if step in ("train", "all") and not p.get("no_train"):
        rep = train(con, cfg, regs, name, job.log, FEATURES + FEATURES_EDGE if p.get("edges") else None)
        out["test"] = rep.get("test")
    if step == "apply":
        for r in regs:
            out[r] = apply(con, cfg, r, month, name, job.log)
    if step == "reject_low":
        for r in regs:
            out[f"{r}:verworfen"] = reject_low(con, cfg, r, float(p.get("max_score", 0.1)), job.log)
    job.counters.update({k: v for k, v in out.items() if isinstance(v, (int, float))})
