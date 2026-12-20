"""Module area of ground-mounted plants from orthophotos, and the self-calibration of the Sentinel-2 finds
(decision Christoph, 20.12.2026: "the capacity is often clearly too high; there are surprisingly often good orthophotos not far
from the current edge – check all finds on them, set the capacity from the module area, and calibrate the finds without one").

Works for any country whose orthophoto service is in `sources.yml` (the catalog routes by location); Poland and Brandenburg
first. Per plant:

1. Photo: the best covering source. Its acquisition month where the service has a time axis (GUGiK, `fine.newest_photo`;
   the month found by the orthophoto check is reused), otherwise unknown.
2. Windows: up to `n` squares of `win_m` metres inside the area (random, seeded by the id, at least one window apart).
   Only these few small windows are requested, never the whole plant (no bulk download).
3. Segmentation: the aerial PV model (DeepPVMapper Detector, GPU) on each window at the model's resolution. Module share =
   module pixels inside the area / area pixels, over all windows. Row direction from the structure tensor of the module mask:
   rows east–west → fixed south; rows north–south and dense → east–west; north–south and sparse → tracker.
4. Use: share ≥ `min_share` and photo not older than the build ("visible from" quarter + 1, where both are known) →
   module area = share × area in quellen.luftbild_modul.modul_m2; with `ground_ortho_use` the capacity comes from module area ×
   efficiency of the build year (capacity.py, method 'modulflaeche'). Otherwise the plant only gets the note why not (photo older, no modules seen, no source).
5. `calib`: MWp per hectare of Sentinel-2 polygon from the plants with both (search finds with a module area), by country and
   build-year group, per region where ≥ 30 pairs → `<ground>/ortho_kalibrierung.json`; the capacity of finds without a usable
   photo uses it (method 's2_kalibriert'). Plus the area ratio Sentinel-2 polygon : OSM fence from the merged duplicates, as
   fallback for groups without pairs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import statistics

import numpy as np
from shapely import wkb
from shapely.geometry import box

from .. import geo, sources

WIN_M = 60.0
N_WIN = 6
MIN_SHARE = 0.05            # below: no modules in the photo (before the build or not PV)
YEAR_GROUPS = [(None, 2019, "bis 2019"), (2020, 2021, "2020–21"), (2022, 2023, "2022–23"), (2024, None, "ab 2024")]
MIN_PAIRS_REGION = 30
MIN_PAIRS = 8


def year_group(year: int | None) -> str | None:
    if year is None:
        return None
    for lo, hi, name in YEAR_GROUPS:
        if (lo is None or year >= lo) and (hi is None or year <= hi):
            return name
    return None


def windows(poly, fid: str, n: int = N_WIN, win_m: float = WIN_M) -> list:
    """up to n WGS84 squares of win_m inside the polygon (seeded by the id); small areas: one window over the whole area"""
    m = geo.reproject(poly, "EPSG:4326", "EPSG:3035")
    inner = m.buffer(-win_m / 2)
    rng = random.Random(int(hashlib.sha1(fid.encode()).hexdigest()[:8], 16))
    if inner.is_empty or inner.area < 1:
        x0, y0, x1, y1 = m.bounds
        side = max(x1 - x0, y1 - y0)
        c = m.centroid
        return [geo.reproject(box(c.x - side / 2, c.y - side / 2, c.x + side / 2, c.y + side / 2), "EPSG:3035", "EPSG:4326")]
    from shapely.geometry import Point
    x0, y0, x1, y1 = inner.bounds
    pts = []
    for _ in range(400):
        if len(pts) >= n:
            break
        p = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
        if inner.contains(p) and all(p.distance(q) >= win_m for q in pts):
            pts.append(p)
    if not pts:
        pts = [inner.representative_point()]
    h = win_m / 2
    return [geo.reproject(box(p.x - h, p.y - h, p.x + h, p.y + h), "EPSG:3035", "EPSG:4326") for p in pts]


def poly_mask(poly, win: geo.Window) -> np.ndarray:
    from PIL import Image, ImageDraw
    g = geo.reproject(poly, "EPSG:4326", win.crs)
    gt = win.geotransform
    im = Image.new("L", (win.width, win.height), 0)
    d = ImageDraw.Draw(im)
    for part in getattr(g, "geoms", [g]):
        d.polygon([((x - gt[0]) / gt[1], (y - gt[3]) / gt[5]) for x, y in part.exterior.coords], fill=1)
        for hole in part.interiors:
            d.polygon([((x - gt[0]) / gt[1], (y - gt[3]) / gt[5]) for x, y in hole.coords], fill=0)
    return np.asarray(im, bool)


def row_direction(mask: np.ndarray) -> float | None:
    """direction of the module rows in degrees (0 = east–west, 90 = north–south) from the structure tensor of the mask"""
    m = mask.astype(np.float32)
    if m.sum() < 200:
        return None
    gy, gx = np.gradient(m)
    jxx, jyy, jxy = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
    if jxx + jyy < 1e-6:
        return None
    theta = 0.5 * math.degrees(math.atan2(2 * jxy, jxx - jyy))      # dominant gradient direction (0 = along x)
    rows = (theta + 90) % 180                                       # rows run perpendicular to the gradient
    return rows if rows <= 90 else 180 - rows                       # 0–90: 0 east–west, 90 north–south


def type_from(direction: float | None, share: float) -> str | None:
    if direction is None:
        return None
    if direction <= 30:
        return "fest_sued"
    if direction >= 60:
        return "fest_ost_west" if share >= 0.5 else "tracker"
    return None


def measure(det, src, poly, wins, res: float, debug: str | None = None) -> dict:
    """module share inside the polygon over the windows, row direction, type suggestion; `debug`: path prefix for an
    overlay image of the first window (photo, area outline, modules in red)"""
    items, masks = [], []
    for i, w in enumerate(wins):
        win = geo.window_around(w, src.crs, res, 0, 64)
        try:
            img = src.fetch(win)
        except Exception:                                               # noqa: BLE001 – one window less
            continue
        if sources.blank_fraction(img) > 0.5:
            continue
        pm = poly_mask(poly, win)
        if pm.sum() < 100:
            continue
        items.append((i, img))
        masks.append(pm)
    if not items:
        return {"fenster": 0}
    out = det.run(items)
    mod = tot = 0
    dirs = []
    if debug:
        from PIL import Image
        img = items[0][1].copy()
        mk0 = out[items[0][0]].mask.astype(bool)
        img[mk0] = (0.5 * img[mk0] + [127, 0, 0]).astype(np.uint8)
        edge = masks[0] ^ np.roll(masks[0], 1, 0) | masks[0] ^ np.roll(masks[0], 1, 1)
        img[edge] = [255, 255, 0]
        Image.fromarray(img).resize((300, 300)).save(debug + ".jpg", quality=85)
    for (i, _), pm in zip(items, masks):
        mk = out[i].mask.astype(bool) & pm
        mod += int(mk.sum())
        tot += int(pm.sum())
        d = row_direction(mk)
        if d is not None:
            dirs.append(d)
    share = mod / max(tot, 1)
    direction = statistics.median(dirs) if dirs else None
    return {"fenster": len(items), "anteil": round(share, 3), "reihen_grad": None if direction is None else round(direction),
            "typ": type_from(direction, share)}


def photo_ok(month: str | None, visible_from: str | None, before_2020: bool) -> bool | None:
    """photo shows the finished plant: month ≥ visible-from quarter + 3 months; None where either is unknown"""
    if not month:
        return None
    if before_2020:
        return month >= "2020-01"
    if not visible_from:
        return None
    y, m = int(visible_from[:4]), int(visible_from[5:7]) + 3
    if m > 12:
        y, m = y + 1, m - 12
    return month >= f"{y}-{m:02d}"


# -- calibration --------------------------------------------------------------------------------------------------------

def calibrate(rows: list[dict], ratios: dict[str, list[float]] | None = None) -> dict:
    """rows: {land, region, year, s2_ha, mwp} of search finds with a module area → MWp per S2 hectare by land × year group
    (median, p25–p75), per region where ≥ MIN_PAIRS_REGION pairs; ratios: land → [S2 area / OSM fence area]"""
    by: dict[tuple, list[float]] = {}
    for r in rows:
        g = year_group(r["year"])
        if not g or not r["s2_ha"] or r["s2_ha"] <= 0:
            continue
        d = r["mwp"] / r["s2_ha"]
        if not 0.1 <= d <= 3.5:                                         # broken pairs stay out
            continue
        by.setdefault((r["land"], "*", g), []).append(d)
        by.setdefault((r["land"], r["region"], g), []).append(d)
    tab = {}
    for (land, region, g), v in by.items():
        if len(v) < (MIN_PAIRS if region == "*" else MIN_PAIRS_REGION):
            continue
        q = statistics.quantiles(v, n=4) if len(v) >= 4 else [min(v), statistics.median(v), max(v)]
        tab.setdefault(land, {}).setdefault(region, {})[g] = {"median": round(statistics.median(v), 3),
                                                              "spanne": [round(q[0], 3), round(q[2], 3)], "n": len(v)}
    out = {"dichte_mwp_je_s2_ha": tab}
    if ratios:
        out["s2_zu_zaun"] = {land: {"median": round(statistics.median(v), 3), "n": len(v)} for land, v in ratios.items() if len(v) >= 5}
    return out


def lookup(cal: dict | None, land: str | None, region: str | None, year: int | None) -> tuple[float, float] | None:
    """(min, max) MWp per S2 hectare for a find, region before country; None without a group"""
    g = year_group(year)
    if not cal or not g:
        return None
    t = (cal.get("dichte_mwp_je_s2_ha") or {}).get(land or "") or {}
    v = (t.get(region or "") or {}).get(g) or (t.get("*") or {}).get(g)
    return tuple(v["spanne"]) if v else None


def cal_path(cfg: dict) -> str:
    from . import inventory
    return os.path.join(os.path.dirname(inventory.workdir(cfg, "x")), "ortho_kalibrierung.json")


def load_calibration(cfg: dict | None) -> dict | None:
    p = cal_path(cfg or {})
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def run_calibration(con, cfg: dict, log=print) -> dict:
    from . import capacity, history_q
    history_q.schema(con)
    c = capacity.conf(cfg)
    from .. import typology
    t = typology.settings({})
    rows = []
    for fid, land, region, ha, mod, typ, bq, v20, bj, fs in con.execute("""
        SELECT f.id, f.land, f.region, f.flaeche_zaun_m2 / 1e4, (f.quellen->'luftbild_modul'->>'modul_m2')::float, f.typ,
               q.bau_quartal, q.vor_2020, f.baujahr_schaetzung, f.first_seen
        FROM freiflaeche f LEFT JOIN ground_history_q q ON q.fid = f.id
        WHERE f.herkunft = 'suche' AND f.pruefstatus <> 'verworfen' AND (f.quellen->'luftbild_modul'->>'genutzt')::boolean""").fetchall():
        row = {"typ": typ, "flaeche_module_m2": mod, "bau_quartal": bq, "vor_2020": v20, "baujahr_schaetzung": bj, "first_seen": fs,
               "herkunft": "suche", "flaeche_zaun_m2": ha * 1e4}
        e = capacity.estimate(row, c, t)
        rows.append({"land": land, "region": region, "year": capacity.build_year(row, c), "s2_ha": ha,
                     "mwp": (e["kwp_min"] + e["kwp_max"]) / 2000})
    ratios: dict[str, list[float]] = {}
    for land, a_s2, a_fence in con.execute("""
        SELECT s.land, ST_Area(s.geom_zaun::geography), ST_Area(o.geom_zaun::geography)
        FROM freiflaeche s JOIN freiflaeche o ON o.id = substr(s.verwurf_grund, 9)
        WHERE s.herkunft = 'suche' AND s.verwurf_grund LIKE 'doppelt:%%' AND o.herkunft <> 'suche'""").fetchall():
        if a_fence:
            ratios.setdefault(land, []).append(a_s2 / a_fence)
    cal = calibrate(rows, ratios)
    cal["paare"] = len(rows)
    # module-area factor per country against a register (DE: MaStR): the segmentation over-reads the module area
    # (Brandenburg 20.12.2026: +31 %, start value 0.76 in ground_density.yml)
    fac: dict[str, list[float]] = {}
    for land, mod, kw, typ, bq, v20, bj, fs, z in con.execute("""
        SELECT f.land, (f.quellen->'luftbild_modul'->>'modul_m2')::float, u.kw, f.typ, q.bau_quartal, q.vor_2020,
               f.baujahr_schaetzung, f.first_seen, f.flaeche_zaun_m2
        FROM freiflaeche f JOIN (SELECT m.fid, sum(coalesce(r.brutto_kw, r.netto_kw)) kw FROM ground_register_match m
                                 JOIN ground_register r USING (source, unit_id) GROUP BY m.fid) u ON u.fid = f.id
        LEFT JOIN ground_history_q q ON q.fid = f.id
        WHERE f.pruefstatus <> 'verworfen' AND (f.quellen->'luftbild_modul'->>'genutzt')::boolean
          AND (f.quellen->'luftbild_modul'->>'anteil')::float >= 0.2""").fetchall():
        row = {"typ": typ, "flaeche_module_m2": mod, "bau_quartal": bq, "vor_2020": v20, "baujahr_schaetzung": bj, "first_seen": fs,
               "flaeche_zaun_m2": z, "herkunft": "bestand_osm"}
        e = capacity.estimate(row, dict(c, ortho_modul_faktor=1.0), t)
        mid = (e["kwp_min"] + e["kwp_max"]) / 2
        if mid > 0 and kw:
            fac.setdefault(land, []).append(kw / mid)
    cal["modul_faktor"] = {land: round(statistics.median(v), 3) for land, v in fac.items() if len(v) >= 15}
    for land, v in cal["modul_faktor"].items():
        log(f"Modulflächen-Faktor {land} gegen Register: {v:.2f} (n={len(fac[land])})")
    with open(cal_path(cfg), "w") as f:
        json.dump(cal, f, ensure_ascii=False, indent=1)
    for land, regs in cal["dichte_mwp_je_s2_ha"].items():
        for g, v in sorted((regs.get("*") or {}).items()):
            log(f"Kalibrierung {land} {g}: {v['median']:.2f} MWp je ha Sentinel-2-Fläche (Spanne {v['spanne'][0]:.2f}–{v['spanne'][1]:.2f}, n={v['n']})")
    for land, v in (cal.get("s2_zu_zaun") or {}).items():
        log(f"Sentinel-2-Fläche : OSM-Zaun {land}: {v['median']:.2f} (n={v['n']})")
    return cal


def training_candidates(con, region: str | None = None) -> list[dict]:
    """plants marked for a later training of the module segmentation: the photo shows the plant (confirmed or known plant,
    photo month not before the build) but the model sees few modules – mostly light, grey and thin-film modules"""
    w = ["(f.quellen->'luftbild_modul'->>'nachtrainieren')::boolean",
         "(f.pruefstatus IN ('manuell_geprueft', 'gegenprobe_bestaetigt') OR f.herkunft <> 'suche')", "f.pruefstatus <> 'verworfen'"]
    a: list = []
    if region:
        w.append("f.region = %s"); a.append(region)
    return [{"id": r[0], "region": r[1], "anteil": r[2], "monat": r[3], "quelle": r[4]} for r in con.execute(
        f"""SELECT f.id, f.region, (f.quellen->'luftbild_modul'->>'anteil')::float, f.quellen->'luftbild_modul'->>'monat',
                   f.quellen->'luftbild_modul'->>'quelle' FROM freiflaeche f WHERE {' AND '.join(w)} ORDER BY f.flaeche_zaun_m2 DESC""", a).fetchall()]


def photo_sources(poly, cc: str | None, q: dict, cat, fine):
    """orthophoto services for an area, best first, as (source, month or None): the home country's service, then every
    other service that covers the centre (an area near a border may lie in the neighbour's coverage). Poland goes through
    GUGiK's dated time source; looked up lazily, only when the services before it had no picture."""
    def pl():
        month, kind = q.get("luftbild_monat"), q.get("luftbild_quelle")
        if not month:
            month, kind = fine.newest_photo(poly)
        return (fine.time_source(kind or "std"), month) if month else None
    if cc == "PL":
        e = pl()
        if e:
            yield e
    c = poly.centroid
    alts = {a for x in cat.sources.values() for a in x.alt}
    for s in cat.candidates(c.x, c.y):
        if s.id in alts:
            continue
        if s.country == "PL":
            if cc != "PL":
                e = pl()
                if e:
                    yield e
        else:
            yield s, None


# -- job ----------------------------------------------------------------------------------------------------------------

def run(job, cfg: dict):
    """job kind 'ground_ortho': params regions (list), step (measure | calib | all), n (windows), max, redo, nur_leer (with redo:
    only areas that had no picture)"""
    from .. import runtime
    from . import capacity, fine, history_q, inventory, store
    p = job.params
    regs = p.get("regions") or [p.get("region") or cfg.get("ground_pilot")]
    steps = ["measure", "calib"] if (p.get("step") or "all") == "all" else [p["step"]]
    con = store.connect(cfg)
    store.migrate(con)
    history_q.schema(con)
    cat = runtime.catalog(cfg)
    # first test run (20.12.2026) wrote the module area into flaeche_module_m2: back out, measure again
    con.execute("""UPDATE freiflaeche SET flaeche_module_m2 = NULL, quellen = quellen - 'luftbild_modul'
                   WHERE quellen ? 'luftbild_modul' AND NOT quellen->'luftbild_modul' ? 'modul_m2'
                     AND (quellen->'luftbild_modul'->>'genutzt')::boolean AND geom_module IS NULL""")
    if p.get("debug_dir"):
        os.makedirs(p["debug_dir"], exist_ok=True)
    if "measure" in steps:
        det = runtime.detector(cfg)
        res = det.p.resolution_m
        n = int(p.get("n", N_WIN))
        for r in regs:
            cc = (inventory.regions(cfg).get(r) or {}).get("cc")
            rows = con.execute("""
                SELECT f.id, ST_AsBinary(f.geom_zaun), f.flaeche_zaun_m2, f.quellen, q.bau_quartal, q.vor_2020
                FROM freiflaeche f LEFT JOIN ground_history_q q ON q.fid = f.id
                WHERE f.region = %s AND f.pruefstatus <> 'verworfen'""" + ("" if p.get("redo") else " AND NOT f.quellen ? 'luftbild_modul'")
                               + (" AND f.quellen->'luftbild_modul'->>'grund' IN ('Luftbild leer', 'kein Luftbild')" if p.get("nur_leer") else "")
                               + " ORDER BY f.flaeche_zaun_m2 DESC", [r]).fetchall()
            rows = rows[: int(p["max"])] if p.get("max") else rows
            job.total, job.done = len(rows), 0
            job.log(f"{r}: Modulfläche aus Luftbildern für {len(rows)} Flächen ({n} Fenster à {WIN_M:.0f} m, {res} m/Pixel)")
            used = 0
            for fid, g, area, q, bq, v20 in rows:
                job.check_cancel()
                poly = wkb.loads(bytes(g))
                q = q or {}
                info: dict = {}
                try:
                    info = None
                    for src, month in photo_sources(poly, cc, q, cat, fine):
                        ok = photo_ok(month, bq, bool(v20))
                        if ok is False:
                            info = info or {"genutzt": False, "grund": "Luftbild älter als der Bau", "monat": month, "quelle": src.id}
                            continue
                        dbg = os.path.join(p["debug_dir"], fid) if p.get("debug_dir") else None
                        m = measure(det, src, poly, windows(poly, fid, n), res, dbg)
                        if not m.get("fenster"):
                            # no picture here: the area lies outside this service (a Brandenburg find across the Oder or
                            # in Saxony-Anhalt, 20.12.2026) – the next service that covers the point
                            info = info or {"genutzt": False, "grund": "Luftbild leer", "fenster": 0, "quelle": src.id}
                            continue
                        share = m.get("anteil") or 0
                        use = share >= MIN_SHARE
                        why = None
                        if not use:
                            why = "keine Module im Luftbild"
                            if not month and bq and bq >= "2023-01":
                                why = "Luftbild vermutlich älter als der Bau"         # date unknown, built recently (Rückschau)
                        info = dict(m, genutzt=use, monat=month, quelle=src.id, modul_m2=round(share * (area or 0)) if use else None,
                                    grund=why)
                        # photo shows the plant but the model sees few modules: light, grey or thin-film modules –
                        # kept on the fence method and marked for a later training (Christoph, 20.12.2026)
                        # (the training list takes only confirmed plants with a photo after the build: ortho.training_candidates)
                        if share < 0.2 and why != "Luftbild vermutlich älter als der Bau":
                            info["nachtrainieren"] = True
                        used += use
                        break
                    if info is None:
                        info = {"genutzt": False, "grund": "kein Luftbild"}
                except Exception as e:                                  # noqa: BLE001 – the next plant
                    if type(e).__name__ in ("Cancelled", "JobCancelled"):
                        raise
                    info = {"genutzt": False, "grund": f"Fehler: {type(e).__name__}"}
                con.execute("UPDATE freiflaeche SET quellen = quellen || jsonb_build_object('luftbild_modul', %s::jsonb) WHERE id = %s",
                            [json.dumps(info), fid])
                job.step()
            job.log(f"{r}: Modulfläche aus dem Luftbild für {used} von {len(rows)} Flächen übernommen")
    if "calib" in steps:
        run_calibration(con, cfg, job.log)
        for r in regs:
            job.log(f"{r}: {len(training_candidates(con, r))} Anlagen für späteres Training vorgemerkt (helle/graue/Dünnschicht-Module)")
        for r in regs:
            capacity.apply(con, r, cfg, job.log)
