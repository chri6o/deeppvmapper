"""How far does a satellite-only chain get towards "no false finds"? (decision Christoph, 17.12.2026: no aerial imagery,
measure first; docs/freiflaechen.md)

Over the Brandenburg comparison tiles (coarse_model eval + EarthPV runs) every find of the coarse search "two of three"
(Eurac, EarthPV ≥ 0.3, own model ≥ its threshold) that does not touch a known plant is followed through the stages:

1. register: a MaStR open-land unit within `ground_chain_register_m` (and in operation before the window ends) – most likely a
   real plant missing in OSM, so not a false find at all;
2. buildings: more than `ground_max_building_share` covered by OSM buildings (roofs, halls) – dropped;
3. second window: the same place is found again by "two of three" in a second, independent window (e.g. April–June) –
   finds seen only once are dropped (needs the comparison runs for that month);
4. what is left: candidates for the second check / for hand review.

Known plants (labels) go through stages 2 and 3 as well, to count what the chain would lose. Job kind 'ground_chain_eval';
results as summe.json and a table of every find (funde.csv) for the second-check model.
"""

from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

from . import coarse, coarse_model as cm, inventory, local_s2

EPV_THRESHOLD = 0.3


def unpack(z, key: str, h: int, w: int) -> np.ndarray:
    return np.unpackbits(z[key])[: h * w].reshape(h, w).astype(bool)


def vote(own_f: str, epv_f: str, own_thr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """two-of-three map, labels, validity and the three probabilities of one tile"""
    a, b = np.load(own_f), np.load(epv_f)
    h, w = (int(v) for v in a["shape"])
    eu = unpack(a, "eurac", h, w)
    po = np.where(a["prob"] < 255, a["prob"] / 250, 0)
    pe = np.where(b["prob"] < 255, b["prob"] / 250, 0)
    own = local_s2.opening(po >= own_thr).astype(bool)
    epv = local_s2.opening(pe >= EPV_THRESHOLD).astype(bool)
    v = (eu.astype(np.uint8) + own + epv) >= 2
    return v, a["lab"], unpack(a, "valid", h, w), {"eurac": eu, "eigen": po, "earthpv": pe}


def find_rows(v: np.ndarray, lab: np.ndarray, valid: np.ndarray, probs: dict, g: dict, min_px: int = 50) -> list[dict]:
    """one row per find (connected area ≥ min_px): known plant or not, polygon (WGS84), area, mean probabilities"""
    from scipy import ndimage
    lf, n = ndimage.label(v & valid)
    if not n:
        return []
    near = (lab == 1) | (lab == 255)
    t = g["transform"]
    aff, crs = (t.c, t.a, t.f, t.e), f"EPSG:{g['crs'].to_epsg()}"
    rows = []
    for i, sl in enumerate(ndimage.find_objects(lf), start=1):
        m = lf[sl] == i
        if m.sum() < min_px:
            continue
        full = np.zeros(v.shape, np.uint8)
        full[sl][m] = 1
        polys = coarse.polygons(full, aff, crs, min_px)
        if not polys:
            continue
        geom = max(polys, key=lambda p: p.area)
        rows.append({"geom": geom, "px": int(m.sum()), "bekannt": bool(near[sl][m].any()),
                     "p_eigen": round(float(probs["eigen"][sl][m].mean()), 3),
                     "p_earthpv": round(float(probs["earthpv"][sl][m].mean()), 3),
                     "eurac_anteil": round(float(probs["eurac"][sl][m].mean()), 3),
                     "kompakt": round(float(4 * np.pi * geom.area / max(geom.length, 1e-12) ** 2), 3)})
    return rows


def register_near(con, geoms: list, end: str, max_m: float) -> list[bool]:
    out = []
    for gm in geoms:
        r = con.execute("""SELECT 1 FROM ground_register WHERE source = 'mastr' AND geom IS NOT NULL
                             AND geom && ST_Expand(ST_GeomFromText(%s, 4326), 0.003)
                             AND ST_DWithin(geom::geography, ST_GeomFromText(%s, 4326)::geography, %s)
                             AND (start_date IS NULL OR start_date < %s) LIMIT 1""",
                        [gm.wkt, gm.wkt, max_m, end]).fetchone()
        out.append(r is not None)
    return out


def summarize(rows: list[dict]) -> dict:
    """counts along the chain, separately for finds at known plants and the others"""
    out = {}
    for known in (True, False):
        rs = [r for r in rows if r["bekannt"] == known]
        k = "bekannte_anlagen" if known else "fehlfunde"
        d = {"funde": len(rs)}
        if not known:
            d["davon_register"] = sum(r["register"] for r in rs)
            rs = [r for r in rs if not r["register"]]
            d["ohne_register"] = len(rs)
        d["davon_gebaeude"] = sum(r["gebaeude"] for r in rs)
        rs = [r for r in rs if not r["gebaeude"]]
        if any(r.get("zweitlauf") is not None for r in rs):
            d["davon_nur_einmal"] = sum(r.get("zweitlauf") is False for r in rs)
            rs = [r for r in rs if r.get("zweitlauf") is not False]
        d["bleiben"] = len(rs)
        d["bleiben_ha"] = round(sum(r["px"] for r in rs) / 100, 1)
        out[k] = d
    return out


def row_id(r: dict, region: str, month: str) -> str:
    c = r["geom"].centroid
    return f"ff-{region[:2]}-kette-{month.replace('-', '')}-{abs(round(c.x * 1e4))}-{abs(round(c.y * 1e4))}"


def phenology(rows: list[dict], start: str, end: str, cfg: dict, cancel=None) -> None:
    """NDVI over the months of [start, end) for each row and its ring (history_local: clearest scenes, 20 m): amplitude
    (90th − 10th percentile of the monthly values), mean, amplitude of the ring. Fields swing with the crop, PV hardly."""
    from . import history, history_local
    from .rerank import geometries
    groups = history.spatial_groups([(i, r["geom"]) for i, r in enumerate(rows)],
                                    float(cfg.get("ground_history_local_cell_km", 20)), 60)
    for grp in groups:
        if cancel:
            cancel()
        js = json.loads(history_local.group_series(geometries(grp), start, end, cfg, cancel))
        for k, (i, _) in enumerate(grp):
            vals = {"zaun": [], "ring": []}
            for mon in sorted(js):
                for part, j in (("zaun", 2 * k), ("ring", 2 * k + 1)):
                    b = js[mon][j]
                    if b and b[0] is not None and (b[3] + b[2]) > 0:
                        vals[part].append((b[3] - b[2]) / (b[3] + b[2]))
            for part, v in vals.items():
                if len(v) >= 4:
                    a = np.array(v)
                    rows[i][f"ndvi_amp_{part}"] = round(float(np.percentile(a, 90) - np.percentile(a, 10)), 3)
                    rows[i][f"ndvi_mittel_{part}"] = round(float(a.mean()), 3)
            rows[i]["ndvi_monate"] = len(vals["zaun"])


def review_rows(rows: list[dict], region: str, month: str, name: str) -> list[dict]:
    """the false finds left after the chain as blind sample rows for the review list (Christoph, 18.12.2026: check all)"""
    import hashlib
    from .. import geo
    left = [r for r in rows if not r["bekannt"] and not r["register"] and not r["gebaeude"] and r.get("zweitlauf") is not False]
    left.sort(key=lambda r: hashlib.md5(r["geom"].wkt.encode()).hexdigest())
    out = []
    for nr, r in enumerate(left, 1):
        q = {"kette": {k: r[k] for k in ("p_eigen", "p_earthpv", "eurac_anteil", "kompakt", "px")} | {"monat": month},
             "stichprobe": {"name": name, "nr": nr, "weg": "kette"}}
        out.append({"id": row_id(r, region, month),
                    "land": region[:2].upper(), "region": region, "geom_zaun": r["geom"],
                    "flaeche_zaun_m2": round(geo.ground_area_m2(r["geom"])), "first_seen": month + "-01", "status": "in_betrieb",
                    "typ": "unbekannt", "methode": "s2_polygon", "konfidenz": 0.5, "pruefstatus": "kandidat",
                    "herkunft": "suche", "split": inventory.split_of(r["geom"]), "quellen": q, "zeitreihe": {month: {"s2": 1.0}}})
    return out


REOPEN_REASONS = ("manuell:acker", "manuell:brache", "manuell:wiese")


def reopen(con, old: str, new: str, reasons=REOPEN_REASONS) -> list[str]:
    """hand rejections of a sample back into the review list under a new sample name, the first decision kept in
    quellen.erstpruefung (Christoph, 18.12.2026: fields rejected on outdated map backgrounds, check again on Sentinel-2)"""
    ids = [r[0] for r in con.execute(
        "SELECT id FROM freiflaeche WHERE quellen->'stichprobe'->>'name' = %s AND verwurf_grund = ANY(%s) ORDER BY md5(id)",
        [old, list(reasons)]).fetchall()]
    for nr, fid in enumerate(ids, 1):
        con.execute("""UPDATE freiflaeche SET
            quellen = quellen || jsonb_build_object('erstpruefung', jsonb_build_object('status', pruefstatus, 'grund', verwurf_grund),
                                                    'stichprobe', jsonb_build_object('name', %s::text, 'nr', %s::int, 'weg', 'feld')),
            historie = coalesce(historie, '[]'::jsonb) || jsonb_build_array(jsonb_build_object('aktion', 'neupruefung',
                                'von', verwurf_grund, 'am', now()::text)),
            pruefstatus = 'kandidat', verwurf_grund = NULL, updated_at = now() WHERE id = %s""", [new, nr, fid])
    return ids


def run(job, cfg: dict):
    """params: region (de-brandenburg), month (2026-09), month2 (second window, e.g. 2026-06), model (own, .joblib),
    earthpv_version (v28), review (name of a blind sample: the remaining false finds go into the review list),
    merkmale (true: Overture building share for every find; NDVI course of the past 12 months for the remaining false
    finds and up to `n_bekannt` known plants)"""
    from . import store
    from shapely.strtree import STRtree
    p = job.params
    if p.get("neupruefung"):                    # {"von": old sample, "nach": new sample}
        from shapely import wkb
        from . import s2chip
        con = store.connect(cfg)
        ids = reopen(con, p["neupruefung"]["von"], p["neupruefung"]["nach"])
        job.total, job.done = len(ids), 0
        job.log(f"Neuprüfung: {len(ids)} Funde wieder offen als Stichprobe „{p['neupruefung']['nach']}“; Sentinel-2-Ausschnitte vorbereiten")
        for fid in ids:
            job.check_cancel()
            g = wkb.loads(bytes(con.execute("SELECT ST_AsBinary(geom_zaun) FROM freiflaeche WHERE id = %s", [fid]).fetchone()[0]))
            for w in s2chip.WHENS:
                try:
                    s2chip.get(cfg, fid, g, w)
                except Exception as e:                                      # noqa: BLE001
                    job.log(f"{fid} {w}: {type(e).__name__}: {str(e)[:120]}")
            job.step()
        return
    region, month, month2 = p.get("region") or "de-brandenburg", p.get("month") or "2026-09", p.get("month2")
    name = p.get("model") or "grob-s1s2-v2-2026-12-05.joblib"
    ev = os.path.join(os.path.dirname(inventory.workdir(cfg, "x")), "coarse_model")

    def dirs(mon):
        return (os.path.join(ev, mon, "eval", name.replace(".joblib", "")),
                os.path.join(ev, mon, "eval", "earthpv-" + (p.get("earthpv_version") or "v28")))
    own_d, epv_d = dirs(month)
    own_thr = float(p.get("threshold") or cm.load(name, cfg)["threshold"])
    _, end = coarse.window(month)
    con = store.connect(cfg)
    rd = inventory.workdir(cfg, region)
    tiles = {t["id"]: t for t in coarse.tiles(inventory.read_poly(open(os.path.join(rd, "region.poly")).read()),
                                             float(cfg.get("ground_tile_km", 20)))}
    files = sorted(f for f in glob.glob(os.path.join(own_d, f"{region}_*.npz"))
                   if os.path.exists(os.path.join(epv_d, os.path.basename(f))))
    job.total, job.done = len(files), 0
    job.log(f"Kette ohne Luftbild: {len(files)} Kacheln {region} {month}" + (f", Zweitlauf {month2}" if month2 else ""))
    pbf = inventory.region_pbf(rd)
    out_d = os.path.join(ev, month, "kette")
    os.makedirs(out_d, exist_ok=True)
    max_share = float(cfg.get("ground_max_building_share", 0.2))
    all_rows = []
    feats = bool(p.get("merkmale"))
    if feats:
        from . import overture
        release = p.get("overture_release") or overture.latest_release()
        ocon = overture.connect()
        job.log(f"Merkmale: Overture {release}, NDVI-Jahresgang")
    for f in files:
        job.check_cancel()
        tid = os.path.basename(f)[len(region) + 1:-4]
        g = local_s2.grid(tiles[tid]["bbox"])
        v, lab, valid, probs = vote(f, os.path.join(epv_d, os.path.basename(f)), own_thr)
        rows = find_rows(v, lab, valid, probs, g)
        if rows:
            geoms = [r["geom"] for r in rows]
            for r, hit in zip(rows, register_near(con, geoms, end, float(cfg.get("ground_chain_register_m", 100)))):
                r["register"] = hit
            bld = inventory.extract_buildings(pbf, os.path.join(out_d, "osm", tid), geoms) if pbf else []
            tree = STRtree(bld) if bld else None
            for r in rows:
                r["gebaeude"] = inventory.building_share(r["geom"], bld, tree) > max_share
            if feats:
                ob = overture.buildings(tiles[tid]["bbox"], release, os.path.join(out_d, "overture", release, tid + ".npz"), ocon)
                otree = STRtree(ob) if ob else None
                for r in rows:
                    r["ov_gebaeude"] = round(inventory.building_share(r["geom"], ob, otree), 3)
                    r["gebaeude"] = r["gebaeude"] or r["ov_gebaeude"] > max_share     # OSM or Overture (98.7 % in BB)
            if month2:
                o2, e2 = dirs(month2)
                f2o, f2e = os.path.join(o2, os.path.basename(f)), os.path.join(e2, os.path.basename(f))
                if os.path.exists(f2o) and os.path.exists(f2e):
                    v2, *_ = vote(f2o, f2e, own_thr)
                    for r in rows:
                        m = coarse.raster_mask(r["geom"], v2.shape, (g["transform"].c, g["transform"].a, g["transform"].f,
                                                                     g["transform"].e), f"EPSG:{g['crs'].to_epsg()}")
                        r["zweitlauf"] = bool((v2 & (m > 0)).any())
            for r in rows:
                r["kachel"] = tid
        all_rows += rows
        job.step(kacheln=1)
    if feats and p.get("jahresgang", True):
        rng = np.random.default_rng(0)
        rest = [r for r in all_rows if not r["bekannt"] and not r["register"] and not r["gebaeude"]]
        known = [r for r in all_rows if r["bekannt"] and not r["gebaeude"]]
        known = [known[i] for i in rng.choice(len(known), min(int(p.get("n_bekannt", 300)), len(known)), replace=False)]
        y, m = (int(v) for v in end[:7].split("-"))
        job.log(f"NDVI-Jahresgang: {len(rest)} übrige Funde und {len(known)} bekannte Anlagen")
        phenology(rest + known, f"{y - 1}-{m:02d}-01", end, cfg, job.check_cancel)
    s = summarize(all_rows)
    json.dump(s, open(os.path.join(out_d, "summe.json"), "w"), indent=1)
    keys = ["kachel", "bekannt", "register", "gebaeude", "zweitlauf", "px", "p_eigen", "p_earthpv", "eurac_anteil", "kompakt",
            "ov_gebaeude", "ndvi_amp_zaun", "ndvi_mittel_zaun", "ndvi_amp_ring", "ndvi_mittel_ring", "ndvi_monate"]
    with open(os.path.join(out_d, "funde.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys + ["lon", "lat", "id"])
        for r in all_rows:
            c = r["geom"].centroid
            w.writerow([r.get(k) for k in keys] + [round(c.x, 5), round(c.y, 5), row_id(r, region, month)])
    for k, d in s.items():
        job.log(f"{k}: " + ", ".join(f"{a} {b}" for a, b in d.items()))
    if p.get("review"):
        from . import store
        rr = review_rows(all_rows, region, month, p["review"])
        store.upsert(con, rr)
        job.log(f"Prüfliste: {len(rr)} Funde als Stichprobe „{p['review']}“ (blind) – im Prüfdialog unter dieser Stichprobe")
