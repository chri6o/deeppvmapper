"""Extend found areas to the whole module field, trainable (decisions Christoph, 20.12.2026).

The Sentinel-2 search often only marks the core of a module field. This step proposes the full field, the reviewer can
take the proposal or correct its corners in the review dock, and every saved correction becomes a training example, so that
the proposal learns to need no correction.

Per area (job kind 'ground_extend', CPU lane):
1. `features`: a window of at least 2.4 km around the area (EarthPV needs 224 px); per 10-m pixel: Eurac (0/1), EarthPV
   probability, own Sentinel-1/-2 model probability, NDVI, blue, SWIR, signed distance to the area (m). Cached as
   `<ground>/extend/<fid>.npz` for training.
2. `propose`: with a trained model (`extend.joblib`) its probability ≥ threshold; without one the chain's rule "two of
   three at their thresholds". Only pixels connected to the area and within
   `max_m` of it; holes closed; minus buildings is left to the review. → `quellen.erweiterung` (GeoJSON, ha before/after).
3. `train`: labels from saved geometries (`ground_extend_label`): pixels inside the final area 1, outside within `max_m` 0;
   histogram gradient boosting, threshold for the best F1 on a held-out fifth of the areas.

Saving a geometry (`apply_geometry`) never counts anything twice: the new outline is cut at all other areas and becomes the area's
outline; the added part is noted in quellen.teile, and the quarterly retrospective splits it off as its own construction phase
(`<fid>-a<n>`, quellen.bauabschnitt_von, own build quarter and capacity) only if it was built later (history_q.split_parts).
"""

from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np

FEATURES = ["eurac", "earthpv", "eigen", "ndvi", "blau", "swir", "abstand_m"]
MAX_M = 300
MIN_SIDE_M = 2400
MIN_PHASE_M2 = 2000
MIN_PART_M2 = 500


def schema(con):
    con.execute("""CREATE TABLE IF NOT EXISTS ground_extend_label (
        id bigserial PRIMARY KEY, fid text NOT NULL, geom_alt geometry(MultiPolygon, 4326), geom_vorschlag geometry(MultiPolygon, 4326),
        geom_neu geometry(MultiPolygon, 4326) NOT NULL, quelle text, created timestamptz NOT NULL DEFAULT now())""")


def workdir(cfg: dict) -> str:
    from . import inventory
    d = os.path.join(os.path.dirname(inventory.workdir(cfg, "x")), "extend")
    os.makedirs(d, exist_ok=True)
    return d


def window_bbox(poly, min_side_m: float = MIN_SIDE_M, max_m: float = MAX_M) -> list:
    """WGS84 bbox: the area plus max_m, at least min_side_m wide and high"""
    from .. import geo
    m = geo.reproject(poly, "EPSG:4326", "EPSG:3035")
    x0, y0, x1, y1 = m.bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw = max((x1 - x0) / 2 + max_m, min_side_m / 2)
    hh = max((y1 - y0) / 2 + max_m, min_side_m / 2)
    from shapely.geometry import box
    b = geo.reproject(box(cx - hw, cy - hh, cx + hw, cy + hh), "EPSG:3035", "EPSG:4326").bounds
    return list(b)


def rasterize(poly, g: dict) -> np.ndarray:
    from rasterio.features import rasterize as rz
    from .. import geo
    p = geo.reproject(poly, "EPSG:4326", f"EPSG:{g['crs'].to_epsg()}")
    return rz([(p, 1)], out_shape=(g["height"], g["width"]), transform=g["transform"], fill=0, dtype="uint8",
              all_touched=True).astype(bool)


def signed_distance(inside: np.ndarray, res: float = 10.0) -> np.ndarray:
    from scipy import ndimage
    out = ndimage.distance_transform_edt(~inside) * res
    inn = ndimage.distance_transform_edt(inside) * res
    return np.where(inside, -inn, out).astype(np.float32)


def pixel_features(poly, start: str, end: str, cfg: dict, cancel=None) -> tuple[dict, np.ndarray, np.ndarray]:
    """(grid, features (k, h, w) float32, inside mask)"""
    from . import coarse_model, earthpv, local_s2
    bbox = window_bbox(poly)
    g = local_s2.grid(bbox)
    local_s2.set_source(cfg)
    med, info = local_s2.s2_median(g, bbox, start, end, cfg, cancel, keep_epv=12)
    eu = local_s2.eurac(med, cfg).astype(np.float32)
    m = coarse_model.load(cfg.get("ground_kette_model") or "grob-s1s2-v2-2026-12-05.joblib", cfg)
    feat, _, _ = coarse_model.stack(g, bbox, start, end, cfg, med, cancel)
    own = np.nan_to_num(coarse_model.predict_proba(m, feat)).astype(np.float32) / max(float(m["threshold"]), 1e-3)
    pe = np.nan_to_num(earthpv.predict(info.pop("earthpv_komposit"), cfg)).astype(np.float32)
    b = local_s2.BANDS
    red, nir, blue, swir = (med[b.index(k)] for k in ("red", "nir", "blue", "swir16"))
    ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
    inside = rasterize(poly, g)
    F = np.stack([eu, pe, own, ndvi, blue, swir, signed_distance(inside)]).astype(np.float32)
    return g, F, inside


def rule_mask(F: np.ndarray) -> np.ndarray:
    """the chain's own vote (two of three at their thresholds: 97–99 % of its finds real) – first test 20.12.2026: one of
    three with lowered thresholds grew areas up to 2.6-fold, into neighbouring fields"""
    eu, pe, own = F[0] > 0.5, F[1] >= 0.3, F[2] >= 1.0
    return (eu.astype(np.uint8) + pe + own) >= 2


def propose_mask(F: np.ndarray, inside: np.ndarray, model=None, max_m: float = MAX_M) -> np.ndarray:
    """the area plus the connected candidate pixels within max_m, holes closed"""
    from scipy import ndimage
    if model is not None:
        k, h, w = F.shape
        X = np.nan_to_num(F.reshape(k, -1).T)
        cand = (model["clf"].predict_proba(X)[:, 1] >= model["threshold"]).reshape(h, w)
    else:
        cand = rule_mask(F)
    cand &= F[-1] <= max_m
    lab, _ = ndimage.label(cand | inside)
    keep = np.unique(lab[inside])
    keep = keep[keep > 0]
    out = np.isin(lab, keep) | inside
    out = ndimage.binary_closing(out, iterations=2) | inside
    return ndimage.binary_fill_holes(out)


def mask_to_poly(mask: np.ndarray, g: dict, simplify_m: float = 5.0):
    """largest-first union of the mask's polygons in WGS84"""
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union
    from .. import geo
    parts = [shape(s) for s, v in shapes(mask.astype(np.uint8), mask=mask, transform=g["transform"]) if v == 1]
    if not parts:
        return None
    u = unary_union(parts).simplify(simplify_m)
    return geo.reproject(u, f"EPSG:{g['crs'].to_epsg()}", "EPSG:4326")


def save_features(cfg: dict, fid: str, g: dict, F: np.ndarray, inside: np.ndarray):
    np.savez_compressed(os.path.join(workdir(cfg), fid + ".npz"), F=F.astype(np.float16), inside=inside,
                        transform=np.array(list(g["transform"])[:6]), epsg=g["crs"].to_epsg(), shape=np.array(inside.shape))


def load_features(cfg: dict, fid: str):
    import rasterio
    f = os.path.join(workdir(cfg), fid + ".npz")
    if not os.path.exists(f):
        return None
    z = np.load(f)
    h, w = (int(v) for v in z["shape"])
    g = dict(crs=rasterio.crs.CRS.from_epsg(int(z["epsg"])), transform=rasterio.Affine(*z["transform"]), width=w, height=h)
    return g, z["F"].astype(np.float32), z["inside"]


def load_model(cfg: dict):
    import joblib
    f = os.path.join(workdir(cfg), "extend.joblib")
    return joblib.load(f) if os.path.exists(f) else None


# -- saving a geometry: cut at the others, added part as its own construction phase ------------------------------------

def adopt_areas(con, fid: str, ids: list) -> int:
    """neighbouring areas taken into this outline in the editor (double-click on a yellow outline): merged into `fid` – they
    leave the list as 'doppelt:<fid>', the better review status goes over to `fid` (as store.dedupe)"""
    n = 0
    for oid in ids or []:
        if oid == fid:
            continue
        r = con.execute(f"SELECT {store_rank()} FROM freiflaeche WHERE id = %s AND pruefstatus <> 'verworfen'", [oid]).fetchone()
        if not r:
            continue
        mine = con.execute(f"SELECT {store_rank()} FROM freiflaeche WHERE id = %s", [fid]).fetchone()[0]
        if r[0] > mine:
            con.execute("""UPDATE freiflaeche SET pruefstatus = (SELECT pruefstatus FROM freiflaeche WHERE id = %s), verwurf_grund = NULL
                           WHERE id = %s""", [oid, fid])
        con.execute("""UPDATE freiflaeche SET pruefstatus = 'verworfen', verwurf_grund = %s, updated_at = now(),
                         historie = historie || %s::jsonb WHERE id = %s""",
                    [f"doppelt:{fid}"[:200], json.dumps([{"aktion": "discard", "von": "editor", "notiz": f"in {fid} übernommen"}]), oid])
        n += 1
    return n


def store_rank() -> str:
    from . import store
    return store.RANK_SQL


def apply_geometry(con, fid: str, geom, proposal=None, source: str = "hand", adopt: list | None = None) -> dict:
    """all or nothing: a refused outline leaves merges and labels untouched"""
    with con.transaction():
        return _apply_geometry(con, fid, geom, proposal, source, adopt)


def _apply_geometry(con, fid: str, geom, proposal=None, source: str = "hand", adopt: list | None = None) -> dict:
    """new outline of area `fid` (WGS84 shapely). Returns {id, kept_m2, phase_id, phase_m2, cut_m2, merged}.
    Duplicates of the area are merged into it first (20.12.2026: an unmerged review row of the chain lay exactly on the find, the
    cut at "other areas" removed everything – "the new area no longer covers the old one"); `adopt`: neighbours taken in."""
    from shapely import wkb
    from shapely.geometry import MultiPolygon, mapping
    schema(con)
    reg = con.execute("SELECT region FROM freiflaeche WHERE id = %s", [fid]).fetchone()
    if reg is None:
        raise KeyError(fid)
    # duplicates of the edited area go into it – the reviewer works on this area, it stays (20.12.2026: the region-wide merge
    # kept the chain's review row instead, the edited find vanished from the list as "doppelt")
    # duplicates: overlap above 30 % of the smaller one, with the area's present outline or with the new one
    dups = [r[0] for r in con.execute("""
        WITH g AS (SELECT geom_zaun AS g FROM freiflaeche WHERE id = %s UNION ALL SELECT ST_GeomFromWKB(%s, 4326))
        SELECT DISTINCT b.id FROM g JOIN freiflaeche b ON b.id <> %s AND b.geom_zaun && g.g
          AND b.pruefstatus <> 'verworfen' AND ST_Intersects(g.g, b.geom_zaun) AND ST_Area(g.g::geography) > 0
          AND ST_Area(ST_Intersection(g.g, b.geom_zaun)::geography)
              > 0.3 * LEAST(ST_Area(g.g::geography), ST_Area(b.geom_zaun::geography))""", [fid, geom.wkb, fid]).fetchall()]
    # (any region: the inventories of neighbouring voivodeships overlap at the border – 20.12.2026 an OSM fence of
    # Kujawsko-Pomorskie lay over a find in Wielkopolskie, was not merged and the cut emptied the find)
    # a duplicate is the same plant: its outline goes into the new one, nothing of it is lost
    if dups:
        dg = con.execute("SELECT ST_AsBinary(ST_Union(geom_zaun)) FROM freiflaeche WHERE id = ANY(%s)", [dups]).fetchone()[0]
        geom = geom.union(wkb.loads(bytes(dg))).buffer(0)
    merged = adopt_areas(con, fid, dups + list(adopt or []))
    row = con.execute("""SELECT ST_AsBinary(geom_zaun), land, region, herkunft, pruefstatus, typ, first_seen
                         FROM freiflaeche WHERE id = %s""", [fid]).fetchone()
    if row is None:
        raise KeyError(fid)
    old = wkb.loads(bytes(row[0]))
    others = con.execute("""SELECT ST_AsBinary(ST_Union(geom_zaun)) FROM freiflaeche
                            WHERE id <> %s AND pruefstatus <> 'verworfen' AND geom_zaun && ST_Expand(ST_GeomFromWKB(%s, 4326), 0.01)""",
                         [fid, geom.wkb]).fetchone()[0]
    new = geom.buffer(0)
    cut = 0.0
    if others:
        o = wkb.loads(bytes(others))
        cut = _area(new.intersection(o)) if new.intersects(o) else 0.0
        new = new.difference(o)
    keep = old.intersection(new).buffer(0)
    add = new.difference(old).buffer(0)
    if new.is_empty or _area(new) < 0.5 * max(_area(geom), 1):
        # never let the cut at neighbours swallow the outline: that is a neighbour to take over, not to cut
        raise ValueError("Der neue Umriss liegt zum größten Teil in Nachbarflächen. Nachbarfläche im Editor per Doppelklick übernehmen "
                         "oder den Umriss ändern – nichts gespeichert.")
    if keep.is_empty:                                           # drawn somewhere else: the outline moves, no construction phase
        keep, add = new, new.difference(new)
    mp = lambda g: g if g.geom_type == "MultiPolygon" else MultiPolygon([p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon"])  # noqa: E731
    con.execute("""INSERT INTO ground_extend_label (fid, geom_alt, geom_vorschlag, geom_neu, quelle)
                   VALUES (%s, ST_GeomFromWKB(%s, 4326), ST_GeomFromWKB(%s, 4326), ST_GeomFromWKB(%s, 4326), %s)""",
                [fid, mp(old).wkb, mp(proposal).wkb if proposal is not None else None, mp(new).wkb, source])
    full = keep.union(add).buffer(0) if not add.is_empty else keep
    a = _area(add) if not add.is_empty else 0
    con.execute("""UPDATE freiflaeche SET geom_zaun = ST_GeomFromWKB(%s, 4326), flaeche_zaun_m2 = ST_Area(ST_GeomFromWKB(%s, 4326)::geography),
                     quellen = quellen - 'erweiterung', updated_at = now() WHERE id = %s""", [mp(full).wkb, mp(full).wkb, fid])
    if a >= MIN_PART_M2:
        # the added part stays in the area; the retrospective dates it on its own and splits it off as a construction phase
        # only if it was built later (decision Christoph 20.12.2026; history_q.split_parts)
        part = {"geojson": mapping(mp(add)), "m2": round(a), "zeit": dt.datetime.now().isoformat(timespec="seconds"), "status": "offen"}
        con.execute("""UPDATE freiflaeche SET quellen = jsonb_set(quellen, '{teile}', coalesce(quellen->'teile', '[]'::jsonb) || %s::jsonb)
                       WHERE id = %s""", [json.dumps([part]), fid])
    return {"id": fid, "kept_m2": round(_area(full)), "added_m2": round(a), "cut_m2": round(cut), "phase_id": None, "phase_m2": 0,
            "merged": merged, "pruefstatus": con.execute("SELECT pruefstatus FROM freiflaeche WHERE id = %s", [fid]).fetchone()[0]}


def _area(g) -> float:
    from .. import geo
    return geo.ground_area_m2(g)


# -- training -----------------------------------------------------------------------------------------------------------

def training_pixels(cfg: dict, con, per_area: int = 4000, seed: int = 0):
    """(X, y, groups) from the saved geometries whose features are cached"""
    from shapely import wkb
    schema(con)
    rng = np.random.default_rng(seed)
    X, y, grp = [], [], []
    rows = con.execute("""SELECT DISTINCT ON (fid) fid, ST_AsBinary(geom_neu) FROM ground_extend_label ORDER BY fid, created DESC""").fetchall()
    for k, (fid, gb) in enumerate(rows):
        got = load_features(cfg, fid)
        if not got:
            continue
        g, F, _ = got
        final = rasterize(wkb.loads(bytes(gb)), g)
        near = (F[-1] <= MAX_M) | final
        idx = np.flatnonzero(near.ravel())
        if len(idx) > per_area:
            idx = rng.choice(idx, per_area, replace=False)
        k_, h, w = F.shape
        X.append(np.nan_to_num(F.reshape(k_, -1).T[idx]))
        y.append(final.ravel()[idx].astype(np.uint8))
        grp.append(np.full(len(idx), k))
    if not X:
        return None
    return np.concatenate(X), np.concatenate(y), np.concatenate(grp)


def train(cfg: dict, con, log=print) -> dict | None:
    from sklearn.ensemble import HistGradientBoostingClassifier
    import joblib
    data = training_pixels(cfg, con)
    if data is None or len(np.unique(data[2])) < 10:
        log("Erweiterung: noch zu wenige gespeicherte Korrekturen (mindestens 10 Flächen) – Vorschläge weiter nach Regel")
        return None
    X, y, grp = data
    test = grp % 5 == 0
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0).fit(X[~test], y[~test])
    p = clf.predict_proba(X[test])[:, 1] if test.any() else clf.predict_proba(X)[:, 1]
    yt = y[test] if test.any() else y
    best = (0.0, 0.5)
    for t in np.arange(0.2, 0.85, 0.05):
        tp = ((p >= t) & (yt == 1)).sum(); fp = ((p >= t) & (yt == 0)).sum(); fn = ((p < t) & (yt == 1)).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        best = max(best, (f1, float(t)))
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0).fit(X, y)
    m = {"clf": clf, "threshold": best[1], "f1_test": round(best[0], 3), "flaechen": int(len(np.unique(grp)))}
    joblib.dump(m, os.path.join(workdir(cfg), "extend.joblib"))
    log(f"Erweiterung: Modell aus {m['flaechen']} korrigierten Flächen, F1 (Testfünftel) {m['f1_test']:.2f}, Schwelle {m['threshold']:.2f}")
    return m


# -- job ----------------------------------------------------------------------------------------------------------------

def run(job, cfg: dict):
    """job kind 'ground_extend': params region, step (propose | train | all), ids, month (scan window), max, only ('kandidat'
    default: open and confirmed search finds; 'alle')"""
    from shapely import wkb
    from shapely.geometry import mapping
    from . import coarse, store
    p = job.params
    con = store.connect(cfg)
    store.migrate(con)
    schema(con)
    steps = ["train", "propose"] if (p.get("step") or "propose") == "all" else [p.get("step") or "propose"]
    if "train" in steps:
        train(cfg, con, job.log)
    if "propose" not in steps:
        return
    start, end = coarse.window(p.get("month") or cfg.get("ground_extend_month") or "2026-09")
    model = load_model(cfg)
    w = ["pruefstatus <> 'verworfen'", "region = %s"]
    a: list = [p.get("region") or cfg.get("ground_pilot")]
    if p.get("ids"):
        w.append("id = ANY(%s)"); a.append(p["ids"])
    elif p.get("only", "kandidat") == "kandidat":
        w.append("herkunft = 'suche' AND id NOT LIKE '%%-a%%'")
    if not p.get("redo"):
        w.append("NOT quellen ? 'erweiterung'")
    rows = con.execute(f"SELECT id, ST_AsBinary(geom_zaun), flaeche_zaun_m2 FROM freiflaeche WHERE {' AND '.join(w)} "
                       "ORDER BY flaeche_zaun_m2 DESC", a).fetchall()
    rows = rows[: int(p["max"])] if p.get("max") else rows
    job.total, job.done = len(rows), 0
    job.log(f"Erweiterungsvorschläge für {len(rows)} Flächen ({'Modell' if model else 'Regel'}, Fenster {start} – {end})")
    n_big = 0
    for fid, gb, area in rows:
        job.check_cancel()
        poly = wkb.loads(bytes(gb))
        try:
            got = load_features(cfg, fid)
            if got is None:
                g, F, inside = pixel_features(poly, start, end, cfg, job.check_cancel)
                save_features(cfg, fid, g, F, inside)
            else:
                g, F, inside = got
            mk = propose_mask(F, inside, model)
            prop = mask_to_poly(mk, g)
            if prop is None:
                continue
            ha_new = _area(prop) / 1e4
            grow = ha_new / max((area or 1) / 1e4, 1e-6)
            n_big += grow >= 1.2
            info = {"geojson": mapping(prop), "ha_alt": round((area or 0) / 1e4, 2), "ha_neu": round(ha_new, 2),
                    "modell": "modell" if model else "regel"}
            con.execute("UPDATE freiflaeche SET quellen = quellen || jsonb_build_object('erweiterung', %s::jsonb) WHERE id = %s",
                        [json.dumps(info), fid])
        except Exception as e:                                          # noqa: BLE001 – the next area
            if type(e).__name__ in ("Cancelled", "JobCancelled"):
                raise
            job.log(f"{fid}: {type(e).__name__}: {str(e)[:150]}")
        job.step()
    job.log(f"Fertig: {n_big} Flächen würden um mindestens 20 % wachsen")
