"""Global Renewables Watch (Microsoft / Planet, docs/freiflaechen.md › Bestand): ground-mounted PV detected on PlanetScope
mosaics 2017Q4–2024Q2, with construction quarter. A third baseline source next to OSM and TZ-SAM, independent of the
Sentinel-2 coarse search, so it can confirm search finds and give Poland positive labels for the second check.

The GeoPackage (`solar_all_<quarter>_v1.gpkg`, EPSG:3857, about 400 MB) is downloaded once from the GitHub release into
<ground_dir>/grw/; a newer file dropped there by hand wins (newest file is used). Repository licence MIT.

1. `load`: the polygons inside the region outline → table ground_grw (WGS84, construction year and quarter).
2. `annotate`: every plant and search find overlapping a GRW polygon by more than 30 % of the smaller area gets
   `quellen.grw = {jahr, quartal, version}`; the Luftbild check (fine.decide) and the review list use it.
3. Labels for the second check: `rerank.labels` takes GRW polygons built before the scan window as positives where no
   register exists (Poland). GRW gives no negatives: it ends in 2024Q2 and misses small plants.
"""

from __future__ import annotations

import glob
import os

from shapely import wkb
from shapely.ops import transform

from . import inventory, store

OVERLAP = 0.3
GRW_URL = "https://github.com/microsoft/global-renewables-watch/releases/download/v1.0/solar_all_2024q2_v1.gpkg"


def schema(con):
    con.execute("""
      CREATE TABLE IF NOT EXISTS ground_grw (
        region   text NOT NULL,
        fid      bigint NOT NULL,                 -- feature id in the GeoPackage
        version  text NOT NULL,                   -- file name
        geom     geometry(MultiPolygon,4326) NOT NULL,
        jahr     smallint,
        quartal  smallint,
        landcover_2018 text,
        area_m2  real,
        PRIMARY KEY (region, fid))""")
    con.execute("CREATE INDEX IF NOT EXISTS ground_grw_geom ON ground_grw USING gist(geom)")


def grw_file(cfg: dict, download: bool = True, log=print) -> str | None:
    base = os.path.join(cfg.get("ground_dir") or os.path.join(cfg.get("jobs_dir") or "jobs", "_ground"), "grw")
    os.makedirs(base, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(base, "*.gpkg")), key=os.path.getmtime)
    if fs or not download:
        return fs[-1] if fs else None
    path = os.path.join(base, os.path.basename(GRW_URL))
    try:
        log(f"Global Renewables Watch: lade {os.path.basename(GRW_URL)} (GitHub, ca. 400 MB) …")
        inventory.download(GRW_URL, path, timeout=120)
        return path
    except Exception as e:                                            # noqa: BLE001
        log(f"Global Renewables Watch nicht verfügbar ({e}).")
        return None


def read(path: str, region_geom) -> list[dict]:
    """GRW polygons whose representative point lies in `region_geom` (WGS84)"""
    from pyogrio.raw import read as raw_read
    from pyproj import Transformer
    to3857 = Transformer.from_crs(4326, 3857, always_xy=True).transform
    to4326 = Transformer.from_crs(3857, 4326, always_xy=True).transform
    x0, y0, x1, y1 = region_geom.bounds
    a, b = to3857(x0, y0)
    c, d = to3857(x1, y1)
    meta, fids, geoms, fields = raw_read(path, bbox=(a, b, c, d), return_fids=True)
    names = list(meta["fields"])
    col = {n: fields[j] for j, n in enumerate(names)}
    out = []
    for i, gb in enumerate(geoms):
        g = transform(to4326, wkb.loads(bytes(gb)))
        g = g if g.is_valid else g.buffer(0)
        if g.is_empty or not region_geom.intersects(g.representative_point()):
            continue
        def v(k):
            x = col[k][i] if k in col else None
            return x.item() if hasattr(x, "item") else x
        out.append({"fid": int(fids[i]), "geom": g, "jahr": v("construction_year"), "quartal": v("construction_quarter"),
                    "landcover_2018": v("landcover_in_2018"), "area_m2": v("area")})
    return out


def load(con, cfg: dict, region: str, log=print) -> int:
    path = grw_file(cfg, log=log)
    if not path:
        log("Global Renewables Watch: keine Datei – übersprungen.")
        return 0
    poly = os.path.join(inventory.workdir(cfg, region), "region.poly")
    if not os.path.exists(poly):
        raise ValueError(f"{region}: Regionsumriss fehlt (erst den Ausgangsbestand laden)")
    recs = read(path, inventory.read_poly(open(poly).read()))
    ver = os.path.basename(path)
    with con.transaction():
        con.execute("DELETE FROM ground_grw WHERE region = %s", [region])
        with con.cursor() as cur:
            cur.executemany(
                "INSERT INTO ground_grw (region, fid, version, geom, jahr, quartal, landcover_2018, area_m2) "
                "VALUES (%s, %s, %s, ST_GeomFromWKB(%s, 4326), %s, %s, %s, %s)",
                [(region, r["fid"], ver, store.multi(r["geom"]).wkb, r["jahr"], r["quartal"], r["landcover_2018"], r["area_m2"])
                 for r in recs])
    log(f"Global Renewables Watch ({ver}): {len(recs)} Flächen in {region}")
    return len(recs)


def annotate(con, region: str) -> dict:
    """quellen.grw on plants and search finds of the region (removed where no GRW polygon overlaps any more)"""
    con.execute("UPDATE freiflaeche SET quellen = quellen - 'grw' WHERE region = %s AND quellen ? 'grw'", [region])
    r = con.execute(f"""
      WITH hit AS (
        SELECT DISTINCT ON (f.id) f.id, g.jahr, g.quartal, g.version
        FROM freiflaeche f JOIN ground_grw g ON g.region = f.region AND g.geom && f.geom_zaun AND ST_Intersects(g.geom, f.geom_zaun)
        WHERE f.region = %s
          AND ST_Area(ST_Intersection(g.geom, f.geom_zaun)) > {OVERLAP} * LEAST(ST_Area(g.geom), ST_Area(f.geom_zaun))
        ORDER BY f.id, g.jahr, g.quartal)
      UPDATE freiflaeche f SET quellen = f.quellen || jsonb_build_object('grw', jsonb_build_object(
          'jahr', hit.jahr, 'quartal', hit.quartal, 'version', hit.version))
      FROM hit WHERE f.id = hit.id RETURNING f.herkunft, f.pruefstatus""", [region]).fetchall()
    out: dict = {}
    for herkunft, pruef in r:
        k = f"{herkunft}:{pruef}"
        out[k] = out.get(k, 0) + 1
    missing = con.execute("""
      SELECT count(*) FROM ground_grw g WHERE g.region = %s AND NOT EXISTS (
        SELECT 1 FROM freiflaeche f WHERE f.region = g.region AND f.geom_zaun && g.geom AND ST_Intersects(f.geom_zaun, g.geom))""",
                          [region]).fetchone()[0]
    out["grw_ohne_bestand"] = int(missing)
    return out


def label_sql(start: str) -> tuple[str, list]:
    """condition on ground_scan_poly p: a GRW polygon built before `start` (YYYY-MM-DD) covers > 30 % of p"""
    y, m = int(start[:4]), int(start[5:7])
    q = (m - 1) // 3 + 1
    return (f"""EXISTS (SELECT 1 FROM ground_grw g WHERE g.region = p.region AND g.geom && p.geom
                 AND (g.jahr < %s OR g.jahr = %s AND g.quartal < %s)
                 AND ST_Area(ST_Intersection(g.geom, p.geom)) > {OVERLAP} * ST_Area(p.geom))""", [y, y, q])


def run(job, cfg: dict):
    """job kind 'ground_grw': params regions (list) or region"""
    p = job.params
    regs = p.get("regions") or [p.get("region") or cfg.get("ground_pilot") or "pl-wielkopolskie"]
    con = store.connect(cfg)
    store.migrate(con)
    schema(con)
    job.total, job.done = len(regs), 0
    for r in regs:
        n = load(con, cfg, r, job.log)
        if n:
            a = annotate(con, r)
            job.log(f"Abgleich {r}: " + ", ".join(f"{k} {v}" for k, v in sorted(a.items())))
            job.counters.update({f"{r}:grw": n, f"{r}:ohne_bestand": a["grw_ohne_bestand"]})
        job.step()
