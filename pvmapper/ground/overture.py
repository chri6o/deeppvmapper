"""Building footprints from Overture Maps (decision Christoph, 18.12.2026: more complete buildings against roofs that the
satellite chain mistakes for open-land PV; 44 of 98 false finds in Brandenburg were roofs missing in OSM).

Overture merges OSM with Microsoft, Google and Esri footprints and is published as GeoParquet on a public S3 bucket
(ODbL/CDLA). DuckDB reads only the row groups whose bbox column overlaps the query. Releases are removed after about two
months, so the newest is looked up in the bucket listing. The query runs per tile and is cached as WKB in a .npz.
"""

from __future__ import annotations

import os
import re

BUCKET = "https://overturemaps-us-west-2.s3.amazonaws.com"
S3_ROOT = "s3://overturemaps-us-west-2/release"


def latest_release(session=None) -> str:
    import requests
    s = session or requests
    r = s.get(f"{BUCKET}/?list-type=2&prefix=release/&delimiter=/", timeout=30)
    r.raise_for_status()
    rels = sorted(re.findall(r"<Prefix>release/([0-9]{4}-[0-9]{2}-[0-9]{2}\.[0-9]+)/</Prefix>", r.text))
    if not rels:
        raise RuntimeError("Overture: keine Version im Bucket gefunden")
    return rels[-1]


def connect():
    import duckdb
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial; INSTALL httpfs; LOAD httpfs;")
    con.execute("SET s3_region='us-west-2';")
    con.execute("CREATE OR REPLACE SECRET overture (TYPE s3, PROVIDER config, REGION 'us-west-2');")
    con.execute("SET parquet_metadata_cache=true; SET enable_progress_bar=false;")
    return con


def buildings(bbox: list, release: str, cache: str | None = None, con=None, min_m2: float = 30) -> list:
    """building polygons (WGS84 shapely) overlapping bbox; small sheds below min_m2 (bbox estimate) left out"""
    import numpy as np
    from shapely import wkb
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return [wkb.loads(bytes(b)) for b in z["wkb"]]
    con = con or connect()
    lat = (bbox[1] + bbox[3]) / 2
    sql = f"""SELECT ST_AsWKB(geometry) FROM read_parquet('{S3_ROOT}/{release}/theme=buildings/type=building/*', hive_partitioning=1)
              WHERE bbox.xmin <= {bbox[2]} AND bbox.xmax >= {bbox[0]} AND bbox.ymin <= {bbox[3]} AND bbox.ymax >= {bbox[1]}
                AND (bbox.xmax - bbox.xmin) * (bbox.ymax - bbox.ymin) * 111320.0 * 111320.0 * cos(radians({lat})) >= {min_m2}"""
    rows = con.execute(sql).fetchall()
    out = [wkb.loads(bytes(r[0])) for r in rows]
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, wkb=np.array([bytes(r[0]) for r in rows], dtype=object))
    return out
