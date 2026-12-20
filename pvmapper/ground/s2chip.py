"""Sentinel-2 true-colour cutouts for the review dialog: the newest clear scene next to a summer three years earlier
(decision Christoph, 18.12.2026). The map backgrounds ("Satellit") are often years old; 5 of 8 finds rejected as field or
fallow in Brandenburg showed module fields on Sentinel-2 in 2026. Sentinel-2 is open data, read from Earth Search like the
search itself; cutouts are cached as JPEG.
"""

from __future__ import annotations

import datetime as dt
import io
import os

import numpy as np

from . import local_s2

WHENS = ("neu", "alt")


def cache_dir(cfg: dict) -> str:
    from . import inventory
    d = os.path.join(os.path.dirname(inventory.workdir(cfg, "x")), "s2chips")
    os.makedirs(d, exist_ok=True)
    return d


def window(when: str, today: dt.date | None = None) -> tuple[str, str, float]:
    """(start, end, max cloud) of the scene search: 'neu' = the last 200 days, 'alt' = June–September three years ago"""
    t = today or dt.date.today()
    if when == "neu":
        return (t - dt.timedelta(days=200)).isoformat(), (t + dt.timedelta(days=1)).isoformat(), 15
    return f"{t.year - 3}-06-01", f"{t.year - 3}-10-01", 15


def render(geom, when: str, margin_m: float | None = None, today: dt.date | None = None) -> tuple[bytes, str]:
    """JPEG of the clearest scene in a square window around the find (outline red) and its date. The margin follows the
    size of the find (20.12.2026, Christoph: a fixed 400 m left the outline small in a wide frame): a quarter of its
    larger side, at least 80 m"""
    from PIL import Image, ImageDraw
    from .. import geo
    b = geom.bounds
    lat = (b[1] + b[3]) / 2
    k = max(np.cos(np.radians(lat)), 0.2)
    w_m, h_m = (b[2] - b[0]) * 111320 * k, (b[3] - b[1]) * 111320
    side = max(w_m, h_m)
    half = side / 2 + (margin_m if margin_m is not None else max(80.0, 0.25 * side))
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    m, mx = half / 111320, half / 111320 / k
    bbox = [cx - mx, cy - m, cx + mx, cy + m]
    start, end, cloud = window(when, today)
    items = local_s2.search(bbox, start, end, cloud)
    if not items:
        raise LookupError("keine wolkenarme Szene")
    g = local_s2.grid(bbox)
    # scene cloud cover says little about a 1-km cutout (05.12.2026: a "2 %" scene was all haze there) → check the
    # cutout's own SCL for the least cloudy candidates, take the newest that is clear
    cands = sorted(items, key=lambda i: i["properties"].get("eo:cloud_cover", 100))[:10]
    scored = []
    for it in cands:
        scl = local_s2.read_retry(it["assets"]["scl"]["href"], g)
        clear = float(np.isin(scl, (4, 5, 6)).mean())
        scored.append((clear, it))
    ok = [x for x in scored if x[0] >= 0.97]
    best = max(ok, key=lambda x: x[1]["properties"]["datetime"])[1] if ok else max(scored, key=lambda x: x[0])[1]
    rgb = np.dstack([local_s2.read_retry(best["assets"][k]["href"], g) for k in ("red", "green", "blue")]).astype(np.float32)
    img = (np.clip(rgb / 2000, 0, 1) ** 0.8 * 255).astype(np.uint8)
    scale = max(1, int(round(480 / max(img.shape[:2]))))
    im = Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)
    draw = ImageDraw.Draw(im)
    t = g["transform"]
    poly = geo.reproject(geom, "EPSG:4326", f"EPSG:{g['crs'].to_epsg()}")
    parts = getattr(poly, "geoms", [poly])
    for p in parts:
        pts = [(((x - t.c) / t.a) * scale, ((y - t.f) / t.e) * scale) for x, y in p.exterior.coords]
        draw.line(pts, fill=(230, 30, 30), width=2)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue(), best["properties"]["datetime"][:10]


def get(cfg: dict, fid: str, geom, when: str) -> tuple[bytes, str]:
    """cached cutout (and date) of a find"""
    f = os.path.join(cache_dir(cfg), f"{fid}_{when}_v3.jpg")
    if os.path.exists(f):
        return open(f, "rb").read(), open(f + ".date").read() if os.path.exists(f + ".date") else ""
    data, date = render(geom, when)
    with open(f + ".part", "wb") as fh:
        fh.write(data)
    os.replace(f + ".part", f)
    with open(f + ".date", "w") as fh:
        fh.write(date)
    return data, date
