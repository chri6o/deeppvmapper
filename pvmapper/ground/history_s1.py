"""Radar retrospective (decision Christoph 02.12.2026): build month of a ground-mounted plant from Sentinel-1, as a second
history next to Sentinel-2 (history.py).

Why: the Sentinel-2 history dates only about two thirds of the plants and sees no change at about a fifth of them (Wielkopolskie,
02.12.2026: 90 of 420 plants confirmed on the orthophoto 'keine_aenderung'). Radar sees through clouds, and a module field is
about 3 dB darker in VV than its surroundings (specular reflection away from the sensor), a field or meadow is not.

Per fence and ring (30–150 m, as history.py) monthly medians of VV and VH (sigma0, dual-polarisation scenes) from 2015 on;
the series is the fence-minus-ring contrast in dB. Change point: the first month from which the contrast stays below the middle
between the level before and after. Result in ground_history_s1; history.zubau and fine.history_status fall back to it where
Sentinel-2 has no build month.

Job kind 'ground_history' with params sensor = "s1" (same params as the Sentinel-2 history: region, ids, herkunft, only_missing,
chunk).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import statistics

S1_START = "2015-01-01"
MIN_DROP_DB = 1.5          # a built plant: contrast after − before at least this much lower
PV_LEVEL_DB = -1.0         # and the contrast after the change at most this


def schema(con):
    con.execute("""
      CREATE TABLE IF NOT EXISTS ground_history_s1 (
        fid        text PRIMARY KEY,
        bau_monat  date,              -- first month with the module field's radar contrast
        vor        date,              -- contrast already there in the first months (built before)
        sprung     real,              -- contrast after − before (dB, negative for a plant)
        konfidenz  real,
        serie      jsonb,             -- {month: [dVV, dVH]} in dB
        berechnet  timestamptz NOT NULL DEFAULT now())""")


def _db(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return 10 * math.log10(x) if x > 0 else None


def series(fence: dict[str, list], ring: dict[str, list]) -> dict[str, tuple[float, float]]:
    """monthly (dVV, dVH) in dB: fence minus ring"""
    out = {}
    for m, v in fence.items():
        r = ring.get(m)
        if not r or len(v) < 2 or len(r) < 2:
            continue
        a, b, c, d = _db(v[0]), _db(r[0]), _db(v[1]), _db(r[1])
        if None in (a, b, c, d):
            continue
        out[m] = (round(a - b, 3), round(c - d, 3))
    return out


def change_point(ser: dict[str, tuple[float, float]], min_drop: float = MIN_DROP_DB, level: float = PV_LEVEL_DB) -> dict:
    """status gebaut | vor | keine_aenderung | unklar | zu_wenig_daten with the build month"""
    ms = sorted(ser)
    if len(ms) < 12:
        return {"status": "zu_wenig_daten"}
    s = [ser[m][0] for m in ms]
    n = min(6, len(s) // 4)
    before, after = statistics.median(s[:n]), statistics.median(s[-n:])
    drop = after - before
    if after > level:
        return {"status": "keine_aenderung", "sprung": round(drop, 2)}
    if drop > -min_drop:
        if before <= level:
            return {"status": "vor", "vor": ms[0], "sprung": round(drop, 2)}
        return {"status": "unklar", "sprung": round(drop, 2)}
    thr = before + drop / 2
    for i in range(n // 2, len(s)):
        nxt = s[i:i + 4]
        if s[i] <= thr and sum(x <= thr for x in nxt) >= min(3, len(nxt)):
            if i < n // 2 + 1:
                return {"status": "vor", "vor": ms[0], "sprung": round(drop, 2)}
            rest = s[i:]
            spread = statistics.pstdev(rest) if len(rest) > 1 else 0.5
            conf = max(0.0, min(1.0, -drop / (-drop + 2 * spread)))
            return {"status": "gebaut", "bau": ms[i], "sprung": round(drop, 2), "konfidenz": round(conf, 2)}
    return {"status": "unklar", "sprung": round(drop, 2)}


def save(con, fid: str, cp: dict, ser: dict):
    d = lambda m: (m + "-01") if m else None                     # noqa: E731
    con.execute("""INSERT INTO ground_history_s1 (fid, bau_monat, vor, sprung, konfidenz, serie) VALUES (%s,%s,%s,%s,%s,%s::jsonb)
                   ON CONFLICT (fid) DO UPDATE SET bau_monat = EXCLUDED.bau_monat, vor = EXCLUDED.vor, sprung = EXCLUDED.sprung,
                   konfidenz = EXCLUDED.konfidenz, serie = EXCLUDED.serie, berechnet = now()""",
                [fid, d(cp.get("bau")), d(cp.get("vor")), cp.get("sprung"), cp.get("konfidenz"),
                 json.dumps({m: list(v) for m, v in ser.items()})])


def accuracy(con, region: str) -> dict:
    """radar build month vs MaStR commissioning (earliest unit of the fence), and vs the Sentinel-2 month"""
    rows = con.execute("""
      SELECT s.bau_monat, min(r.start_date) FROM ground_history_s1 s
      JOIN ground_register_match m ON m.fid = s.fid AND m.source = 'mastr'
      JOIN ground_register r ON r.source = m.source AND r.unit_id = m.unit_id
      JOIN freiflaeche f ON f.id = s.fid WHERE f.region = %s AND s.bau_monat IS NOT NULL AND r.start_date IS NOT NULL
      GROUP BY s.fid, s.bau_monat""", [region]).fetchall()
    errs = [(b.year * 12 + b.month) - (s.year * 12 + s.month) for b, s in rows]
    if not errs:
        return {"n": 0}
    return {"n": len(errs), "median_monate": statistics.median(errs), "median_abs_monate": statistics.median(abs(e) for e in errs),
            "anteil_le_3": round(sum(abs(e) <= 3 for e in errs) / len(errs), 2)}


def run(job, cfg: dict, fences: list, key: str, d: str):
    """called from history.run for sensor 's1' with the selected fences"""
    from . import coarse, history, rerank, store
    con = store.connect(cfg)
    schema(con)
    if job.params.get("only_missing"):
        have = {r[0] for r in con.execute("SELECT fid FROM ground_history_s1").fetchall()}
        fences = [f for f in fences if f[0] not in have]
    chunk = int(job.params.get("chunk") or cfg.get("ground_history_chunk", 60))
    groups = history.spatial_groups(fences, float(cfg.get("ground_history_cell_km", 1000)), chunk)
    start = job.params.get("start") or S1_START
    end = dt.date.today().replace(day=1).isoformat()
    d = os.path.join(d, "s1")
    os.makedirs(d, exist_ok=True)
    job.total, job.done = len(groups), 0
    job.log(f"Baudatum aus Sentinel-1 ({start} bis {end}): {len(fences)} Flächen in {len(groups)} openEO-Aufträgen")
    conn = coarse.connect(cfg, job.log)
    results = history.run_groups(job, cfg, conn, groups, d, lambda fc: rerank.build_s1(conn, fc, start, end),
                                 f"pvmapper Radar-Baudatum {key}")
    n: dict[str, int] = {}
    for i, text in results.items():
        g = groups[i]
        data = history.parse_result(text, 2 * len(g), 2)
        for k, (fid, _) in enumerate(g):
            ser = series(data[2 * k], data[2 * k + 1])
            cp = change_point(ser)
            n[cp["status"]] = n.get(cp["status"], 0) + 1
            save(con, fid, cp, ser)
    job.log("Radar-Rückschau: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())))
    acc = accuracy(con, key)
    if acc.get("n"):
        job.log(f"Radar gegen MaStR-Inbetriebnahme ({acc['n']} Flächen): Median {acc['median_monate']:+.0f} Monate, "
                f"Betrag {acc['median_abs_monate']:.0f} Monate, ±3 Monate: {acc['anteil_le_3']:.0%}")
    job.counters.update({f"s1_{k}": v for k, v in n.items()})
