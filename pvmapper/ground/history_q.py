"""Build quarter of every open-land plant from 2020 on, from Sentinel-2 alone (Christoph, 19.12.2026: quarterly addition,
also retrospective for existing plants; from 2020; first Brandenburg against the MaStR, then Poland).

Per plant and quarter (history_local, period 'quartal'): median of the clearest scenes, mean over the fence and over the ring
around it, bands B02, B03, B04, B08, B11, B12 at 20 m. From that, per quarter, features of the fence against its ring and
against the plant's own first quarters (what one sees comparing images: a field turns into a dark, even area). A classifier
learns "built by this quarter?" from plants whose build quarter is known – MaStR commissioning (Brandenburg), GRW construction
quarter (Poland) – with plant-grouped folds; the build quarter is the first quarter from which the probability stays high.

Job kind 'ground_history_q', steps: 'series' (Sentinel-2 per region, cached), 'train' (model, cross-validated dating error,
quarterly MW against the MaStR), 'apply' (build quarter of every plant into ground_history_q).
"""

from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np

FEATURES = ["ndvi_z", "ndvi_r", "d_ndvi", "blau_z", "d_blau", "swir_z", "d_swir", "hell_z", "d_hell",
            "ndvi_z_vs_start", "d_ndvi_vs_start", "hell_z_vs_start", "q_index",
            # Sentinel-1 (dB): fence, fence minus ring, and the contrast against the plant's own start (20.12.2026)
            "vv_z", "d_vv", "vh_z", "d_vh", "d_vv_vs_start"]
S1 = 13


def quarters(start_year: int = 2020, today: dt.date | None = None) -> list[str]:
    """'2020-01', '2020-04', … up to the last complete quarter"""
    t = today or dt.date.today()
    last = (t.year, (t.month - 1) // 3 * 3 + 1)
    out, y, m = [], start_year, 1
    while (y, m) < last:
        out.append(f"{y}-{m:02d}")
        m += 3
        if m > 12:
            y, m = y + 1, 1
    return out


def qshift(q: str, n: int) -> str:
    k = int(q[:4]) * 4 + (int(q[5:7]) - 1) // 3 + n
    return f"{k // 4}-{k % 4 * 3 + 1:02d}"


def qlabel(q: str) -> str:
    return f"{q[:4]}-Q{(int(q[5:7]) - 1) // 3 + 1}"


def q_of(d) -> str:
    return f"{d.year}-{(d.month - 1) // 3 * 3 + 1:02d}"


def schema(con):
    con.execute("""CREATE TABLE IF NOT EXISTS ground_history_q (
        fid text PRIMARY KEY, bau_quartal text, vor_2020 boolean NOT NULL DEFAULT false, konfidenz real,
        serie jsonb, modell text, updated timestamptz NOT NULL DEFAULT now())""")
    con.execute("ALTER TABLE ground_history_q ADD COLUMN IF NOT EXISTS vorlaeufig boolean NOT NULL DEFAULT false")
    # bau_quartal = visible from (Sentinel-2); inbetrieb_quartal = estimated commissioning, bau_quartal + the lag calibrated on
    # the MaStR (Christoph, 20.12.2026: show both, the addition curve uses commissioning)
    con.execute("ALTER TABLE ground_history_q ADD COLUMN IF NOT EXISTS inbetrieb_quartal text")
    # radar contrast of the latest quarter: VV fence minus ring in dB (module fields about −3 dB), for the review dialog
    con.execute("ALTER TABLE ground_history_q ADD COLUMN IF NOT EXISTS vv_kontrast_db real")


REPORT_FROM = "2020-01"     # reported quarters; the series starts a year earlier as lead-in (19.12.2026: old plants landed in 2020)


def series_features(z: dict, r: dict, qs: list[str], zs: dict | None = None, rs: dict | None = None) -> np.ndarray:
    """(len(qs), len(FEATURES)) from per-quarter band means of fence z and ring r ({q: [6 bands]}) and the radar of fence zs
    and ring rs ({q: [vv, vh] dB}), NaN where missing"""
    def idx(b):
        b = np.asarray(b, float)
        nd = (b[3] - b[2]) / max(b[3] + b[2], 1e-6)
        return nd, b[0], b[4], float(b.mean())
    out = np.full((len(qs), len(FEATURES)), np.nan)
    base_z, base_d, base_h = [], [], []
    for i, q in enumerate(qs):
        if q in z and q in r and z[q] and r[q]:
            nz, bz, sz, hz = idx(z[q])
            nr, br, sr, hr = idx(r[q])
            out[i, :9] = [nz, nr, nz - nr, bz, bz - br, sz, sz - sr, hz, hz - hr]
            if len(base_z) < 4:                                   # the plant's own start (first 4 quarters with data)
                base_z.append(nz), base_d.append(nz - nr), base_h.append(hz)
        out[i, 12] = i
    if base_z:
        out[:, 9] = out[:, 0] - np.median(base_z)
        out[:, 10] = out[:, 2] - np.median(base_d)
        out[:, 11] = out[:, 7] - np.median(base_h)
    zs, rs, base_v = zs or {}, rs or {}, []
    for i, q in enumerate(qs):
        if zs.get(q) and rs.get(q):
            (vz, hz), (vr, hr) = zs[q], rs[q]
            out[i, S1:S1 + 4] = [vz, vz - vr, hz, hz - hr]
            if len(base_v) < 4:
                base_v.append(vz - vr)
    if base_v:
        out[:, S1 + 4] = out[:, S1 + 1] - np.median(base_v)
    return out


def has_data(F: np.ndarray) -> np.ndarray:
    """quarters with optical or radar values"""
    return ~np.isnan(F[:, 0]) | ~np.isnan(F[:, S1])


def feats(v: tuple, qs: list[str]) -> np.ndarray:
    """series_features of a series entry (fence, ring[, radar fence, radar ring])"""
    return series_features(v[0], v[1], qs, *(v[2:4] if len(v) > 2 else ()))


def date_from_probs(p: np.ndarray, qs: list[str], thr: float = 0.5, hold: int = 2, tail: bool = True):
    """(build quarter or None, before-the-series flag): the first quarter from which `hold` quarters stay ≥ thr;
    with `tail`, a high run that reaches the end of the series counts even if shorter (provisional, see provisional())"""
    ok = np.nan_to_num(p, nan=-1) >= thr
    valid = ~np.isnan(p)
    vi = np.flatnonzero(valid)
    if not len(vi):
        return None, False
    for k, i in enumerate(vi):
        nxt = vi[k:k + hold]
        if (len(nxt) == hold or (tail and len(nxt) and nxt[-1] == vi[-1])) and ok[nxt].all():
            return (None, True) if k == 0 else (qs[i], False)
    return None, False


def provisional(p: np.ndarray, q: str | None, qs: list[str], hold: int = 2) -> bool:
    """dated from fewer than `hold` quarters with data (the newest builds): to be confirmed by the next quarter"""
    if not q:
        return False
    return int((~np.isnan(p[qs.index(q):])).sum()) < hold


def before_report(q: str | None, before: bool) -> tuple[str | None, bool]:
    """a build quarter in the lead-in year counts as 'before 2020'"""
    if q and q < REPORT_FROM:
        return None, True
    return q, before


def labels(con, region: str) -> dict:
    """known build quarters: MaStR first commissioning of the matched units (DE), GRW construction quarter (PL)"""
    out = {}
    for fid, d in con.execute("""SELECT m.fid, min(r.start_date) FROM ground_register_match m
                                 JOIN ground_register r ON r.source = m.source AND r.unit_id = m.unit_id
                                 JOIN freiflaeche f ON f.id = m.fid
                                 WHERE m.source = 'mastr' AND f.region = %s AND r.start_date IS NOT NULL GROUP BY m.fid""",
                              [region]).fetchall():
        out[fid] = q_of(d)
    for fid, y, q in con.execute("""SELECT id, (quellen->'grw'->>'jahr')::int, (quellen->'grw'->>'quartal')::int FROM freiflaeche
                                    WHERE region = %s AND quellen ? 'grw' AND quellen->'grw'->>'jahr' IS NOT NULL""",
                                 [region]).fetchall():
        if fid not in out and y:
            out[fid] = f"{y}-{((q or 1) - 1) * 3 + 1:02d}"
    return out


PART = "#t"          # pseudo id of a part added in the outline editor: "<fid>#t<k>" (dated on its own, split_parts)


def fences(con, region: str) -> list:
    """the areas of a region, plus the open parts added in the outline editor (quellen.teile) as their own fences"""
    from shapely import wkb
    from shapely.geometry import shape
    out = []
    for fid, gb, teile in con.execute(
            "SELECT id, ST_AsBinary(geom_zaun), quellen->'teile' FROM freiflaeche WHERE region = %s AND pruefstatus <> 'verworfen' ORDER BY id",
            [region]).fetchall():
        out.append((fid, wkb.loads(bytes(gb))))
        for k, t in enumerate(teile or []):
            if t.get("status") == "offen":
                out.append((f"{fid}{PART}{k}", shape(t["geojson"])))
    return out


def split_parts(con, dated: dict, log=print) -> int:
    """an added part dated at least two quarters after its area → own construction phase `<fid>-a<n>` (cut out of the area);
    otherwise it stays part of the area (built at the same time). dated: {id: ((quarter, before_2020), …)}"""
    from shapely import wkb
    from shapely.geometry import MultiPolygon, shape
    from . import store
    n = 0
    for pid, ((q, _b), *_rest) in dated.items():
        if PART not in pid:
            continue
        fid, k = pid.split(PART)
        k = int(k)
        row = con.execute("""SELECT ST_AsBinary(geom_zaun), quellen->'teile', land, region, herkunft, pruefstatus, typ, first_seen
                             FROM freiflaeche WHERE id = %s""", [fid]).fetchone()
        if not row or not row[1] or k >= len(row[1]) or row[1][k].get("status") != "offen":
            continue
        parent = dated.get(fid)
        pq, pv20 = (parent[0] if parent else (None, False))
        later = bool(q) and ((pv20 and q >= REPORT_FROM) or (pq is not None and q >= qshift(pq, 2)))
        status = "gleichzeitig"
        if later:
            part = shape(row[1][k]["geojson"]).buffer(0)
            area = wkb.loads(bytes(row[0]))
            rest = area.difference(part).buffer(0)
            if not rest.is_empty:
                m = con.execute("SELECT count(*) FROM freiflaeche WHERE id LIKE %s", [fid + "-a%"]).fetchone()[0] + 1
                ph = f"{fid}-a{m}"
                mp = lambda g: g if g.geom_type == "MultiPolygon" else MultiPolygon([p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon"])  # noqa: E731
                store.upsert(con, [{"id": ph, "land": row[2], "region": row[3], "herkunft": row[4], "geom_zaun": mp(part.intersection(area)),
                                    "pruefstatus": row[5], "typ": row[6], "first_seen": row[7], "quellen": {"bauabschnitt_von": fid}}])
                con.execute("""UPDATE freiflaeche SET flaeche_zaun_m2 = ST_Area(geom_zaun::geography) WHERE id = %s""", [ph])
                con.execute("""UPDATE freiflaeche SET geom_zaun = ST_GeomFromWKB(%s, 4326), flaeche_zaun_m2 = ST_Area(ST_GeomFromWKB(%s, 4326)::geography)
                               WHERE id = %s""", [mp(rest).wkb, mp(rest).wkb, fid])
                con.execute("""INSERT INTO ground_history_q (fid, bau_quartal, vor_2020, modell, updated) VALUES (%s, %s, false, 'history_q', now())
                               ON CONFLICT (fid) DO UPDATE SET bau_quartal = EXCLUDED.bau_quartal, updated = now()""", [ph, q])
                status, n = f"bauabschnitt:{ph}", n + 1
        con.execute("UPDATE freiflaeche SET quellen = jsonb_set(quellen, %s, %s::jsonb) WHERE id = %s",
                    [["teile", str(k), "status"], json.dumps(status), fid])
    if n:
        log(f"{n} im Editor hinzugefügte Teile später gebaut → eigene Bauabschnitte")
    return n


def load_series(d: str, groups: list) -> dict:
    """{fid: (fence {q: bands}, ring {q: bands}, radar fence, radar ring)} from the cached group results (radar in <d>/s1)"""
    opt, s1 = _load(d, groups), _load(os.path.join(d, "s1"), groups)
    return {fid: v + s1.get(fid, ({}, {})) for fid, v in opt.items()}


def _load(d: str, groups: list) -> dict:
    """the files teil<i>.json belong to the groups the series step saved in state.json; the groups passed in are recomputed
    from today's areas and may differ (an area added or merged since), so the saved ones win (27.12.2026)"""
    out = {}
    sp = os.path.join(d, "state.json")
    if os.path.exists(sp):
        saved = json.load(open(sp)).get("groups")
        if saved:
            groups = [[(fid, None) for fid in g] for g in saved]
    for i, grp in enumerate(groups):
        f = os.path.join(d, f"teil{i}.json")
        if not os.path.exists(f):
            continue
        js = json.load(open(f))
        for k, (fid, _) in enumerate(grp):
            z, r = {}, {}
            for date, rows in js.items():
                q = date[:7]
                if rows[2 * k] and rows[2 * k][0] is not None:
                    z[q] = rows[2 * k]
                if rows[2 * k + 1] and rows[2 * k + 1][0] is not None:
                    r[q] = rows[2 * k + 1]
            out[fid] = (z, r)
    return out


def training_rows(series: dict, lab: dict, qs: list[str], margin: int = 1):
    """rows (X, y, plant) from labelled plants: before the build quarter 0, from it on 1; the `margin` quarters just before
    it (construction) are left out"""
    X, y, g = [], [], []
    for fid, q0 in lab.items():
        if fid not in series:
            continue
        F = feats(series[fid], qs)
        k0 = 0 if q0 < qs[0] else (qs.index(q0) if q0 in qs else len(qs))     # built before the series: built throughout
        for i in range(len(qs)):
            if not has_data(F)[i] or k0 - margin <= i < k0:
                continue
            X.append(F[i]), y.append(int(i >= k0)), g.append(fid)
    return np.array(X), np.array(y), np.array(g)


class Model:
    """HGB on the feature columns that have any value in training (a region without radar: its columns are dropped)"""

    def __init__(self, clf, cols):
        self.clf, self.cols = clf, cols

    def predict_proba(self, X):
        return self.clf.predict_proba(np.asarray(X)[:, self.cols])


def fit(X, y, seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = np.asarray(X)
    cols = np.flatnonzero(np.isfinite(X).any(axis=0))
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=seed)
    clf.fit(X[:, cols], y)
    return Model(clf, cols)


def date_all(clf, series: dict, qs: list[str], fids=None) -> dict:
    out = {}
    for fid in (fids or series):
        if fid not in series:
            continue
        F = feats(series[fid], qs)
        p = np.full(len(qs), np.nan)
        ok = has_data(F)
        if ok.any():
            p[ok] = clf.predict_proba(F[ok])[:, 1]
        q, before = date_from_probs(p, qs)
        out[fid] = (before_report(q, before), p, provisional(p, q, qs))
    return out


def crossval(series: dict, lab: dict, qs: list[str], folds: int = 5) -> dict:
    """dating with plant-grouped folds: error in quarters for every labelled plant"""
    import hashlib
    fold = {f: int(hashlib.md5(f.encode()).hexdigest(), 16) % folds for f in lab}
    res = {}
    for k in range(folds):
        tr = {f: q for f, q in lab.items() if fold[f] != k}
        te = [f for f in lab if fold[f] == k]
        X, y, _ = training_rows(series, tr, qs)
        if len(set(y)) < 2:
            continue
        clf = fit(X, y)
        for fid, ((q, before), _, _) in date_all(clf, series, qs, te).items():
            res[fid] = {"wahr": lab[fid], "geschaetzt": q, "vor_2020": before}
    return res


def lag(res: dict, qs: list[str]) -> int:
    """median quarters from 'visible' (satellite) to commissioning (register) over the cross-validated plants"""
    d = [qs.index(r["wahr"]) - qs.index(r["geschaetzt"]) for r in res.values()
         if r["geschaetzt"] and r["wahr"] in qs and r["wahr"] >= REPORT_FROM]
    return int(np.median(d)) if d else 0


def error_summary(res: dict, qs: list[str], shift: int = 0) -> dict:
    d, n_in, n_out, out_ok = [], 0, 0, 0
    for r in res.values():
        if r["wahr"] < REPORT_FROM:
            n_out += 1
            out_ok += bool(r["vor_2020"])
            continue
        n_in += 1
        if r["geschaetzt"]:
            d.append(abs(qs.index(r["geschaetzt"]) + shift - qs.index(r["wahr"])) if r["wahr"] in qs else 99)
    d = np.array(d)
    return {"anlagen": n_in, "datiert": int(len(d)), "exakt": int((d == 0).sum()), "pm1": int((d <= 1).sum()),
            "pm2": int((d <= 2).sum()), "vor_2020_gebaut": n_out,
            "vor_2020_erkannt": out_ok}


def mw_by_quarter(con, region: str, dated: dict, qs: list[str], shift: int = 0) -> list[dict]:
    """addition per quarter: dated plants (DC from capacity estimate) next to the MaStR (open-land units of the region)"""
    cap = {r[0]: ((r[1] or 0) + (r[2] or 0)) / 2000 for r in con.execute(
        "SELECT id, kwp_min, kwp_max FROM freiflaeche WHERE region = %s", [region]).fetchall()}
    est = {q: 0.0 for q in qs}
    for fid, q in dated.items():
        q = qshift(q, shift) if shift else q
        if q in est:
            est[q] += cap.get(fid, 0)
    reg, matched = {q: 0.0 for q in qs}, {q: 0.0 for q in qs}
    for d, kw, m in con.execute("""SELECT start_date, coalesce(brutto_kw, netto_kw),
                                       EXISTS (SELECT 1 FROM ground_register_match x WHERE x.source = r.source AND x.unit_id = r.unit_id)
                                   FROM ground_register r WHERE source = 'mastr' AND region = %s AND start_date >= %s""",
                                [region, qs[0] + "-01"]).fetchall():
        q = q_of(d)
        if q in reg:
            reg[q] += (kw or 0) / 1000
            if m:
                matched[q] += (kw or 0) / 1000
    # mastr_zugeordnet_mw: only units matched to a plant of the list – what the satellite can date at all
    return [{"quartal": qlabel(q), "satellit_mw": round(est[q], 1), "mastr_mw": round(reg[q], 1),
             "mastr_zugeordnet_mw": round(matched[q], 1)} for q in qs if q >= REPORT_FROM]


def run(job, cfg: dict):
    """params: regions (list), step (series | train | apply | all), start_year (2019 = lead-in year), per_quarter (4)"""
    from . import history, history_local, inventory, store
    p = job.params
    regs = p.get("regions") or ["de-brandenburg"]
    steps = ["series", "train", "apply"] if (p.get("step") or "all") == "all" else [p["step"]]
    qs = quarters(int(p.get("start_year", 2019)))
    start, end = qs[0] + "-01", (dt.date.fromisoformat(qs[-1] + "-01") + dt.timedelta(days=95)).replace(day=1).isoformat()
    con = store.connect(cfg)
    schema(con)
    base = os.path.join(os.path.dirname(inventory.workdir(cfg, "x")), "history_q")
    per_q = int(p.get("per_quarter", 4))
    cache = {}
    for r in regs:
        fs = fences(con, r)
        groups = history.spatial_groups(fs, float(cfg.get("ground_history_local_cell_km", 20)), 60)
        cache[r] = (fs, groups, os.path.join(base, r))
        if "series" in steps:
            job.log(f"{r}: {len(fs)} Anlagen in {len(groups)} Teilen, Sentinel-2 je Quartal {qlabel(qs[0])}–{qlabel(qs[-1])}")
            job.total, job.done = len(groups), 0
            history_local.run_groups(job, cfg, groups, cache[r][2], start, end, "quartal", per_q)
            if p.get("radar", True):
                job.log(f"{r}: Sentinel-1 (Radar) je Quartal")
                job.total, job.done = len(groups), 0
                history_local.run_groups(job, cfg, groups, os.path.join(cache[r][2], "s1"), start, end, "quartal",
                                         int(p.get("s1_per_quarter", 6)), fn=history_local.group_series_s1)
    model_f = os.path.join(base, "modell.joblib")
    if "train" in steps:
        import joblib
        series, lab = {}, {}
        # trained on every region with series, not only the job's: the run for 15 Polish voivodeships (25.12.2026) trained on
        # their GRW quarters alone (catalogue ends 2024) and overwrote the model – no plant there was dated after 2023
        trained = p.get("train_regions") or sorted(x for x in os.listdir(base) if os.path.exists(os.path.join(base, x, "state.json")))
        for r in trained:
            series.update(load_series(os.path.join(base, r), []))
            lab.update(labels(con, r))
        job.log(f"Datierungsmodell aus {len(trained)} Regionen: {', '.join(trained)}")
        res = crossval(series, lab, qs)
        s = error_summary(res, qs)
        job.log(f"Kreuzvalidierung: {s['datiert']}/{s['anlagen']} datiert, exakt {s['exakt']}, ±1 Quartal {s['pm1']}, "
                f"±2 Quartale {s['pm2']}; vor 2020 gebaut {s['vor_2020_gebaut']}, davon als „vor 2020“ erkannt {s['vor_2020_erkannt']}")
        shift = lag(res, qs)
        s2 = error_summary(res, qs, shift)
        job.log(f"Versatz sichtbar → Inbetriebnahme (Median): {shift} Quartal(e); damit exakt {s2['exakt']}, ±1 {s2['pm1']}, ±2 {s2['pm2']}")
        X, y, _ = training_rows(series, lab, qs)
        clf = fit(X, y)
        joblib.dump({"clf": clf, "quartale": qs, "versatz": shift}, model_f)
        rep = {"kreuzvalidierung": s, "versatz_quartale": shift, "kreuzvalidierung_inbetrieb": s2, "anlagen_mit_label": len(lab)}
        for r in regs:
            if r.startswith("de-"):
                cv_dated = {f: v["geschaetzt"] for f, v in res.items() if v["geschaetzt"]}
                rep[f"mw_{r}_kreuzvalidiert"] = mw_by_quarter(con, r, cv_dated, qs, shift)
        json.dump(rep, open(os.path.join(base, "bericht.json"), "w"), indent=1)
    if "apply" in steps:
        import joblib
        m = joblib.load(model_f)
        for r in regs:
            series = load_series(cache[r][2], cache[r][1])
            dated = date_all(m["clf"], series, m["quartale"])
            for fid, ((q, before), pr, prov) in dated.items():
                if PART in fid:
                    continue
                vv = feats(series[fid], m["quartale"])[:, S1 + 1]
                vv = float(vv[np.isfinite(vv)][-1]) if np.isfinite(vv).any() else None
                con.execute("""INSERT INTO ground_history_q (fid, bau_quartal, inbetrieb_quartal, vor_2020, vorlaeufig, vv_kontrast_db,
                                                             konfidenz, serie, modell, updated)
                               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'history_q', now())
                               ON CONFLICT (fid) DO UPDATE SET bau_quartal = EXCLUDED.bau_quartal, inbetrieb_quartal = EXCLUDED.inbetrieb_quartal,
                                 vor_2020 = EXCLUDED.vor_2020, vorlaeufig = EXCLUDED.vorlaeufig, vv_kontrast_db = EXCLUDED.vv_kontrast_db,
                                 konfidenz = EXCLUDED.konfidenz, serie = EXCLUDED.serie, updated = now()""",
                            [fid, q, qshift(q, m.get("versatz", 0)) if q else None, before, prov, vv,
                             float(np.nanmax(pr)) if np.isfinite(pr).any() else None,
                             json.dumps({qq: (None if np.isnan(v) else round(float(v), 3)) for qq, v in zip(m["quartale"], pr)})])
            n = sum(1 for v in dated.values() if v[0][0])
            n_prov = sum(1 for v in dated.values() if v[2])
            job.log(f"{r}: {n} Anlagen mit Bauquartal, {sum(1 for v in dated.values() if v[0][1])} vor 2020, "
                    f"{sum(1 for v in dated.values() if not v[0][0] and not v[0][1])} ohne Datum, {n_prov} vorläufig (jüngstes Quartal)")
            split_parts(con, dated, job.log)
            from . import capacity                  # the build year feeds the density: capacity again
            capacity.apply(con, r, cfg, job.log)
