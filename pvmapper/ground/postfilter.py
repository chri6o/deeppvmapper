"""Post-filter for search finds: time series and shape (decision Christoph, 26.12.2026: "Zeitreihen-Erkennung und Formmerkmale
als Nachfilter", docs/eskalation-freiflaechen.md › Nachfilter).

The remaining false finds of the chain are persistent things that look like modules in one three-month median: arable land,
fallow, meadow, roofs. Over two to three years they behave differently: a solar park shows a break (construction) and then a
stable signal without a harvest cycle, a field keeps its yearly cycle, a roof never changes; and a park's outline is regular
(straight edges, right angles, compact), a field's or fallow's less so.

For every search find (`herkunft = 'suche'`) of the chosen regions, rejected ones included:
* quarterly Sentinel-2 and Sentinel-1 series of the last `quarters` quarters (history_local, the same reading as the dating,
  own cache `<ground>/nachfilter/<region>`), turned into features by history_q.feats, plus the dating model's "built" probability;
* shape features in EPSG:3035.
A gradient-boosting classifier learns PV / not PV from the reviewed finds (confirmed by hand, by the MaStR or a Gegenprobe = PV;
rejected by hand = not PV, construction sites left out). It is adopted only if, held out (the other region, else five folds),
it removes at least `MIN_REMOVED` of the false finds while losing at most `MAX_LOST` of the real plants; then the open finds
below the threshold become `verworfen` with reason `nachfilter` (a later run restores them when the score rises), and every
scored find keeps `quellen.nachfilter = {p, modell}` for the review dialog.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import time

import numpy as np

MAX_LOST = 0.02          # share of real plants the filter may reject on held-out data
MIN_REMOVED = 0.30       # share of false finds it must remove there to be adopted
ACTIVE = "nachfilter_aktiv.json"
EDGE_P = 0.5             # "built" in the last quarter: the edge, never rejected by the filter
SHAPE = ["log_ha", "kompakt", "rechteck", "konvex", "ecken_je_km", "achsen"]
TS = ["ndvi_mittel", "ndvi_spanne", "ndvi_std", "dndvi_mittel", "dndvi_std", "dhell_mittel", "dswir_mittel", "dblau_mittel",
      "dndvi_vs_start_min", "dndvi_vs_start_letzt", "vv_kontrast_mittel", "vv_kontrast_std", "dvv_vs_start_letzt",
      "p_gebaut_letzt", "p_gebaut_mittel4", "p_gebaut_erst", "quartale_mit_daten", "jahresgang_ndvi"]
FEATURES = SHAPE + TS


# -- features ----------------------------------------------------------------------------------------------------------

def shape_features(g_wgs84) -> list[float]:
    """outline features in EPSG:3035: size, compactness 4πA/P², rectangularity A/minimum rectangle, convexity A/hull,
    corners per km of outline (simplified at 10 m), share of the outline along the two main orthogonal directions"""
    from .. import geo
    g = geo.reproject(g_wgs84, "EPSG:4326", "EPSG:3035")
    a, p = g.area, max(g.length, 1e-6)
    rect = g.minimum_rotated_rectangle.area or a
    hull = g.convex_hull.area or a
    s = g.simplify(10)
    polys = list(getattr(s, "geoms", [s]))
    corners = sum(max(len(x.exterior.coords) - 1, 0) + sum(len(i.coords) - 1 for i in x.interiors) for x in polys if hasattr(x, "exterior"))
    # edge directions modulo 90°: a park's edges cluster in one direction and its right angle
    hist = np.zeros(18)
    for x in polys:
        if not hasattr(x, "exterior"):
            continue
        c = np.asarray(x.exterior.coords)
        d = np.diff(c, axis=0)
        ln = np.hypot(d[:, 0], d[:, 1])
        ang = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90) // 5
        for k, w in zip(ang.astype(int), ln):
            hist[min(k, 17)] += w
    k = int(hist.argmax()) if hist.sum() else 0
    axes = float((hist[k] + hist[(k - 1) % 18] + hist[(k + 1) % 18]) / hist.sum()) if hist.sum() else float("nan")
    return [math.log(max(a, 1) / 1e4), 4 * math.pi * a / p ** 2, a / rect, a / hull, corners / (p / 1000), axes]


def ts_features(F: np.ndarray, p_built: np.ndarray | None = None) -> list[float]:
    """series features over the quarters of F (history_q.FEATURES columns), NaN where missing"""
    from .history_q import FEATURES as HF
    col = {k: i for i, k in enumerate(HF)}
    nan = float("nan")

    def stat(name, fn, last=None):
        v = F[:, col[name]]
        v = v[np.isfinite(v)]
        if last:
            v = v[-last:]
        return float(fn(v)) if len(v) else nan
    nd = F[:, col["ndvi_z"]]
    ok = np.isfinite(nd)
    # yearly cycle: mean absolute difference to the same quarter a year earlier vs. to the quarter before (a field's NDVI
    # swings within the year but repeats across years)
    jg = nan
    if ok.sum() >= 8:
        a = np.abs(nd[4:] - nd[:-4]); b = np.abs(nd[1:] - nd[:-1])
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) and len(b) and b.mean() > 0:
            jg = float(b.mean() - a.mean())
    pb = p_built if p_built is not None else np.full(len(F), np.nan)
    pv = pb[np.isfinite(pb)]
    return [stat("ndvi_z", np.mean), stat("ndvi_z", np.ptp), stat("ndvi_z", np.std), stat("d_ndvi", np.mean), stat("d_ndvi", np.std),
            stat("d_hell", np.mean), stat("d_swir", np.mean), stat("d_blau", np.mean), stat("d_ndvi_vs_start", np.min),
            stat("d_ndvi_vs_start", lambda v: v[-1]), stat("d_vv", np.mean), stat("d_vv", np.std), stat("d_vv_vs_start", lambda v: v[-1]),
            float(pv[-1]) if len(pv) else nan, float(pv[-4:].mean()) if len(pv) else nan, float(pv[0]) if len(pv) else nan,
            float(ok.sum() + np.isfinite(F[:, col["vv_z"]]).sum()) / 2, jg]


# -- data --------------------------------------------------------------------------------------------------------------

def finds(con, region: str) -> list[tuple]:
    """(fid, geometry, label) of the search finds of a region: 1 PV, 0 not PV, None open"""
    from shapely import wkb
    rows = con.execute("""
      SELECT f.id, ST_AsBinary(f.geom_zaun), f.pruefstatus, f.verwurf_grund, f.first_seen,
             EXISTS (SELECT 1 FROM ground_register_match m JOIN ground_register r USING (source, unit_id)
                     WHERE m.fid = f.id AND r.source = 'mastr')
      FROM freiflaeche f
      WHERE f.region = %s AND f.herkunft = 'suche' AND f.id NOT LIKE '%%#%%'
        AND COALESCE(f.verwurf_grund, '') NOT LIKE 'doppelt%%' AND COALESCE(f.verwurf_grund, '') NOT LIKE 'gebaeude%%'
      ORDER BY f.id""", [region]).fetchall()
    out = []
    for fid, gb, st, grund, seen, mastr in rows:
        g = grund or ""
        if st in ("manuell_geprueft", "gegenprobe_bestaetigt") or (mastr and st != "verworfen"):
            lab = 1
        elif st == "verworfen" and g.startswith("manuell:") and g != "manuell:baustelle":
            lab = 0
        else:
            lab = None
        out.append((fid, wkb.loads(bytes(gb)), lab))
        FIRST_SEEN[fid] = str(seen)[:7] if seen else None
    return out


FIRST_SEEN: dict = {}     # fid → first search month, filled by finds(): finds newer than the series are the edge


def window(n_quarters: int, today: dt.date | None = None) -> list[str]:
    from .history_q import quarters
    qs = quarters(2015, today)
    return qs[-n_quarters:]


def series(job, cfg: dict, con, region: str, fs: list, qs: list[str], radar: bool = True) -> dict:
    """quarterly series of the finds (cached per region and window)"""
    from . import history, history_local, history_q, inventory
    d = os.path.join(os.path.dirname(inventory.workdir(cfg, "x")), "nachfilter", region)
    groups = history.spatial_groups([(f, g) for f, g, _ in fs], float(cfg.get("ground_history_local_cell_km", 20)), 60)
    start = qs[0] + "-01"
    end = (dt.date.fromisoformat(qs[-1] + "-01") + dt.timedelta(days=95)).replace(day=1).isoformat()
    job.log(f"{region}: {len(fs)} Suchfunde in {len(groups)} Teilen, Reihe {history_q.qlabel(qs[0])}–{history_q.qlabel(qs[-1])}")
    job.total, job.done = len(groups), 0
    history_local.run_groups(job, cfg, groups, d, start, end, "quartal", int(cfg.get("ground_nachfilter_per_quarter", 3)))
    if radar:
        job.total, job.done = len(groups), 0
        history_local.run_groups(job, cfg, groups, os.path.join(d, "s1"), start, end, "quartal", 4, fn=history_local.group_series_s1)
    return history_q.load_series(d, groups)


def table(fs: list, ser: dict, qs: list[str], dating=None) -> tuple[np.ndarray, list]:
    from . import history_q
    X, ids = [], []
    for fid, g, _ in fs:
        F = history_q.feats(ser[fid], qs) if fid in ser else np.full((len(qs), len(history_q.FEATURES)), np.nan)
        pb = None
        if dating is not None and history_q.has_data(F).any():
            pb = np.full(len(qs), np.nan)
            ok = history_q.has_data(F)
            pb[ok] = dating.predict_proba(F[ok])[:, 1]
        try:
            sh = shape_features(g)
        except Exception:                                                # noqa: BLE001 – broken outline: no shape features
            sh = [float("nan")] * len(SHAPE)
        X.append(sh + ts_features(F, pb)), ids.append(fid)
    return np.array(X, dtype=float), ids


# -- model -------------------------------------------------------------------------------------------------------------

def fit(X, y, seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    w = np.where(y == 1, 0.5 / max(y.mean(), 1e-6), 0.5 / max(1 - y.mean(), 1e-6))
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
                                       l2_regularization=1.0, random_state=seed)
    m.fit(X, y, sample_weight=w)
    return m


def threshold_for(p: np.ndarray, y: np.ndarray, max_lost: float = MAX_LOST) -> float:
    """the highest threshold that rejects at most max_lost of the real plants"""
    pos = np.sort(p[y == 1])
    if not len(pos):
        return 0.0
    k = int(math.floor(max_lost * len(pos)))
    return float(pos[k] - 1e-9) if k < len(pos) else 0.0


def evaluate(X, y, regions: list[str], seed: int = 0) -> dict:
    """held-out scores: the other region where two regions have ≥ 30 labels of each kind, else five folds by row"""
    by = {}
    for i, r in enumerate(regions):
        by.setdefault(r, []).append(i)
    big = [r for r, ix in by.items() if (y[ix] == 1).sum() >= 30 and (y[ix] == 0).sum() >= 30]
    p = np.full(len(y), np.nan)
    if len(big) >= 2:
        folds = [np.array(by[r]) for r in by]
        how = "Region ausgelassen"
    else:
        h = np.array([int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 5 for i in range(len(y))])
        folds = [np.flatnonzero(h == k) for k in range(5)]
        how = "fünf Teile"
    for test in folds:
        tr = np.setdiff1d(np.arange(len(y)), test)
        if len(set(y[tr])) < 2 or not len(test):
            continue
        p[test] = fit(X[tr], y[tr], seed).predict_proba(X[test])[:, 1]
    ok = np.isfinite(p)
    # the threshold is chosen per fold in practice; here on the pooled held-out scores, then reported per region
    t = threshold_for(p[ok], y[ok])
    rep = {"pruefung": how, "schwelle": round(t, 4), "regionen": {}}
    for r, ix in by.items():
        ix = np.array([i for i in ix if ok[i]])
        if not len(ix):
            continue
        yy, pp = y[ix], p[ix]
        rep["regionen"][r] = {"echt": int((yy == 1).sum()), "falsch": int((yy == 0).sum()),
                              "echt_verloren": int(((pp < t) & (yy == 1)).sum()), "falsch_entfernt": int(((pp < t) & (yy == 0)).sum())}
    yy, pp = y[ok], p[ok]
    rep.update(echt=int((yy == 1).sum()), falsch=int((yy == 0).sum()), echt_verloren=int(((pp < t) & (yy == 1)).sum()),
               falsch_entfernt=int(((pp < t) & (yy == 0)).sum()))
    try:
        from sklearn.metrics import roc_auc_score
        rep["auc"] = round(float(roc_auc_score(yy, pp)), 4)
    except Exception:                                                    # noqa: BLE001
        rep["auc"] = None
    rep["anteil_entfernt"] = round(rep["falsch_entfernt"] / max(rep["falsch"], 1), 4)
    rep["anteil_verloren"] = round(rep["echt_verloren"] / max(rep["echt"], 1), 4)
    rep["besser"] = bool(rep["anteil_entfernt"] >= MIN_REMOVED and rep["anteil_verloren"] <= MAX_LOST)
    return rep


def active(cfg: dict):
    from . import coarse_model
    d = coarse_model.model_dir(cfg)
    try:
        a = json.load(open(os.path.join(d, ACTIVE)))
        import joblib
        return joblib.load(os.path.join(d, a["datei"]))
    except (OSError, ValueError, KeyError):
        return None


def apply(con, m: dict, fs: list, X: np.ndarray, ids: list, log=print) -> dict:
    """score the finds; open finds below the threshold are rejected (reason 'nachfilter'), earlier ones above it restored"""
    p = m["model"].predict_proba(X)[:, 1]
    t = m["report"]["schwelle"]
    # the current edge: a park built in the last quarters has a low mean "built" probability and looked like a false find –
    # the September–November search of 15 voivodeships (30.12.2026) lost more than half of its new finds this way. A find
    # whose last quarter reads "built" (dating model ≥ EDGE_P) is never rejected by the filter, only scored.
    k = FEATURES.index("p_gebaut_letzt")
    edge = np.nan_to_num(X[:, k], nan=0.0) >= EDGE_P
    # first seen in a search window that ends after the series: the series cannot show it yet (e.g. found in Sep–Nov, series
    # to Q3) – scored, not rejected
    qs = window(12)
    if qs:
        y, mo = int(qs[-1][:4]), int(qs[-1][5:7]) + 2           # last month of the series' last quarter
        last = f"{y}-{mo:02d}"
        edge = edge | np.array([(FIRST_SEEN.get(f) or "") > last for f in ids])
    lab = {f: l for f, _, l in fs}
    n = {"abgelehnt": 0, "wiederhergestellt": 0}
    for fid, pp, ed in zip(ids, p, edge):
        info = json.dumps({"p": round(float(pp), 3), "modell": m["name"], "schwelle": round(t, 3), "rand": bool(ed)})
        con.execute("UPDATE freiflaeche SET quellen = jsonb_set(COALESCE(quellen, '{}'::jsonb), '{nachfilter}', %s::jsonb) WHERE id = %s",
                    [info, fid])
        if lab.get(fid) is not None:
            continue                                                     # reviewed finds keep their decision
        cur = con.execute("SELECT pruefstatus, verwurf_grund FROM freiflaeche WHERE id = %s", [fid]).fetchone()
        if not cur:
            continue
        if pp < t and not ed and cur[0] != "verworfen":
            con.execute("UPDATE freiflaeche SET pruefstatus = 'verworfen', verwurf_grund = 'nachfilter', updated_at = now() WHERE id = %s", [fid])
            n["abgelehnt"] += 1
        elif (pp >= t or ed) and cur[0] == "verworfen" and cur[1] == "nachfilter":
            con.execute("UPDATE freiflaeche SET pruefstatus = 'kandidat', verwurf_grund = NULL, updated_at = now() WHERE id = %s", [fid])
            n["wiederhergestellt"] += 1
    return n


def make_sample(con, name: str, regions: list[str], n_rejected: int = 30, n_kept: int = 20, seed: str = "") -> dict:
    """blind check of the filter (Christoph, 26.12.2026): per region n_rejected finds the filter rejected (set open again, the
    filter's decision kept in quellen.erstpruefung) mixed with n_kept open finds it let through; the review list shows them as
    quellen.stichprobe = {name, nr, weg: abgelehnt | behalten}, without score; the decisions become training labels"""
    con.execute("UPDATE freiflaeche SET quellen = quellen - 'stichprobe' WHERE quellen->'stichprobe'->>'name' = %s", [name])
    pick = []
    for r in regions:
        rej = [x[0] for x in con.execute("""SELECT id FROM freiflaeche WHERE region = %s AND pruefstatus = 'verworfen'
                 AND verwurf_grund = 'nachfilter' ORDER BY md5(id || %s) LIMIT %s""", [r, seed, n_rejected]).fetchall()]
        kept = [x[0] for x in con.execute("""SELECT id FROM freiflaeche WHERE region = %s AND pruefstatus = 'kandidat'
                 AND herkunft = 'suche' AND quellen ? 'nachfilter' ORDER BY md5(id || %s) LIMIT %s""", [r, seed, n_kept]).fetchall()]
        pick += [(i, "abgelehnt") for i in rej] + [(i, "behalten") for i in kept]
    pick.sort(key=lambda x: hashlib.md5((x[0] + seed + "mix").encode()).hexdigest())
    for nr, (fid, weg) in enumerate(pick, 1):
        con.execute("""UPDATE freiflaeche SET
            quellen = quellen || jsonb_build_object('stichprobe', jsonb_build_object('name', %s::text, 'nr', %s::int, 'weg', %s::text))
                      || CASE WHEN pruefstatus = 'verworfen' THEN jsonb_build_object('erstpruefung',
                           jsonb_build_object('status', pruefstatus, 'grund', verwurf_grund)) ELSE '{}'::jsonb END,
            pruefstatus = 'kandidat', verwurf_grund = NULL, updated_at = now() WHERE id = %s""", [name, nr, weg, fid])
    return {w: sum(1 for _, x in pick if x == w) for w in ("abgelehnt", "behalten")}


def dissolve_sample(con, name: str) -> int:
    """end a blind sample: finds still undecided go back to the filter's decision (quellen.erstpruefung), decided ones keep
    the hand decision; the sample mark goes in both cases"""
    n = con.execute("""UPDATE freiflaeche SET pruefstatus = quellen->'erstpruefung'->>'status',
            verwurf_grund = quellen->'erstpruefung'->>'grund', quellen = quellen - 'erstpruefung', updated_at = now()
        WHERE quellen->'stichprobe'->>'name' = %s AND pruefstatus = 'kandidat'
          AND quellen->'erstpruefung'->>'grund' = 'nachfilter'""", [name]).rowcount
    con.execute("UPDATE freiflaeche SET quellen = quellen - 'stichprobe' WHERE quellen->'stichprobe'->>'name' = %s", [name])
    return n


def con_for(cfg):
    from . import store
    return store.connect(cfg)


def labelled_regions(con, min_labels: int = 20) -> list[str]:
    """regions with at least min_labels reviewed search finds (the filter learns and is checked there)"""
    return [r for (r,) in con.execute("""
      SELECT region FROM freiflaeche WHERE herkunft = 'suche' AND (pruefstatus IN ('manuell_geprueft', 'gegenprobe_bestaetigt')
        OR verwurf_grund LIKE 'manuell:%%') GROUP BY region HAVING count(*) >= %s ORDER BY region""", [min_labels]).fetchall()]


def run(job, cfg: dict):
    """params: regions (default de-brandenburg, pl-wielkopolskie), quarters (12), steps (series, train, apply, stichprobe),
    radar (true), stichprobe (name), n_abgelehnt (30), n_behalten (20)"""
    import joblib
    from . import coarse_model, history_q, inventory, store
    p = job.params
    regs = p.get("regions") or labelled_regions(con_for(cfg))
    steps = p.get("steps") or ["series", "train", "apply"]
    qs = window(int(p.get("quarters", 12)))
    con = store.connect(cfg)
    store.migrate(con)
    history_q.schema(con)
    if steps == ["stichprobe"]:
        if p.get("alte_stichprobe"):
            k = dissolve_sample(con, p["alte_stichprobe"])
            job.log(f"Stichprobe {p['alte_stichprobe']} aufgelöst, {k} offene Funde zurück auf die Entscheidung des Filters")
        n = make_sample(con, p.get("stichprobe") or f"nachfilter-{time.strftime('%Y-%m')}", regs,
                        int(p.get("n_abgelehnt", 30)), int(p.get("n_behalten", 20)), p.get("seed", ""))
        job.log(f"Blinde Stichprobe: {n['abgelehnt']} abgelehnte und {n['behalten']} durchgelassene Funde, gemischt")
        return
    dating = None
    df = os.path.join(os.path.dirname(inventory.workdir(cfg, "x")), "history_q", "modell.joblib")
    if os.path.exists(df):
        dating = joblib.load(df)["clf"]
    data = {}
    for r in regs:
        fs = finds(con, r)
        if not fs:
            continue
        ser = series(job, cfg, con, r, fs, qs, p.get("radar", True)) if "series" in steps else {}
        X, ids = table(fs, ser, qs, dating)
        data[r] = (fs, X, ids)
        job.log(f"{r}: {sum(1 for *_, l in fs if l == 1)} echte, {sum(1 for *_, l in fs if l == 0)} verworfene, "
                f"{sum(1 for *_, l in fs if l is None)} offene Suchfunde")
    d = coarse_model.model_dir(cfg)
    if "train" in steps:
        Xs, ys, rs = [], [], []
        for r, (fs, X, ids) in data.items():
            for (fid, _, l), x in zip(fs, X):
                if l is not None:
                    Xs.append(x), ys.append(l), rs.append(r)
        X, y = np.array(Xs), np.array(ys)
        rep = evaluate(X, y, rs)
        job.log(f"Nachfilter, Prüfung ({rep['pruefung']}): {rep['falsch_entfernt']} von {rep['falsch']} Fehlfunden entfernt "
                f"({rep['anteil_entfernt']:.0%}), {rep['echt_verloren']} von {rep['echt']} echten Anlagen verloren ({rep['anteil_verloren']:.1%}), "
                f"AUC {rep['auc']}")
        for r, v in rep["regionen"].items():
            job.log(f"  {r}: {v['falsch_entfernt']}/{v['falsch']} Fehlfunde entfernt, {v['echt_verloren']}/{v['echt']} echte verloren")
        name = f"nachfilter-{time.strftime('%Y-%m-%d')}.joblib"
        m = {"model": fit(X, y), "features": FEATURES, "quartale": qs, "report": rep, "name": name}
        try:
            imp = permutation_importance(m["model"], X, y)
            rep["wichtig"] = imp
            job.log("Wichtigste Merkmale: " + ", ".join(f"{k} {v:.3f}" for k, v in imp[:6]))
        except Exception:                                                # noqa: BLE001
            pass
        joblib.dump(m, os.path.join(d, name))
        json.dump(rep, open(os.path.join(d, name.replace(".joblib", ".json")), "w"), ensure_ascii=False, indent=1, default=str)
        prev = (json.load(open(os.path.join(d, ACTIVE))) if os.path.exists(os.path.join(d, ACTIVE)) else {}).get("bericht") or {}
        if rep["besser"] and prev.get("anteil_entfernt") is not None and rep["anteil_entfernt"] < prev["anteil_entfernt"] - 0.02:
            rep["besser"] = False                        # monthly run: not worse than the active filter (Christoph, 26.12.2026)
            job.log(f"Nachfilter entfernt {rep['anteil_entfernt']:.0%} statt bisher {prev['anteil_entfernt']:.0%} – der aktive bleibt")
        if rep["besser"]:
            json.dump({"datei": name, "seit": time.strftime("%Y-%m-%d %H:%M"), "bericht": rep},
                      open(os.path.join(d, ACTIVE), "w"), ensure_ascii=False, indent=1, default=str)
            job.log(f"Nachfilter {name} übernommen (Schwelle {rep['schwelle']:.3f})")
        else:
            job.log(f"Nachfilter nicht übernommen: verlangt ≥ {MIN_REMOVED:.0%} Fehlfunde entfernt bei ≤ {MAX_LOST:.0%} verlorenen Anlagen")
    if "apply" in steps:
        m = active(cfg)
        if m is None:
            job.log("Kein aktiver Nachfilter – nichts angewandt")
        else:
            for r, (fs, X, ids) in data.items():
                n = apply(con, m, fs, X, ids, job.log)
                job.log(f"{r}: {n['abgelehnt']} offene Funde abgelehnt, {n['wiederhergestellt']} wiederhergestellt")
                job.step(**n)


def permutation_importance(model, X, y, seed: int = 0) -> list[tuple[str, float]]:
    from sklearn.inspection import permutation_importance as pi
    r = pi(model, X, y, n_repeats=3, random_state=seed, scoring="roc_auc")
    return sorted(zip(FEATURES, r.importances_mean.tolist()), key=lambda x: -x[1])
