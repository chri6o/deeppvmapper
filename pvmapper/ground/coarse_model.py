"""Own coarse-search model with Sentinel-1 (decision Christoph, 04.12.2026: radar as an integral part of the search, not only
of the second check; docs/freiflaechen.md).

Per pixel: the Eurac Sentinel-2 input (10-band median), NDVI and the contrast of NIR and SWIR to the surroundings, plus radar
(local_s1.FEATURES: VV/VH median, temporal spread, contrast to the surroundings, VV−VH). A gradient-boosted classifier
(scikit-learn HistGradientBoosting, handles missing values) learns PV vs. not PV from our own labels:

* PV: OSM and TZ-SAM baseline plants, confirmed search finds, GRW plants built before the window;
* not PV: hand-rejected search finds (hard negatives), a ring 60–300 m around every plant, random pixels elsewhere.

A quarter of the training rows have their Sentinel-2 features removed, so the model also works on radar alone (winter,
persistent cloud). Brandenburg is held out of the training and serves for the evaluation (MaStR test).

Job kind 'ground_coarse_model', steps: 'features' (sample pixels of the training tiles), 'train', 'eval' (full tiles of
the evaluation regions, own model and Eurac side by side).
"""

from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

from . import local_s1, local_s2

S2_FEATURES = ["b02", "b03", "b04", "b05", "b06", "b07", "b08", "b8a", "b11", "b12", "ndvi", "nir_ctr", "swir_ctr"]
FEATURES = S2_FEATURES + local_s1.FEATURES
TRAIN_REGIONS = ["pl-wielkopolskie", "de-sachsen-anhalt", "de-sachsen", "de-thueringen", "de-mecklenburg-vorpommern"]
EVAL_REGIONS = ["de-brandenburg"]


# -- features ----------------------------------------------------------------------------------------------------------

def stack(g: dict, bbox: list, start: str, end: str, cfg: dict, med: np.ndarray | None = None, cancel=None):
    """(len(FEATURES), h, w) float32, the S2 median (for Eurac) and info"""
    info = {}
    if med is None:
        med, info = local_s2.s2_median(g, bbox, start, end, cfg, cancel)
    size = max(3, int(float(cfg.get("ground_s1_context_m", 300)) / g["transform"].a) | 1)
    out = np.full((len(FEATURES), g["height"], g["width"]), np.nan, np.float32)
    out[:10] = med
    with np.errstate(invalid="ignore", divide="ignore"):
        out[10] = (med[6] - med[2]) / (med[6] + med[2])
    out[11] = med[6] - local_s1.nan_mean_filter(med[6], size)
    out[12] = med[8] - local_s1.nan_mean_filter(med[8], size)
    t0 = time.time()
    s1, n = local_s1.stats(g, bbox, start, end, cfg, cancel)
    out[len(S2_FEATURES):] = s1
    info.update(s1_szenen=n, s1_sekunden=round(time.time() - t0, 1))
    return out, med, info


# -- labels ------------------------------------------------------------------------------------------------------------

def label_geoms(con, bbox: list, start: str) -> tuple[list, list]:
    """(positive, hard-negative) geometries (WGS84) within bbox"""
    from shapely import wkb
    env = "ST_MakeEnvelope(%s, %s, %s, %s, 4326)"
    pos = con.execute(f"""
      SELECT ST_AsBinary(geom_zaun) FROM freiflaeche
      WHERE geom_zaun && {env} AND pruefstatus <> 'verworfen'
        AND (herkunft IN ('bestand_osm', 'bestand_tzsam') OR pruefstatus IN ('manuell_geprueft', 'gegenprobe_bestaetigt'))
      UNION ALL
      SELECT ST_AsBinary(geom) FROM ground_grw
      WHERE geom && {env} AND (jahr < %s OR jahr = %s AND quartal < %s)""",
                      bbox + bbox + [int(start[:4]), int(start[:4]), (int(start[5:7]) - 1) // 3 + 1]).fetchall()
    neg = con.execute(f"""
      SELECT ST_AsBinary(geom_zaun) FROM freiflaeche
      WHERE geom_zaun && {env} AND pruefstatus = 'verworfen' AND verwurf_grund LIKE 'manuell:%%'""", bbox).fetchall()
    return [wkb.loads(bytes(r[0])) for r in pos], [wkb.loads(bytes(r[0])) for r in neg]


def rasterize(geoms: list, g: dict, buffer_m: float = 0) -> np.ndarray:
    from rasterio.features import rasterize as rz
    from .. import geo
    if not geoms:
        return np.zeros((g["height"], g["width"]), bool)
    epsg = f"EPSG:{g['crs'].to_epsg()}"
    shapes = []
    for x in geoms:
        p = geo.reproject(x, "EPSG:4326", epsg)
        shapes.append((p.buffer(buffer_m) if buffer_m else p, 1))
    return rz(shapes, out_shape=(g["height"], g["width"]), transform=g["transform"], fill=0, dtype="uint8").astype(bool)


def label_raster(con, g: dict, bbox: list, start: str) -> np.ndarray:
    """per pixel: 1 PV, 0 not PV, 2 hard negative, 3 ring (not PV, near a plant), 255 ignore (edge of a plant)"""
    pos, neg = label_geoms(con, bbox, start)
    p = rasterize(pos, g)
    near = rasterize(pos, g, 60)
    ring = rasterize(pos, g, 300) & ~near
    hard = rasterize(neg, g) & ~near
    lab = np.zeros((g["height"], g["width"]), np.uint8)
    lab[ring] = 3
    lab[hard] = 2
    lab[near & ~p] = 255
    lab[p] = 1
    return lab


def sample(feat: np.ndarray, lab: np.ndarray, rng, n_pos=30000, n_hard=20000, n_ring=20000, n_rand=60000):
    """rows (X, y, kind) of one tile"""
    valid = np.isfinite(feat[len(S2_FEATURES)]) | np.isfinite(feat[0])
    rows = []
    for kind, n in ((1, n_pos), (2, n_hard), (3, n_ring), (0, n_rand)):
        idx = np.flatnonzero((lab.ravel() == kind) & valid.ravel())
        if len(idx) > n:
            idx = rng.choice(idx, n, replace=False)
        rows.append((idx, kind))
    idx = np.concatenate([r[0] for r in rows])
    kind = np.concatenate([np.full(len(r[0]), r[1], np.uint8) for r in rows])
    X = feat.reshape(feat.shape[0], -1)[:, idx].T.astype(np.float32)
    return X, (kind == 1).astype(np.uint8), kind


def pick_tiles(con, region: str, ts: list[dict], n_pv: int, n_rand: int, seed: int = 0) -> list[dict]:
    """the tiles with most labelled PV area, plus some random ones (no PV bias)"""
    scored = []
    for t in ts:
        a = con.execute("""SELECT coalesce(sum(ST_Area(geom_zaun::geography)), 0) FROM freiflaeche
                           WHERE geom_zaun && ST_MakeEnvelope(%s, %s, %s, %s, 4326) AND pruefstatus <> 'verworfen'""",
                        t["bbox"]).fetchone()[0]
        scored.append((float(a), t))
    scored.sort(key=lambda x: -x[0])
    top = [t for a, t in scored[:n_pv] if a > 0]
    rest = [t for _, t in scored if t not in top]
    rng = np.random.default_rng(seed)
    extra = [rest[i] for i in rng.choice(len(rest), min(n_rand, len(rest)), replace=False)] if rest else []
    return top + extra


# -- model -------------------------------------------------------------------------------------------------------------

_models: dict[str, object] = {}


def model_dir(cfg: dict) -> str:
    from . import inventory
    d = os.path.join(os.path.dirname(inventory.workdir(cfg, "x")), "models")
    os.makedirs(d, exist_ok=True)
    return d


def load(name: str, cfg: dict):
    if name not in _models:
        import joblib
        _models[name] = joblib.load(os.path.join(model_dir(cfg), name))
    return _models[name]


def predict_proba(m: dict, feat: np.ndarray) -> np.ndarray:
    f, h, w = feat.shape
    X = feat.reshape(f, -1).T
    p = np.full(h * w, np.nan, np.float32)
    ok = np.isfinite(X[:, 0]) | np.isfinite(X[:, len(S2_FEATURES)])
    for i in range(0, len(X), 1_000_000):
        sl = slice(i, i + 1_000_000)
        o = ok[sl]
        if o.any():
            p[sl][o] = m["clf"].predict_proba(X[sl][o])[:, 1]
    return p.reshape(h, w)


def scan(g, bbox, start, end, med, name, cfg, cancel=None):
    """own model for one tile → (pv 0/1 with NaN outside the data, info)"""
    m = load(name, cfg)
    feat, _, info = stack(g, bbox, start, end, cfg, med, cancel)
    p = predict_proba(m, feat)
    pv = local_s2.opening(np.nan_to_num(p) >= float(cfg.get("ground_scan_threshold") or m["threshold"])).astype(np.float32)
    pv[np.isnan(p)] = np.nan
    return pv, info


def train(X: np.ndarray, y: np.ndarray, kind: np.ndarray, groups: np.ndarray, seed: int = 0, s2_dropout: float = 0.25):
    """HistGradientBoosting with tile-grouped validation; rows duplicated without S2 (radar only). Returns model dict."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    k = rng.random(len(X)) < s2_dropout
    X2 = X[k].copy()
    X2[:, :len(S2_FEATURES)] = np.nan
    X, y, kind, groups = np.vstack([X, X2]), np.concatenate([y, y[k]]), np.concatenate([kind, kind[k]]), \
        np.concatenate([groups, groups[k]])
    w = np.where(y == 1, 0.5 / max(y.mean(), 1e-6), 0.5 / max(1 - y.mean(), 1e-6))
    w[kind == 2] *= 3                                                    # hand-rejected look-alikes count more
    val = np.array([int(hashlib.md5(str(t).encode()).hexdigest(), 16) % 5 == 0 for t in groups])
    clf = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0,
                                         early_stopping=False, random_state=seed)
    clf.fit(X[~val], y[~val], sample_weight=w[~val])
    p = clf.predict_proba(X[val])[:, 1]
    s2 = np.isfinite(X[val][:, 0])
    rep = {"rows": int(len(X)), "val_rows": int(val.sum()), "pos_share": round(float(y.mean()), 3),
           "auc_val": round(float(roc_auc_score(y[val], p)), 4) if len(set(y[val])) > 1 else None,
           "auc_val_radar_only": round(float(roc_auc_score(y[val][~s2], p[~s2])), 4) if len(set(y[val][~s2])) > 1 else None}
    # threshold: best F1 on validation pixels (with S2)
    best = (0.5, 0)
    for t in np.arange(0.3, 0.96, 0.05):
        pr = p[s2] >= t
        tp = (pr & (y[val][s2] == 1)).sum()
        f1 = 2 * tp / max(pr.sum() + (y[val][s2] == 1).sum(), 1)
        if f1 > best[1]:
            best = (round(float(t), 2), float(f1))
    rep.update(threshold=best[0], f1_val=round(best[1], 3))
    clf.fit(X, y, sample_weight=w)                                       # final model on everything
    return {"clf": clf, "features": FEATURES, "threshold": best[0], "report": rep}


# -- evaluation --------------------------------------------------------------------------------------------------------

def compare(pv: np.ndarray, lab: np.ndarray, valid: np.ndarray, min_px: int = 50) -> dict:
    """plant-level recall (labelled plants ≥ min_px hit by a find) and finds without a plant nearby (count, ha)"""
    from scipy import ndimage
    pos = lab == 1
    near = (lab == 1) | (lab == 255)
    lp, n = ndimage.label(pos & valid)
    rec = hit = 0
    if n:
        idx = range(1, n + 1)
        sz = ndimage.sum(pos, lp, idx)
        h = ndimage.maximum(pv.astype(np.uint8), lp, idx) > 0
        rec, hit = int((sz >= min_px).sum()), int(((sz >= min_px) & h).sum())
    lf, m = ndimage.label(pv & valid)
    fp = fp_px = 0
    if m:
        idx = range(1, m + 1)
        sz = ndimage.sum(pv & valid, lf, idx)
        on = ndimage.maximum(near.astype(np.uint8), lf, idx) > 0
        big = sz >= 20
        fp, fp_px = int((big & ~on).sum()), int(sz[big & ~on].sum())
    return {"anlagen": rec, "gefunden": hit, "fehlfunde": fp, "fehlfunde_ha": round(fp_px / 100, 1), "funde_px": int((pv & valid).sum())}


# -- job ---------------------------------------------------------------------------------------------------------------

def run(job, cfg: dict):
    """job kind 'ground_coarse_model': params step (features | train | eval | all), month (window end, default 2026-09),
    regions / eval_regions, tiles_pv / tiles_rand per region, model (for eval)"""
    from . import coarse, inventory, store
    p = job.params
    month = p.get("month") or "2026-09"
    start, end = coarse.window(month)
    base = os.path.join(os.path.dirname(inventory.workdir(cfg, "x")), "coarse_model", month)
    con = store.connect(cfg)
    steps = ["features", "train", "eval"] if (p.get("step") or "all") == "all" else [p["step"]]
    name = p.get("model")

    def region_tiles(r):
        geom = inventory.read_poly(open(os.path.join(inventory.workdir(cfg, r), "region.poly")).read())
        return coarse.tiles(geom, float(cfg.get("ground_tile_km", 20)))

    if "features" in steps:
        regs = p.get("regions") or TRAIN_REGIONS
        plan = []
        for r in regs:
            if not os.path.exists(os.path.join(inventory.workdir(cfg, r), "region.poly")):
                job.log(f"{r}: keine Region (region.poly) – übersprungen")
                continue
            ts = pick_tiles(con, r, region_tiles(r), int(p.get("tiles_pv", 12)), int(p.get("tiles_rand", 4)))
            plan += [(r, t) for t in ts]
        job.total, job.done = len(plan), 0
        job.log(f"Merkmale {start} – {end}: {len(plan)} Kacheln in {len(regs)} Regionen (Sentinel-2 und Sentinel-1, lokal)")
        rng = np.random.default_rng(0)
        for r, t in plan:
            f = os.path.join(base, "train", r, t["id"] + ".npz")
            if os.path.exists(f):
                job.step()
                continue
            job.check_cancel()
            t0 = time.time()
            try:
                g = local_s2.grid(t["bbox"])
                feat, _, info = stack(g, t["bbox"], start, end, cfg, None, job.check_cancel)
                lab = label_raster(con, g, t["bbox"], start)
                X, y, kind = sample(feat, lab, rng)
            except Exception as e:                                          # noqa: BLE001
                if type(e).__name__ == "Cancelled":
                    raise
                job.log(f"{r} {t['id']}: {type(e).__name__}: {str(e)[:200]}")
                job.step(fehler=1)
                continue
            os.makedirs(os.path.dirname(f), exist_ok=True)
            np.savez_compressed(f + ".part.npz", X=X, y=y, kind=kind)
            os.replace(f + ".part.npz", f)
            job.step(kacheln=1)
            if job.done <= 2 or job.done % 10 == 0:
                job.log(f"{r} {t['id']}: {int(y.sum())} PV-Pixel, {len(y)} Zeilen, S1 {info.get('s1_szenen')} Szenen, "
                        f"{(time.time() - t0) / 60:.1f} min")

    if "train" in steps:
        import glob
        import joblib
        files = sorted(glob.glob(os.path.join(base, "train", "*", "*.npz")))
        if not files:
            raise RuntimeError("keine Trainingsmerkmale – zuerst Schritt 'features'")
        parts = [np.load(f) for f in files]
        X = np.vstack([q["X"] for q in parts])
        y = np.concatenate([q["y"] for q in parts])
        kind = np.concatenate([q["kind"] for q in parts])
        groups = np.concatenate([np.full(len(q["y"]), i) for i, q in enumerate(parts)])
        job.log(f"Training: {len(files)} Kacheln, {len(y)} Zeilen, {int(y.sum())} PV")
        m = train(X, y, kind, groups)
        name = name or f"grob-s1s2-{time.strftime('%Y-%m-%d')}.joblib"
        m["report"].update(month=month, tiles=len(files), regions=sorted({os.path.basename(os.path.dirname(f)) for f in files}))
        joblib.dump(m, os.path.join(model_dir(cfg), name))
        json.dump(m["report"], open(os.path.join(model_dir(cfg), name.replace(".joblib", ".json")), "w"), indent=1)
        _models.pop(name, None)
        job.log(f"Modell {name}: AUC {m['report']['auc_val']} (nur Radar {m['report']['auc_val_radar_only']}), "
                f"Schwelle {m['threshold']}, F1 {m['report']['f1_val']}")

    if "eval" in steps:
        if not name:
            cands = sorted(f for f in os.listdir(model_dir(cfg)) if f.startswith("grob-s1s2-") and f.endswith(".joblib"))
            if not cands:
                raise RuntimeError("kein eigenes Grobsuch-Modell – zuerst Schritt 'train'")
            name = cands[-1]
        m = load(name, cfg)
        thr = float(p.get("threshold") or m["threshold"])
        regs = p.get("eval_regions") or EVAL_REGIONS
        plan = [(r, t) for r in regs for t in region_tiles(r)]
        if p.get("max_tiles"):
            plan = plan[: int(p["max_tiles"])]
        job.total, job.done = len(plan), 0
        job.log(f"Auswertung {name} (Schwelle {thr}) gegen Eurac: {len(plan)} Kacheln in {', '.join(regs)}")
        tot = {"eigen": {}, "eurac": {}, "eigen_nur_radar": {}}
        ed = os.path.join(base, "eval", name.replace(".joblib", ""))
        os.makedirs(ed, exist_ok=True)
        for r, t in plan:
            f = os.path.join(ed, f"{r}_{t['id']}.json")
            if not os.path.exists(f):
                job.check_cancel()
                try:
                    g = local_s2.grid(t["bbox"])
                    feat, med, _ = stack(g, t["bbox"], start, end, cfg, None, job.check_cancel)
                    lab = label_raster(con, g, t["bbox"], start)
                    valid = np.isfinite(med[0]) & np.isfinite(feat[len(S2_FEATURES)])
                    own = local_s2.opening(np.nan_to_num(predict_proba(m, feat)) >= thr).astype(bool)
                    rad = feat.copy()
                    rad[:len(S2_FEATURES)] = np.nan
                    own_r = local_s2.opening(np.nan_to_num(predict_proba(m, rad)) >= thr).astype(bool)
                    eu = local_s2.eurac(med, cfg).astype(bool)
                    res = {"eigen": compare(own, lab, valid), "eurac": compare(eu, lab, valid),
                           "eigen_nur_radar": compare(own_r, lab, valid)}
                except Exception as e:                                      # noqa: BLE001
                    if type(e).__name__ == "Cancelled":
                        raise
                    job.log(f"{r} {t['id']}: {type(e).__name__}: {str(e)[:200]}")
                    job.step(fehler=1)
                    continue
                json.dump(res, open(f, "w"))
            res = json.load(open(f))
            for k in tot:
                for a, v in res[k].items():
                    tot[k][a] = round(tot[k].get(a, 0) + v, 1)
            job.step(kacheln=1)
        for k, v in tot.items():
            rec = v.get("gefunden", 0) / max(v.get("anlagen", 0), 1)
            job.log(f"{k}: {v.get('gefunden', 0)}/{v.get('anlagen', 0)} Anlagen gefunden ({rec:.0%}), "
                    f"{v.get('fehlfunde', 0)} Fehlfunde ({v.get('fehlfunde_ha', 0)} ha)")
        json.dump(tot, open(os.path.join(ed, "summe.json"), "w"), indent=1)
