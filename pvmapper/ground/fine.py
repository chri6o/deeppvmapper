"""Orthophoto check of the coarse-search finds ("Luftbild-Prüfung", docs/freiflaechen.md › Feinprüfung, decisions Christoph
30.11.2026).

The coarse search (Sentinel-2, 10 m) and the second check still leave many false alarms in Poland. This step looks at the
official orthophoto of every candidate, but only where the photo is recent enough to show the plant:

1. `dates`: acquisition month of the orthophoto at the candidate. GUGiK's WMS with a TIME dimension (HighResolutionTime)
   returns, for a time T, the newest photo up to T; probing T backwards (a small chip per year, then per month) finds the
   month the current photo was taken. Only small chips around candidates are requested (no bulk download, GUGiK rules).
2. `chips`: an RGB chip per candidate (polygon + 20 m, at most 384 px) and the polygon as a mask.
3. `train`: a small image classifier (ResNet-18, 4 channels: RGB + polygon mask) learns "PV modules visible" from the areas
   checked by hand (they were judged on the photo) and from plants known before 2022 (OSM/MaStR) in Brandenburg/Saxony-Anhalt.
   Test: the hand-checked Polish areas.
4. `decide`: per candidate
      photo newer than the build month (Sentinel-2 history) and PV visible   → empfehlung 'bestaetigen'
      photo newer and no PV visible, Sentinel-2 shows no construction        → 'verwerfen'
      photo older than the plant (or no build month and photo older than first seen) → Sentinel-2 history decides:
          construction found → 'pruefen' (plant probably built after the photo), none → 'verwerfen'
   The recommendation goes to quellen.feinpruefung and sorts the review list; nothing is rejected automatically.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import hashlib
import os
import pickle
import random

import numpy as np
from shapely import wkb

from .. import geo, sources
from . import inventory, store

TIME_URL = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/ORTO/WMS/HighResolutionTime"
# 25-cm layer (layer 'Raster'): the high-resolution one only covers towns and some flights – 889 of 1507 search finds in
# Wielkopolskie were blank there (01.12.2026); it is also often newer in the countryside
STD_TIME_URL = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/ORTO/WMS/StandardResolutionTime"
FIRST_YEAR = 2012
CHIP_PX = 384


# -- 1. acquisition month ----------------------------------------------------------------------------------------------

def time_source(kind: str = "high") -> sources.Source:
    """GUGiK HighResolutionTime (kind 'high') or StandardResolutionTime ('std') as a Source (EPSG:2180, polite: two requests
    at a time, 0.5 s apart). Without TIME both return the newest photo."""
    if kind == "std":
        return sources.Source(id="pl-gugik-std-time", name="GUGiK StandardResolutionTime", type="wms", url=STD_TIME_URL,
                              layers="Raster", crs="EPSG:2180", native_resolution_m=0.25, concurrency=2, min_interval_s=0.5)
    return sources.Source(id="pl-gugik-time", name="GUGiK HighResolutionTime", type="wms", url=TIME_URL, layers="Image",
                          crs="EPSG:2180", native_resolution_m=0.25, concurrency=2, min_interval_s=0.5)


def newest_photo(poly, today: dt.date | None = None, month_fn=None) -> tuple[str | None, str | None]:
    """(month, 'high' | 'std'): the high-resolution layer first; the 25-cm layer where that is blank or older than a year,
    the newer of the two wins"""
    today = today or dt.date.today()
    fn = month_fn or (lambda kind: photo_month(time_source(kind), poly, today))
    hi = fn("high")
    limit = f"{today.year - 1}-{today.month:02d}"
    if hi and hi >= limit:
        return hi, "high"
    std = fn("std")
    if std and (not hi or std > hi):
        return std, "std"
    return (hi, "high") if hi else (None, None)


def _probe(src: sources.Source, win, t: str | None) -> np.ndarray:
    from dataclasses import replace
    s = replace(src, extra_params={"TIME": t} if t else {})
    return s.fetch(win).astype(np.int16)


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return float(np.abs(a - b).mean()) < 4.0


def _blank(a: np.ndarray) -> bool:
    return float(a.std()) < 2.0


def photo_month(src: sources.Source, poly, today: dt.date | None = None) -> str | None:
    """month (YYYY-MM) of the newest photo at the polygon's centre: the earliest TIME that still returns the current image"""
    today = today or dt.date.today()
    win = geo.window_around(poly.centroid.buffer(1e-4), src.crs, 1.0, 0, 48)
    cur = _probe(src, win, None)
    if _blank(cur):
        return None
    year = None
    for y in range(today.year - 1, FIRST_YEAR - 1, -1):          # end of year y still shows it → taken in y or earlier
        img = _probe(src, win, f"{y}-12-01")
        if _blank(img) or not _same(img, cur):
            year = y + 1
            break
    if year is None:
        return f"{FIRST_YEAR}-01"
    lo, hi = 1, 12 if year < today.year else today.month             # binary search: first month that shows it
    while lo < hi:
        mid = (lo + hi) // 2
        img = _probe(src, win, f"{year}-{mid:02d}-28")
        if not _blank(img) and _same(img, cur):
            hi = mid
        else:
            lo = mid + 1
    return f"{year}-{lo:02d}"


# -- 2. chips ----------------------------------------------------------------------------------------------------------

def chip(src: sources.Source, poly, px: int = CHIP_PX) -> tuple[np.ndarray, np.ndarray]:
    """RGB chip of the polygon + 20 m (square, at most px wide, never finer than the source) and the polygon mask"""
    from PIL import Image, ImageDraw
    m = geo.reproject(poly, "EPSG:4326", "EPSG:3035")
    x0, y0, x1, y1 = m.bounds
    side = max(x1 - x0, y1 - y0) + 40
    res = max(src.native_resolution_m, side / px)
    win = geo.window_around(poly, src.crs, res, 20, px)
    img = src.fetch(win)
    mask = Image.new("L", (win.width, win.height), 0)
    d = ImageDraw.Draw(mask)
    g = geo.reproject(poly, "EPSG:4326", win.crs)
    gt = win.geotransform
    for part in getattr(g, "geoms", [g]):
        d.polygon([((x - gt[0]) / gt[1], (y - gt[3]) / gt[5]) for x, y in part.exterior.coords], fill=255)
    out = np.asarray(Image.fromarray(img).resize((px, px), Image.BILINEAR))
    return out, np.asarray(mask.resize((px, px), Image.NEAREST))


def chip_dir(cfg: dict) -> str:
    d = os.path.join(cfg.get("ground_dir") or os.path.join(cfg.get("jobs_dir") or "jobs", "_ground"), "fine")
    os.makedirs(os.path.join(d, "chips"), exist_ok=True)
    return d


def save_chip(d: str, fid: str, img: np.ndarray, mask: np.ndarray):
    from PIL import Image
    Image.fromarray(img).save(os.path.join(d, "chips", fid + ".jpg"), quality=90)
    Image.fromarray(mask).save(os.path.join(d, "chips", fid + ".mask.png"))


def load_chip(d: str, fid: str) -> np.ndarray | None:
    from PIL import Image
    p = os.path.join(d, "chips", fid + ".jpg")
    if not os.path.exists(p):
        return None
    img = np.asarray(Image.open(p).convert("RGB"))
    mask = np.asarray(Image.open(os.path.join(d, "chips", fid + ".mask.png")))
    return np.dstack([img, mask])


def training_rows(con) -> list[tuple[str, str, int, str]]:
    """(id, region, label, split) – hand decisions everywhere; in Germany also plants known before 2022 (OSM/TZ-SAM with a
    MaStR unit commissioned before 2022, or an automatic MaStR confirmation of such a unit). Poland's hand decisions are the
    test set (the model is to work there)."""
    rows = con.execute("""
      SELECT id, region, CASE WHEN pruefstatus = 'verworfen' THEN 0 ELSE 1 END, land
      FROM freiflaeche WHERE pruefstatus = 'manuell_geprueft' OR (pruefstatus = 'verworfen' AND verwurf_grund LIKE 'manuell:%%')
      UNION ALL
      SELECT f.id, f.region, 1, f.land FROM freiflaeche f
      WHERE f.land = 'DE' AND f.herkunft <> 'suche' AND f.pruefstatus <> 'verworfen' AND EXISTS (
        SELECT 1 FROM ground_register_match m JOIN ground_register r USING (source, unit_id)
        WHERE m.fid = f.id AND r.start_date < '2022-01-01')""").fetchall()
    seen, out = set(), []
    for fid, reg, lab, land in rows:
        if fid in seen:
            continue
        seen.add(fid)
        out.append((fid, reg, lab, "test" if land == "PL" else "train"))
    return out


# -- 3. model ----------------------------------------------------------------------------------------------------------

def _net(pretrained: bool = True, log=print):
    import torch
    import torch.nn as nn
    import torchvision
    m = None
    if pretrained:
        try:
            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        except Exception as e:                                       # noqa: BLE001 – offline: from scratch
            log(f"Vortrainierte Gewichte nicht verfügbar ({type(e).__name__}) – trainiere ohne.")
    if m is None:
        m = torchvision.models.resnet18(weights=None)
    old = m.conv1                                                    # 4th channel: the polygon mask
    new = nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :3] = old.weight
    m.conv1 = new
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


_net_orig = _net


def _tensor(batch: np.ndarray):
    import torch
    x = torch.from_numpy(batch).float().permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406, 0.5]).view(1, 4, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225, 0.5]).view(1, 4, 1, 1)
    return (x - mean) / std


def _aug(a: np.ndarray, rng) -> np.ndarray:
    a = np.rot90(a, rng.integers(4))
    if rng.random() < 0.5:
        a = a[:, ::-1]
    return np.ascontiguousarray(a)


def train(cfg: dict, items: list[tuple[str, int, str]], name: str, epochs: int = 8, log=print, device: str | None = None) -> dict:
    """items: (id, label, split). Returns the report (test = Polish hand decisions)."""
    import torch
    from ..models import pick_device
    d = chip_dir(cfg)
    data = [(fid, lab, sp, load_chip(d, fid)) for fid, lab, sp in items]
    data = [x for x in data if x[3] is not None]
    tr = [x for x in data if x[2] != "test"]
    te = [x for x in data if x[2] == "test"]
    if len(tr) < 40 or len({x[1] for x in tr}) < 2:
        raise RuntimeError(f"Zu wenige Ausschnitte fürs Training ({len(tr)}).")
    dev = device or pick_device()
    torch.manual_seed(1)
    net = _net(log=log).to(dev)
    pos = sum(x[1] for x in tr)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(tr) - pos) / max(pos, 1)], device=dev))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(1)
    random.seed(1)
    val = [x for c in (0, 1) for x in [z for z in tr if z[1] == c][::6]]     # every sixth of each class: choosing the epoch
    vid = {id(x) for x in val}
    fit = [x for x in tr if id(x) not in vid]
    best, best_state = -1.0, None
    for ep in range(epochs):
        net.train()
        random.shuffle(fit)
        for i in range(0, len(fit), 16):
            b = fit[i:i + 16]
            x = _tensor(np.stack([_aug(z[3], rng) for z in b])).to(dev)
            y = torch.tensor([[float(z[1])] for z in b], device=dev)
            opt.zero_grad()
            loss = lossf(net(x), y)
            loss.backward()
            opt.step()
        s = predict_arrays(net, [z[3] for z in val], dev)
        auc = _auc([z[1] for z in val], s)
        auc = 0.5 if math.isnan(auc) else auc
        log(f"Epoche {ep + 1}/{epochs}: AUC Validierung {auc:.3f}")
        if auc > best or best_state is None:
            best, best_state = auc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    sv = predict_arrays(net, [z[3] for z in val], dev)
    thr = _threshold([z[1] for z in val], sv)
    rep = {"name": name, "n_train": len(tr), "n_test": len(te), "auc_val": round(best, 3), "schwelle": round(thr, 3)}
    if te:
        st = predict_arrays(net, [z[3] for z in te], dev)
        y = [z[1] for z in te]
        rep["test"] = {"auc": round(_auc(y, st), 3), "pv": sum(y), "keine_pv": len(y) - sum(y),
                       "pv_erkannt": int(sum(1 for a, b in zip(y, st) if a == 1 and b >= thr)),
                       "keine_pv_erkannt": int(sum(1 for a, b in zip(y, st) if a == 0 and b < thr))}
    out = chip_dir(cfg)
    torch.save({"state": best_state, "threshold": thr}, os.path.join(out, f"{name}.pt"))
    json.dump(rep, open(os.path.join(out, f"{name}.json"), "w"), ensure_ascii=False, indent=1)
    t = rep.get("test") or {}
    log(f"Luftbild-Modell {name}: {len(tr)} Ausschnitte Training, AUC Validierung {best:.3f}, Schwelle {thr:.2f}"
        + (f"; Test Polen: AUC {t['auc']}, PV erkannt {t['pv_erkannt']}/{t['pv']}, keine PV erkannt {t['keine_pv_erkannt']}/{t['keine_pv']}"
           if t else ""))
    return rep


def predict_arrays(net, arrays: list[np.ndarray], dev) -> list[float]:
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(arrays), 32):
            x = _tensor(np.stack(arrays[i:i + 32])).to(dev)
            out += torch.sigmoid(net(x)).squeeze(1).cpu().tolist()
    return out


def _auc(y, s) -> float:
    pos = [b for a, b in zip(y, s) if a == 1]
    neg = [b for a, b in zip(y, s) if a == 0]
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def _threshold(y, s, target: float = 0.9) -> float:
    """highest threshold that keeps `target` of the positives"""
    pos = sorted(b for a, b in zip(y, s) if a == 1)
    return float(pos[int(math.floor((1 - target) * len(pos)))]) if pos else 0.5


def load(cfg: dict, name: str, dev):
    import torch
    ck = torch.load(os.path.join(chip_dir(cfg), f"{name}.pt"), map_location="cpu")
    net = _net(pretrained=False)
    net.load_state_dict(ck["state"])
    return net.to(dev), ck["threshold"]


# -- 4. decision -------------------------------------------------------------------------------------------------------

def make_sample(con, region: str, name: str, n_photo: int, n_sat: int, seed: str) -> dict:
    """mark a random, mixed sample of the confirmed search finds – n_photo confirmed on the orthophoto, n_sat by satellite –
    as quellen.stichprobe = {name, nr, weg}; the review list shows it blind (no recommendation, no score)"""
    con.execute("UPDATE freiflaeche SET quellen = quellen - 'stichprobe' WHERE region = %s AND quellen->'stichprobe'->>'name' = %s",
                [region, name])
    pick = {}
    for weg, n, like in (("luftbild", n_photo, "PV auf dem Luftbild%"), ("satellit", n_sat, "Satellit%")):
        pick[weg] = [r[0] for r in con.execute("""
          SELECT id FROM freiflaeche WHERE region = %s AND herkunft = 'suche' AND pruefstatus = 'kandidat'
            AND quellen->'feinpruefung'->>'empfehlung' = 'bestaetigen' AND quellen->'feinpruefung'->>'grund' LIKE %s
          ORDER BY md5(id || %s) LIMIT %s""", [region, like, seed, n]).fetchall()]
    allp = [(i, w) for w, ids in pick.items() for i in ids]
    allp.sort(key=lambda x: hashlib.md5((x[0] + seed + "mix").encode()).hexdigest())
    for nr, (fid, weg) in enumerate(allp, 1):
        con.execute("UPDATE freiflaeche SET quellen = quellen || jsonb_build_object('stichprobe', jsonb_build_object("
                    "'name', %s::text, 'nr', %s::int, 'weg', %s::text)) WHERE id = %s", [name, nr, weg, fid])
    return {"name": name, "luftbild": len(pick["luftbild"]), "satellit": len(pick["satellit"])}


def sample_result(con, name: str) -> dict:
    """hand decisions in a sample by route: confirmed / rejected / open"""
    rows = con.execute("""SELECT quellen->'stichprobe'->>'weg', pruefstatus, count(*) FROM freiflaeche
                          WHERE quellen->'stichprobe'->>'name' = %s GROUP BY 1, 2""", [name]).fetchall()
    out: dict = {}
    for weg, st, n in rows:
        k = "richtig" if st in ("manuell_geprueft", "gegenprobe_bestaetigt") else "falsch" if st == "verworfen" else "offen"
        out.setdefault(weg, {"richtig": 0, "falsch": 0, "offen": 0})[k] += n
    return out


def _months_before(ym: str, n: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7]) - n
    while m < 1:
        y, m = y - 1, m + 12
    return f"{y}-{m:02d}"


# second-check score (incl. Sentinel-1): sure enough to confirm / to reject with a photo. Off (2 / -1) until calibrated on the
# hand reviews: with model 2026-09b only 5 of 11 reviewed PL finds with score >= 0.95 were PV, and 8 of 34 with <= 0.10 were PV
# (02.12.2026). Set ground_fine_score_hi / _lo once a model reaches about 90 % in both tails.
SCORE_HI, SCORE_LO = 2.0, -1.0


def decide(photo: str | None, p_pv: float | None, thr: float, built: str | None, s2_status: str | None, first_seen: str | None,
           grw: dict | None = None, score: float | None = None, hi: float = SCORE_HI, lo: float = SCORE_LO,
           sat_hi: float = 0.95, osm: dict | None = None, sat_confirm: float = 2.0) -> dict:
    """rules on the photo and the history (_decide), then the second-check score (incl. Sentinel-1; Christoph 02.12.2026):
    an open case with a sure score is confirmed, an open case with a low score and a photo without PV rejected, and a
    rejection against a sure score goes back to the hand check"""
    if osm and osm.get("id"):                 # mapped in OpenStreetMap since the search found it (osm_link)
        when = (osm.get("start_date") or "")[:7]
        lbl = f"in OpenStreetMap kartiert{' (' + osm['name'] + ')' if osm.get('name') else ''}{', Inbetriebnahme ' + when if when else ''}"
        if photo and p_pv is not None and p_pv < thr and when and photo > when:
            return {"empfehlung": "pruefen", "grund": f"{lbl}, aber keine PV auf dem Luftbild {photo}"}
        return {"empfehlung": "bestaetigen", "grund": lbl}
    d = _decide(photo, p_pv, thr, built, s2_status, first_seen, grw)
    if score is None:
        return d
    # satellite route for plants built after the newest orthophoto (decision Christoph 02.12.2026): PL hand reviews 18 of 20
    # new plants ≥ 0.95, 2 of 42 rejected finds
    # off by default since the blind sample (03.12.2026: only 5 of 19 satellite-confirmed finds were PV); sat_hi < 1 turns it on
    if score >= sat_confirm and d["empfehlung"] != "bestaetigen" and s2_status == "gebaut" and built and (not photo or built > photo):
        return {"empfehlung": "bestaetigen", "grund": f"Satellit: Bau {built} nach dem Luftbild {photo or '–'}, Nachprüf-Modell {score:.2f}"}
    recent = bool(photo and first_seen) and photo >= _months_before(first_seen[:7], 3)
    if score >= sat_hi and d["empfehlung"] == "verwerfen" and not recent and not (p_pv is not None and photo and built and built <= photo):
        return {"empfehlung": "pruefen", "grund": f"{d['grund']}, aber Nachprüf-Modell {score:.2f} – Bau nach dem Luftbild möglich"}
    sc = f"Nachprüf-Modell {score:.2f}"
    if d["empfehlung"] == "pruefen" and score >= hi and s2_status != "keine_aenderung":
        return {"empfehlung": "bestaetigen", "grund": f"{sc} (sicher); vorher: {d['grund']}"}
    if d["empfehlung"] == "pruefen" and score <= lo and photo and p_pv is not None and p_pv < thr:
        return {"empfehlung": "verwerfen", "grund": f"{sc} (niedrig) und keine PV auf dem Luftbild {photo}"}
    if d["empfehlung"] == "verwerfen" and score >= hi:
        return {"empfehlung": "pruefen", "grund": f"Widerspruch: {d['grund']}, aber {sc}"}
    return d


def _decide(photo: str | None, p_pv: float | None, thr: float, built: str | None, s2_status: str | None, first_seen: str | None,
            grw: dict | None = None) -> dict:
    """recommendation from the photo month, the PV probability on the photo and the Sentinel-2 history
    (built = build month 'YYYY-MM' from history, s2_status = ground_history status: gebaut | vor | keine_aenderung | …;
    grw = quellen.grw, a Global Renewables Watch plant overlapping the find: independent detection on PlanetScope)"""
    if grw and grw.get("jahr"):
        when = f"{grw['jahr']}-Q{grw.get('quartal') or '?'}"
        gm = f"{grw['jahr']}-{3 * int(grw.get('quartal') or 4):02d}"
        if photo and p_pv is not None and p_pv < thr and photo > gm:
            return {"empfehlung": "pruefen", "grund": f"Global Renewables Watch: Bau {when}, aber keine PV auf dem Luftbild {photo}"}
        return {"empfehlung": "bestaetigen", "grund": f"Global Renewables Watch: Bau {when}"}
    ref = built or (first_seen[:7] if first_seen else None)          # the plant existed at the latest by then
    if photo and p_pv is not None and (built is None and s2_status != "gebaut" or (ref and photo > ref)):
        if p_pv >= thr:
            return {"empfehlung": "bestaetigen", "grund": f"PV auf dem Luftbild {photo}"}
        if s2_status in ("gebaut",) and built and built >= photo:
            return {"empfehlung": "pruefen", "grund": f"keine PV auf dem Luftbild {photo}, Sentinel-2: Bau {built}"}
        recent = bool(first_seen) and photo >= _months_before(first_seen[:7], 3)    # inside the scan window: the plant was there
        if s2_status in ("keine_aenderung", "vor") or s2_status is None and recent:
            return {"empfehlung": "verwerfen", "grund": f"keine PV auf dem Luftbild {photo}"
                    + (", Sentinel-2 ohne Bau" if s2_status == "keine_aenderung" else "")}
        if s2_status is None:                     # a photo before the scan window cannot rule out a plant built since (01.12.2026: 6 of 20 confirmed, one with a May photo)
            return {"empfehlung": "pruefen", "grund": f"keine PV auf dem Luftbild {photo} (vor dem Suchfenster), Sentinel-2-Rückschau fehlt"}
        return {"empfehlung": "pruefen", "grund": f"keine PV auf dem Luftbild {photo}, Sentinel-2 unklar"}
    # photo too old (or none): Sentinel-2 history decides
    if s2_status == "gebaut":
        return {"empfehlung": "pruefen", "grund": f"Luftbild {photo or 'fehlt'} älter als der Bau ({built}) – Satellitenbild ansehen"}
    if s2_status == "keine_aenderung":
        return {"empfehlung": "verwerfen", "grund": f"Luftbild {photo or 'fehlt'} zu alt, Sentinel-2 zeigt keinen Bau"}
    return {"empfehlung": "pruefen", "grund": f"Luftbild {photo or 'fehlt'}, Sentinel-2-Rückschau fehlt"}


# -- job ---------------------------------------------------------------------------------------------------------------

def _candidates(con, region: str, ids=None) -> list:
    q = ("SELECT id, ST_AsBinary(geom_zaun), first_seen, quellen FROM freiflaeche WHERE region = %s AND herkunft = 'suche' "
         "AND pruefstatus <> 'verworfen'")
    a = [region]
    if ids:
        q += " AND id = ANY(%s)"
        a.append(list(ids))
    return con.execute(q + " ORDER BY id", a).fetchall()


def run(job, cfg: dict):
    """job kind 'ground_fine': params step (dates | chips | train | apply | all), region, model, max (test runs)"""
    from concurrent.futures import ThreadPoolExecutor
    p = job.params
    step = p.get("step", "all")
    region = p.get("region") or cfg.get("ground_pilot")
    name = p.get("model") or cfg.get("ground_fine_model") or "luftbild-freiflaeche-2026-12"   # PL test AUC 0.99 after the axis fix
    con = store.connect(cfg)
    store.migrate(con)
    cat = sources.Catalog()
    d = chip_dir(cfg)
    reg = inventory.regions(cfg)[region]

    def src_for(poly):
        c = poly.centroid
        cands = [s for s in cat.candidates(c.x, c.y) if s.id not in {a for x in cat.sources.values() for a in x.alt}]
        return cands[0] if cands else None

    if step in ("dates", "all") and reg.get("cc") == "PL":
        rows = [r for r in _candidates(con, region) if p.get("redo") or "luftbild_quelle" not in (r[3] or {})]
        if p.get("redo"):                       # e.g. after the EPSG:2180 axis-order fix (02.12.2026): month and chip anew
            for r in rows:
                f = os.path.join(d, "chips", r[0] + ".jpg")
                for x in (f, f[:-4] + ".mask.png", f[:-4] + ".png", f[:-4] + ".npz"):
                    if os.path.exists(x):
                        os.remove(x)
            con.execute("UPDATE freiflaeche SET quellen = quellen - 'luftbild_monat' - 'luftbild_quelle' - 'feinpruefung' "
                        "WHERE id = ANY(%s)", [[r[0] for r in rows]])
            rows = [(a, b, c, {k: v for k, v in (q or {}).items() if k not in ("luftbild_monat", "luftbild_quelle")})
                    for a, b, c, q in rows]
        rows = rows[: int(p["max"])] if p.get("max") else rows
        job.total, job.done = len(rows), 0
        job.log(f"Aufnahmemonat des Luftbilds für {len(rows)} Kandidaten (GUGiK, Zeitachse; 25-cm-Ebene als Ergänzung) …")

        def one(r):
            try:
                return r[0], newest_photo(wkb.loads(bytes(r[1])))
            except Exception as e:                                   # noqa: BLE001
                return r[0], ("fehler:" + str(e)[:80], None)
        n = {"high": 0, "std": 0, "ohne": 0, "fehler": 0}
        with ThreadPoolExecutor(2) as ex:
            for fid, (m, kind) in ex.map(one, rows):
                job.check_cancel()
                if m and m.startswith("fehler"):
                    n["fehler"] += 1
                elif m:
                    old = (next(r for r in rows if r[0] == fid)[3] or {}).get("luftbild_quelle")
                    con.execute("UPDATE freiflaeche SET quellen = quellen || jsonb_build_object('luftbild_monat', %s::text, "
                                "'luftbild_quelle', %s::text) WHERE id = %s", [m, kind, fid])
                    if kind != (old or "high"):                       # the chip was cut from the other layer: cut it again
                        f = os.path.join(d, "chips", fid + ".jpg")
                        for x in (f, f[:-4] + ".png", f[:-4] + ".npz"):
                            if os.path.exists(x):
                                os.remove(x)
                    n[kind] += 1
                else:
                    n["ohne"] += 1
                job.step()
        job.log("Aufnahmemonat: " + ", ".join(f"{k} {v}" for k, v in n.items()))
    if step in ("chips", "all"):
        want = {r[0] for r in _candidates(con, region)}
        if p.get("with_training", True):
            want |= {fid for fid, reg2, lab, sp in training_rows(con) if reg2 in (p.get("training_regions") or
                                                                                    ["de-brandenburg", "de-sachsen-anhalt", region])}
        if p.get("redo_prefix"):               # cut again, e.g. all PL chips after the EPSG:2180 axis fix (02.12.2026)
            for w in sorted(want):
                if w.startswith(p["redo_prefix"]):
                    f = os.path.join(d, "chips", w + ".jpg")
                    for x in (f, f[:-4] + ".mask.png"):
                        if os.path.exists(x):
                            os.remove(x)
        todo = [w for w in sorted(want) if not os.path.exists(os.path.join(d, "chips", w + ".jpg"))]
        todo = todo[: int(p["max"])] if p.get("max") else todo
        geo_rows = dict(con.execute("SELECT id, ST_AsBinary(geom_zaun) FROM freiflaeche WHERE id = ANY(%s)", [todo]).fetchall())
        job.total, job.done = len(todo), 0
        job.log(f"Luftbild-Ausschnitte: {len(todo)} neu")

        kinds = dict(con.execute("SELECT id, quellen->>'luftbild_quelle' FROM freiflaeche WHERE id = ANY(%s)", [todo]).fetchall())

        def onec(fid):
            g = wkb.loads(bytes(geo_rows[fid]))
            s = time_source("std") if kinds.get(fid) == "std" else src_for(g)
            if s is None:
                return fid, None
            try:
                img, mask = chip(s, g)
                if sources.blank_fraction(img) > 0.5 and s.id == "pl-gugik":     # high-resolution layer blank: 25-cm layer
                    s = time_source("std")
                    img, mask = chip(s, g)
                if sources.blank_fraction(img) > 0.5:
                    return fid, None
                save_chip(d, fid, img, mask)
                return fid, s.id
            except Exception:                                        # noqa: BLE001
                return fid, None
        n_ok = 0
        with ThreadPoolExecutor(4) as ex:
            for fid, sid in ex.map(onec, todo):
                job.check_cancel()
                n_ok += sid is not None
                job.step()
        job.log(f"{n_ok} Ausschnitte gespeichert, {len(todo) - n_ok} ohne Bild")
    if step == "stichprobe":                    # blind sample of confirmed finds for a hand check (Christoph 02.12.2026)
        rep = make_sample(con, region, p.get("name") or f"bestaetigt-{dt.date.today():%Y-%m}",
                          int(p.get("n_luftbild", 25)), int(p.get("n_satellit", 20)), str(p.get("seed", "1")))
        job.log(f"Stichprobe {rep['name']}: {rep['luftbild']} per Luftbild, {rep['satellit']} per Satellit bestätigt, gemischt")
        return
    if step in ("train", "all"):
        items = [(fid, lab, sp) for fid, reg2, lab, sp in training_rows(con)]
        train(cfg, items, name, int(p.get("epochs", 8)), job.log)
    if step in ("apply", "all"):
        from ..models import pick_device
        dev = pick_device()
        net, thr = load(cfg, name, dev)
        hist = history_status(con)
        rows = _candidates(con, region)
        arrs, ids = [], []
        for r in rows:
            a = load_chip(d, r[0])
            if a is not None:
                arrs.append(a)
                ids.append(r[0])
        ps = dict(zip(ids, predict_arrays(net, arrs, dev))) if arrs else {}
        n = {}
        for fid, _, first_seen, q in rows:
            st, built = hist.get(fid, (None, None))
            nach = (q or {}).get("nachpruefung") or {}
            dec = decide((q or {}).get("luftbild_monat"), ps.get(fid), thr, built, st,
                         first_seen.isoformat() if first_seen else None, (q or {}).get("grw"), nach.get("wert"),
                         float(p.get("score_hi", cfg.get("ground_fine_score_hi", SCORE_HI))),
                         float(p.get("score_lo", cfg.get("ground_fine_score_lo", SCORE_LO))),
                         float(p.get("sat_hi", cfg.get("ground_fine_sat_hi", 0.95))), (q or {}).get("osm_spaeter"),
                         float(p.get("sat_confirm", cfg.get("ground_fine_sat_confirm", 2.0))))
            dec.update({"modell": name, "pv_luftbild": round(ps[fid], 3) if fid in ps else None,
                        "luftbild_monat": (q or {}).get("luftbild_monat"), "s2": st, "gebaut": built})
            con.execute("UPDATE freiflaeche SET quellen = quellen || jsonb_build_object('feinpruefung', %s::jsonb) WHERE id = %s",
                        [json.dumps(dec, ensure_ascii=False), fid])
            n[dec["empfehlung"]] = n.get(dec["empfehlung"], 0) + 1
        job.log(f"Feinprüfung {region}: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())))
        job.counters.update(n)


def history_status(con) -> dict[str, tuple[str, str | None]]:
    """fid → (status, build month) from ground_history (statuses as history.change_point: gebaut | vor | keine_aenderung |
    unklar | zu_wenig_daten)"""
    if con.execute("SELECT to_regclass('public.ground_history')").fetchone()[0] is None:
        return {}
    rows = con.execute("""
      SELECT fid, CASE WHEN bau_monat IS NOT NULL THEN 'gebaut' WHEN vor IS NOT NULL THEN 'vor' WHEN sprung IS NULL THEN 'zu_wenig_daten'
                       WHEN sprung >= 0.1 THEN 'unklar' ELSE 'keine_aenderung' END, to_char(bau_monat, 'YYYY-MM')
      FROM ground_history""").fetchall()
    out = {f: (st, b) for f, st, b in rows}
    if con.execute("SELECT to_regclass('public.ground_history_s1')").fetchone()[0] is not None:
        # radar retrospective where Sentinel-2 has no build month (decision Christoph 02.12.2026)
        for f, b in con.execute("SELECT fid, to_char(bau_monat, 'YYYY-MM') FROM ground_history_s1 WHERE bau_monat IS NOT NULL").fetchall():
            if out.get(f, (None,))[0] != "gebaut":
                out[f] = ("gebaut", b)
    return out
