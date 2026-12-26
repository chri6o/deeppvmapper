"""Automatic training run for ground-mounted PV (decision Christoph, 25.12.2026; docs/eskalation-freiflaechen.md › Training).

Job kind 'ground_training', monthly after the coarse search when `ground_auto_training` is on, or by hand:
1. capacity models from orthophotos and for the edge (capmodel.py), each adopted only if better than today's capacity;
   if one was adopted, capacity is recomputed in every region with areas;
2. the own Sentinel-2 + radar search model, version v3 (coarse_model.py: register and orthophoto labels, recent plants
   weighted double), trained on all regions except the held-out one (Brandenburg) and adopted only if it finds at least as
   many plants there with fewer false finds (or clearly more plants at the same false-find level).
3. the post-filter on time series and shape (postfilter.py) in every region with ≥ 20 reviewed search finds, adopted only if
   it meets its gate and removes no fewer false finds than the active one.
Params: month (window end of the search model, default the last complete month), steps ("kapazitaet", "erkennung",
"nachfilter"; default all).
"""
from __future__ import annotations

import json
import os


def run(job, cfg: dict):
    from . import capacity, capmodel, coarse, coarse_model, store
    import datetime as _dt
    p = dict(job.params)
    steps = p.get("steps") or ["kapazitaet", "erkennung", "nachfilter"]
    con = store.connect(cfg)
    store.migrate(con)
    report = {}
    if "kapazitaet" in steps:
        before = json.dumps(_active_caps(cfg), sort_keys=True)
        report["kapazitaet"] = capmodel.run_training(con, cfg, log=job.log)
        if json.dumps(_active_caps(cfg), sort_keys=True) != before:
            regs = [r for (r,) in con.execute("SELECT DISTINCT region FROM freiflaeche ORDER BY 1").fetchall()]
            job.log(f"Neues Leistungsmodell aktiv – Leistung in {len(regs)} Regionen neu berechnet")
            for r in regs:
                job.check_cancel()
                capacity.apply(con, r, cfg, log=lambda m: None)
            job.counters.update(leistung_neu=len(regs))
    if "erkennung" in steps:
        month = p.get("month") or coarse.last_month(_dt.date.today())
        job.params = {"version": "v3", "month": month, "step": "all", **(p.get("erkennung") or {})}
        try:
            coarse_model.run(job, cfg)
        finally:
            job.params = p
        report["erkennung"] = {"aktiv": coarse_model.active_kette(cfg)}
    if "nachfilter" in steps:                         # time series and shape post-filter (postfilter.py, 26.12.2026)
        from . import postfilter
        job.params = {"steps": ["series", "train", "apply"], **(p.get("nachfilter") or {})}
        try:
            postfilter.run(job, cfg)
        finally:
            job.params = p
        report["nachfilter"] = {"aktiv": (postfilter.active(cfg) or {}).get("name")}
    with open(os.path.join(job.dir, "training.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=str)


def _active_caps(cfg: dict) -> dict:
    from . import capmodel, coarse_model
    f = os.path.join(coarse_model.model_dir(cfg), capmodel.ACTIVE)
    try:
        return json.load(open(f))
    except (OSError, ValueError):
        return {}
