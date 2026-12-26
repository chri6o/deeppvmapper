"""Local web UI (FastAPI). Start with: python -m pvmapper web"""

from __future__ import annotations

import base64
import io
import json
import os
import queue
import shutil
import sqlite3
import threading
import time

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from shapely import wkt as shp_wkt
from shapely.geometry import Point, mapping

from .. import area_mode, building_mode, buildings as bld, config as cfgmod
from .. import ai_label, annotate, geo, inference, models, runtime, postproc, sources, typology
from ..jobs import Job, runner

STATIC = os.path.join(os.path.dirname(__file__), "static")


CPU_KINDS = ("ground_inventory", "ground_scan", "ground_capacity", "ground_register", "ground_history", "ground_rerank", "ground_grw", "ground_coarse_model", "ground_chain_eval", "ground_history_q", "ground_training", "ground_postfilter")     # no GPU, mostly waiting for downloads/openEO: own lane


RESUME_KINDS = ("ground_extend",)     # net-lane jobs that also continue after a restart (done areas are skipped)
_nominatim_lock = threading.Lock()
_nominatim_last = [0.0]


def lane(job) -> str:
    """gpu | cpu (openEO, downloads) | net: orthophoto requests without GPU (ground_fine dates/chips: an hour of GUGiK probes
    blocked a single-building check in the GPU lane on 01.12.2026)"""
    if job.kind in CPU_KINDS:
        return "cpu"
    if job.kind == "ground_fine" and job.params.get("step") in ("dates", "chips"):
        return "net"
    if job.kind == "ground_extend":                 # small windows per area, alongside the long scans (20.12.2026)
        return "net"
    return "gpu"


class JobManager:
    """Runs one GPU job at a time (the GPU is the shared resource); ground-mounted PV jobs run one at a time in a second lane."""

    def __init__(self, get_cfg):
        self.get_cfg = get_cfg
        self.jobs: dict[str, Job] = {}
        self.q: queue.Queue = queue.Queue()
        self.q_cpu: queue.Queue = queue.Queue()
        self.q_net: queue.Queue = queue.Queue()
        self.current: Job | None = None
        self.current_cpu: Job | None = None
        self.current_net: Job | None = None
        for ln in ("gpu", "cpu", "net"):
            threading.Thread(target=self._worker, args=(ln,), daemon=True).start()

    def load_existing(self):
        jd = self.get_cfg()["jobs_dir"]
        if not os.path.isdir(jd):
            return
        for jid in sorted(os.listdir(jd)):
            if os.path.isfile(os.path.join(jd, jid, "job.json")):
                try:
                    job = Job.load(jd, jid)
                    if job.status in ("running", "queued"):
                        if job.kind in CPU_KINDS + RESUME_KINDS:   # ground jobs resume where they stopped (results kept)
                            job.log("Dienst neu gestartet – Auftrag wird fortgesetzt.")
                            self.jobs[jid] = job
                            self.submit(job)
                            continue
                        job.status = "cancelled"        # server was stopped mid-run
                        job.save()                      # on disk too, or the next restart would revive it
                    self.jobs[jid] = job
                except Exception:                       # noqa: BLE001
                    pass

    def submit(self, job: Job):
        job.status = "queued"
        job.save()
        self.jobs[job.id] = job
        {"gpu": self.q, "cpu": self.q_cpu, "net": self.q_net}[lane(job)].put(job)

    def _worker(self, ln: str = "gpu"):
        q = {"gpu": self.q, "cpu": self.q_cpu, "net": self.q_net}[ln]
        attr = {"gpu": "current", "cpu": "current_cpu", "net": "current_net"}[ln]
        while True:
            job = q.get()
            try:
                if job._cancel.is_set() or job.status == "cancelled":
                    job.status = "cancelled"
                    if os.path.isdir(job.dir):          # a cancelled queued job may have been deleted meanwhile
                        job.save()
                    continue
                setattr(self, attr, job)
                cfg = self.get_cfg()
                fn = runner(job.kind)
                job.run(lambda j: fn(j, cfg))
            except Exception:                           # noqa: BLE001 – the lane must survive (20.12.2026: a deleted
                import traceback                        # queued job killed the CPU lane, the queue stood still)
                traceback.print_exc()
            finally:
                setattr(self, attr, None)


def _coords(g):
    """all (x, y) of a GeoJSON geometry"""
    def walk(c):
        if c and isinstance(c[0], (int, float)):
            yield (c[0], c[1])
        else:
            for x in c or []:
                yield from walk(x)
    return list(walk((g or {}).get("coordinates")))


def _png_b64(im) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def create_app(config_path: str = "pvmapper.yml") -> FastAPI:
    app = FastAPI(title="pvmapper")
    state = {"cfg": cfgmod.load(config_path)}

    def cfg():
        return state["cfg"]

    os.makedirs(cfg()["jobs_dir"], exist_ok=True)
    upload_dir = os.path.join(cfg()["jobs_dir"], "_uploads")
    os.makedirs(upload_dir, exist_ok=True)
    mgr = JobManager(cfg)
    mgr.load_existing()

    # night sync with PV-Map: one sync job per time window, started when the GPU is free (PV-Map docs/pvmapper-ergebnisse.md)
    def sync_tick(now=None):
        from .. import sync
        c = cfg()
        if not c.get("sync_enabled") or not c.get("pvmap_token"):
            return None
        w = sync.window(c, now)
        if not w:
            return None
        key = w[0].isoformat()
        if state.get("sync_window") == key:
            return None                                          # already started in this window
        if mgr.current is not None or not mgr.q.empty():
            return None                                          # another job has the GPU: try again in a minute
        state["sync_window"] = key
        job = Job(c["jobs_dir"], "sync", {"filter": c.get("sync_filter") or "cc=DE", "until": w[1].isoformat(), "auto": True})
        mgr.submit(job)
        return job

    def request_tick(now=None):
        """check requests from PV-Map (#379): a short poll every `sync_requests_every_s` while the GPU is free; waiting buildings → a
        sync job only for them (requested=true), also outside the night window"""
        import time as _t
        c = cfg()
        if not c.get("sync_requests") or not c.get("pvmap_token"):
            return None
        t = now if now is not None else _t.monotonic()
        if t - state.get("req_poll", -1e9) < float(c.get("sync_requests_every_s") or 120):
            return None
        if mgr.current is not None or not mgr.q.empty():
            return None                                          # the GPU is busy: a running sync takes requests first anyway
        state["req_poll"] = t
        from .. import pvmap
        if pvmap.Client.from_config(c).pending() <= 0:
            return None
        job = Job(c["jobs_dir"], "sync", {"filter": "requested=true", "requests": True, "auto": True})
        mgr.submit(job)
        return job

    def ground_tick(now=None):
        """monthly coarse search for ground-mounted PV: once per month from `ground_scan_day`, at night (01–05 h)"""
        import datetime as _dt
        from ..ground import coarse
        c = cfg()
        if not c.get("ground_scan_enabled"):
            return None
        now = now or _dt.datetime.now()
        if now.day < int(c.get("ground_scan_day") or 5) or not 1 <= now.hour < 5:
            return None
        month = coarse.last_month(now.date())
        key = f"{c.get('ground_pilot')}:{month}"
        if state.get("ground_scan") == key or coarse.skipped(month, c) or mgr.current_cpu is not None:
            return None
        state["ground_scan"] = key
        # refresh OpenStreetMap first (same CPU lane, runs before the search): plants mapped since confirm search finds
        if c.get("ground_osm_refresh", True):
            mgr.submit(Job(c["jobs_dir"], "ground_inventory", {"region": c.get("ground_pilot"), "auto": True}))
        job = Job(c["jobs_dir"], "ground_scan", {"region": c.get("ground_pilot"), "month": month, "auto": True})
        mgr.submit(job)
        # then the training run: capacity and search models, each adopted only if measurably better (25.12.2026)
        if c.get("ground_auto_training", True):
            mgr.submit(Job(c["jobs_dir"], "ground_training", {"month": month, "auto": True}))
        return job

    def sync_loop():
        import time as _t
        while True:
            _t.sleep(20)
            for tick in (sync_tick, request_tick, ground_tick):
                try:
                    tick()
                except Exception:                                # noqa: BLE001
                    pass
    if not os.environ.get("PVMAPPER_NO_SCHEDULER"):
        threading.Thread(target=sync_loop, name="sync", daemon=True).start()
    app.state.sync_tick = sync_tick
    app.state.ground_tick = ground_tick
    app.state.request_tick = request_tick

    from . import sysmon
    if not os.environ.get("PVMAPPER_NO_SCHEDULER"):
        sysmon.start(lambda: mgr)

    @app.middleware("http")
    async def access_log(request, call_next):
        """requests to the web UI for the system monitor (/system)"""
        import time as _t
        t0 = _t.time()
        resp = await call_next(request)
        sysmon.record_request(request.client.host if request.client else "?", request.method, request.url.path,
                              resp.status_code, (_t.time() - t0) * 1000)
        return resp

    @app.middleware("http")
    async def password_gate(request, call_next):
        """optional HTTP basic auth for use in the local network (config: web_password; any user name)"""
        pw = cfg().get("web_password") or ""
        if pw:
            import secrets as _s
            h = request.headers.get("authorization", "")
            ok = False
            if h.lower().startswith("basic "):
                try:
                    ok = _s.compare_digest(base64.b64decode(h[6:]).decode().split(":", 1)[1], pw)
                except Exception:                                # noqa: BLE001
                    ok = False
            if not ok:
                from fastapi import Response
                return Response("Passwort erforderlich", status_code=401,
                                headers={"WWW-Authenticate": 'Basic realm="PV-Mapper", charset="UTF-8"'})
        return await call_next(request)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index():
        with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as f:
            html = f.read()
        # cache busting: the browser loads app.js / style.css again after every update (an old app.js left new buttons without function)
        for name in ("app.js", "style.css"):
            v = int(os.path.getmtime(os.path.join(STATIC, name)))
            html = html.replace(f'"/static/{name}"', f'"/static/{name}?v={v}"')
        return html

    # -- system monitor (/system) -------------------------------------------------------------------------------------

    @app.get("/system", response_class=HTMLResponse)
    def system_page():
        with open(os.path.join(STATIC, "system.html"), encoding="utf-8") as f:
            html = f.read()
        v = int(os.path.getmtime(os.path.join(STATIC, "system.js")))
        return html.replace('"/static/system.js"', f'"/static/system.js?v={v}"')

    @app.get("/api/system/stats")
    def system_stats(minutes: int = 60):
        mem = sysmon.meminfo()
        c = cfg()
        return {"now": int(time.time()), "history": sysmon.history(minutes), "mem": mem, "gpus": sysmon.gpus(),
                "cpu_temp": sysmon.cpu_temp(), "load": (sysmon._read("/proc/loadavg", "") or "").split()[:3],
                "cores": os.cpu_count(), "disks": [sysmon.disk(p) for p in sorted({"/", c.get("jobs_dir") or "/"})],
                "jobs": sysmon.jobs_eta(mgr), "power": sysmon.power_state(mgr), "requests": sysmon.requests_summary(minutes)}

    @app.get("/api/system/health")
    def system_health(deep: bool = True):
        return {"checks": sysmon.health(cfg(), mgr, deep)}

    @app.post("/api/system/power")
    def system_power(request: Request, body: dict = Body(...)):
        """switch the PC off: now | current (after the running job) | queue (after all queued jobs) | at (HH:MM) | cancel"""
        import ipaddress
        ip = request.client.host if request.client else ""
        try:
            local = ipaddress.ip_address(ip).is_private or ipaddress.ip_address(ip).is_loopback
        except ValueError:
            local = False
        if not local:
            raise HTTPException(403, "Ausschalten nur aus dem lokalen Netz.")
        action = body.get("action")
        if action != "cancel" and body.get("confirm") != "AUS":
            raise HTTPException(400, "Bitte bestätigen.")
        if action == "now":
            ok, msg = sysmon.poweroff_now()
        elif action in ("current", "queue"):
            ok, msg = sysmon.after(mgr, action, ip)
        elif action == "at":
            at = str(body.get("at") or "")
            import re as _re
            if not _re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", at):
                raise HTTPException(400, "Uhrzeit als HH:MM")
            ok, msg = sysmon.schedule(at)
        elif action == "cancel":
            ok, msg = sysmon.cancel_all()
        else:
            raise HTTPException(400, "action: now, current, queue, at, cancel")
        if not ok:
            raise HTTPException(409, msg or "nicht möglich")
        return {"ok": True, "message": msg, "power": sysmon.power_state(mgr)}

    @app.get("/favicon.ico")
    def favicon():
        from fastapi import Response
        return Response(status_code=204)

    # -- settings / info --------------------------------------------------------

    @app.get("/api/info")
    def info():
        prof = []
        for p in models.all_profiles(cfg()["model_dir"]).values():
            have = all(os.path.isfile(os.path.join(cfg()["model_dir"], f if f.startswith("custom/") else os.path.basename(f)))
                       for f in (p.cls_file, p.seg_file))
            prof.append({"id": p.id, "label": p.label, "resolution_m": p.resolution_m,
                         "licence": p.licence, "downloaded": have,
                         "cls_threshold": p.cls_threshold, "seg_threshold": p.seg_threshold})
        return {"device": models.device_info(), "profiles": prof, "config": cfgmod.public(cfg()),
                "config_path": os.path.abspath(config_path)}

    @app.post("/api/config")
    def set_config(new: dict = Body(...)):
        c = dict(cfg())
        for k, v in new.items():
            if k in cfgmod.DEFAULTS and not (k in cfgmod.SECRET_KEYS and v == cfgmod.MASK):
                c[k] = v
        cfgmod.save(c, config_path)
        state["cfg"] = cfgmod.load(config_path)
        return cfgmod.public(state["cfg"])

    @app.post("/api/models/download")
    def download_models(body: dict = Body(default={})):
        pid = body.get("profile") or cfg()["profile"]
        p = models.get_profile(pid, cfg()["model_dir"])
        paths = [models.weight_path(cfg()["model_dir"], f) for f in (p.cls_file, p.seg_file)]
        return {"ok": True, "paths": paths}

    # -- sources / probe ------------------------------------------------------------

    @app.get("/api/sources")
    def list_sources():
        cat = runtime.catalog(cfg())
        return [{**d, "url": s.url, "layers": s.layers, "crs": s.crs, "max_zoom": s.max_zoom}
                for d, s in zip(cat.as_dicts(), cat.sources.values())]

    @app.post("/api/probe")
    def probe(body: dict = Body(...)):
        """Fetch imagery around a point and (optionally) run the models on it."""
        lat, lon = float(body["lat"]), float(body["lon"])
        radius = float(body.get("radius_m", 40))
        c = cfg()
        prof = models.get_profile(body.get("profile") or c["profile"], c["model_dir"])
        cat = runtime.catalog(c)
        g = Point(lon, lat)
        utm = f"EPSG:{geo.utm_epsg(lon, lat)}"
        area = geo.reproject(geo.reproject(g, "EPSG:4326", utm).buffer(radius, cap_style=3), utm, "EPSG:4326")
        sel = [body["source"]] if body.get("source") and body["source"] != "auto" else None
        t0 = time.time()
        try:
            img, win, src = sources.fetch_for_geometry(cat, area, prof.resolution_m, 0, sel,
                                                       min_px=prof.patch_px)
        except Exception as e:                                   # noqa: BLE001
            raise HTTPException(400, f"Kein Bild: {e}")
        t_fetch = time.time() - t0
        out = {"source": src.id, "source_name": src.name, "attribution": src.attribution,
               "fetch_s": round(t_fetch, 2), "px": [img.shape[1], img.shape[0]]}
        mask = None
        if body.get("detect", True):
            det = runtime.detector(c, prof.id)
            t1 = time.time()
            r = det.run([("p", img)])["p"]
            mask = r.mask
            if c.get("postproc", True):
                mask, _ = postproc.clean(img, mask, prof.resolution_m, None, dict(c, postproc_complete=False), prob=r.prob)
            polys = inference.mask_to_polygons(mask, win)
            area_m2 = sum(geo.ground_area_m2(p) for p in polys)
            kwp = round(area_m2 * float(c["kwp_per_m2"]), 1)
            tf, sm = [], {}
            if polys and c.get("typology", True):
                try:
                    tf = typology.for_window(img, mask, win, prof.resolution_m, src, "Probe", None, None, c)
                    if tf and c.get("age_check", True) and body.get("age", True):
                        from .. import age
                        age.estimate([{"img": img, "win": win, "src": src, "mask": mask, "feats": tf,
                                       "res_m": prof.resolution_m}], det, c, int(c.get("fetch_workers") or 4))
                    sm = typology.summarise([f["properties"] for f in tf])
                except Exception as e:                           # noqa: BLE001
                    out["typology_error"] = f"{type(e).__name__}: {e}"[:200]
            out.update(detect_s=round(time.time() - t1, 2), max_prob=round(r.max_prob, 3),
                       n_patches=r.n_patches, n_positive=r.n_positive, pv_area_m2=round(area_m2, 1),
                       kwp_est=sm.get("kwp_est", kwp), kwp_low=sm.get("kwp_low"), kwp_high=sm.get("kwp_high"),
                       layout=sm.get("layout"), kwp_method="typology" if sm else "area_factor",
                       installations={"type": "FeatureCollection", "features": typology.map_features(tf, "Probe")},
                       polygons={"type": "FeatureCollection",
                                 "features": [{"type": "Feature", "geometry": mapping(p), "properties": {}}
                                              for p in polys]})
        out["image"] = _png_b64(runtime.render_chip(img, mask, win, max_w=1100))
        return out

    # -- uploads ------------------------------------------------------------------------

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...)):
        name = runtime.safe_name(os.path.basename(file.filename or "upload"))
        path = os.path.join(upload_dir, time.strftime("%Y%m%d-%H%M%S-") + name)
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        return inspect_input({"input": path})

    @app.post("/api/inspect")
    def inspect_input(body: dict = Body(...)):
        """Counts records and returns a small preview of a building input."""
        kw = dict(id_field=body.get("id_field") or None, query=body.get("query") or None,
                  layer=body.get("layer") or None, cfg=cfg())
        if str(body["input"]).startswith("pvmap:"):
            from .. import pvmap
            try:
                cl = pvmap.Client.from_config(cfg())
                flt = pvmap.parse_input(body["input"])
                cnt = cl.count(**flt)
                page = cl._get("/detect/buildings", {**flt, "limit": 300})["features"]
            except Exception as e:                               # noqa: BLE001
                raise HTTPException(400, f"PV-Map: {e}")
            xs = [c for f in page for c in _coords(f["geometry"])]
            bbox = [min(x for x, _ in xs), min(y for _, y in xs), max(x for x, _ in xs), max(y for _, y in xs)] if xs else None
            return {"input": body["input"], "count": cnt["total"], "breakdown": cnt["rows"],
                    "fields": list((page[0]["properties"] if page else {}).keys()), "bbox": bbox,
                    "preview": {"type": "FeatureCollection", "features": [
                        {"type": "Feature", "geometry": f["geometry"], "properties": {"id": f["id"]}} for f in page]}}
        try:
            n, preview, keys = 0, [], []
            minx = miny = 1e9
            maxx = maxy = -1e9
            for b in bld.read_buildings(body["input"], **kw):
                n += 1
                x0, y0, x1, y1 = b.geometry.bounds
                minx, miny, maxx, maxy = min(minx, x0), min(miny, y0), max(maxx, x1), max(maxy, y1)
                if len(preview) < 300:
                    preview.append({"type": "Feature", "geometry": mapping(b.geometry),
                                    "properties": {"id": b.id}})
                if not keys:
                    keys = list(b.props.keys())
        except Exception as e:                                   # noqa: BLE001
            raise HTTPException(400, f"Eingabe nicht lesbar: {e}")
        return {"input": body["input"], "count": n, "fields": keys,
                "bbox": [minx, miny, maxx, maxy] if n else None,
                "preview": {"type": "FeatureCollection", "features": preview}}

    # -- PV-Map connector ---------------------------------------------------------------------

    @app.post("/api/pvmap/strata")
    def pvmap_strata(body: dict = Body(...)):
        from .. import pvmap
        flt = {k: body.get(k) for k in pvmap.FILTER_KEYS if body.get(k)}
        if not flt.get("cc"):
            raise HTTPException(400, "Bitte ein Land wählen.")
        try:
            return pvmap.Client.from_config(cfg()).strata(bins=body.get("bins") or None, **flt)
        except Exception as e:                                   # noqa: BLE001
            raise HTTPException(400, f"PV-Map: {e}")

    # -- ground-mounted PV (docs/freiflaechen.md) ----------------------------------------------------------------------

    def _gcon():
        from ..ground import store as gstore
        try:
            con = gstore.connect(cfg())
        except Exception as e:                                   # noqa: BLE001
            raise HTTPException(503, f"Freiflächen-Datenbank nicht erreichbar ({e}). Einmal „sudo pvmapper-update“ ausführen.")
        gstore.migrate(con)
        return con

    @app.get("/api/ground/regions")
    def ground_regions():
        from ..ground import inventory as ginv
        return {"pilot": cfg().get("ground_pilot"), "regions": ginv.regions(cfg())}

    @app.get("/api/ground/stats")
    def ground_stats(region: str | None = None):
        from ..ground import store as gstore
        with _gcon() as con:
            return gstore.stats(con, region)

    @app.get("/api/ground/features")
    def ground_features(region: str | None = None, bbox: str | None = None, pruefstatus: str | None = None,
                        herkunft: str | None = None, register: str | None = None, wartet: str | None = None,
                        stichprobe: str | None = None, limit: int = 20000):
        from ..ground import register as greg, store as gstore
        w, a = ["TRUE"], []
        if wartet == "ohne":                         # open candidates without the ones set aside (no imagery)
            w.append("wartet_auf IS DISTINCT FROM 'luftbild'")
        elif wartet == "luftbild":
            w.append("wartet_auf = 'luftbild'")
        if stichprobe:                               # blind sample of confirmed finds (fine.make_sample)
            w.append("quellen->'stichprobe'->>'name' = %s"); a.append(stichprobe)
        if register in ("mit", "ohne"):             # MaStR unit on open land ≤ 100 m (Germany)
            w.append(("" if register == "mit" else "NOT ") + greg.NEAR_SQL.format(m=100, date=""))
        if region:
            w.append("region = %s"); a.append(region)
        if pruefstatus:
            w.append("pruefstatus = ANY(%s)"); a.append(pruefstatus.split(","))
        if herkunft:
            w.append("herkunft = ANY(%s)"); a.append(herkunft.split(","))
        if bbox:
            x0, y0, x1, y1 = (float(v) for v in bbox.split(","))
            w.append("geom_zaun && ST_MakeEnvelope(%s,%s,%s,%s,4326)"); a += [x0, y0, x1, y1]
        with _gcon() as con:
            fc = gstore.features(con, " AND ".join(w), a, min(int(limit), 50000))
            from ..ground import history_q as ghq                  # build quarter of the quarterly retrospective
            ghq.schema(con)
            bq = {r[0]: r[1:] for r in con.execute(
                "SELECT fid, bau_quartal, vor_2020, vorlaeufig, inbetrieb_quartal, vv_kontrast_db, konfidenz FROM ground_history_q WHERE fid = ANY(%s)",
                [[f["id"] for f in fc["features"]]]).fetchall()}
            for f in fc["features"]:
                if f["id"] in bq:
                    q, v20, prov, ib, vv, kf = bq[f["id"]]
                    f["properties"]["rueckschau_konfidenz"] = round(kf, 2) if kf is not None else None
                    f["properties"]["vv_kontrast_db"] = round(vv, 1) if vv is not None else None
                    f["properties"]["bau_quartal"] = ghq.qlabel(q) if q else ("vor 2020" if v20 else None)
                    f["properties"]["inbetrieb_quartal"] = ghq.qlabel(ib) if ib else None
                    f["properties"]["bau_vorlaeufig"] = bool(prov)
            # register hints for the review panel and the list (all regions too, 25.12.2026): MaStR in Germany, the URE
            # registers matched by place in Poland
            reg_of = {f["id"]: (f["properties"].get("region") or region or "") for f in fc["features"]}
            de = [i for i, r in reg_of.items() if r.startswith("de-")]
            pl = [i for i, r in reg_of.items() if r.startswith("pl-")]
            near = greg.nearest_units(con, de) if de and len(de) <= 25000 else {}
            pu = greg.place_units(con, pl) if pl else {}
            for f in fc["features"]:
                if f["id"] in near:
                    f["properties"]["mastr"] = near[f["id"]]
                if f["id"] in pu:
                    f["properties"]["ure"] = pu[f["id"]]
            return fc

    @app.get("/api/ground/chip/{fid}.jpg")
    def ground_chip(fid: str):
        """the orthophoto cutout the orthophoto check judged (fine.py) – shown in the review dialog, so the hand check sees
        the same, newest image (02.12.2026: the map background showed older flights and fields where the chip had modules)"""
        from ..ground import fine
        if not fid.replace("-", "").replace("_", "").isalnum():
            raise HTTPException(400, "ungültige Kennung")
        f = os.path.join(fine.chip_dir(cfg()), "chips", fid + ".jpg")
        if not os.path.exists(f):
            raise HTTPException(404, "kein Ausschnitt")
        from PIL import Image, ImageFilter
        import numpy as np
        img = np.asarray(Image.open(f).convert("RGB")).copy()
        mf = f[:-4] + ".mask.png"
        if os.path.exists(mf):                                   # outline of the find in red
            edge = np.asarray(Image.open(mf).convert("L").filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(3))) > 0
            img[edge] = (230, 30, 30)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=88)
        return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/ground/s2chip/{fid}.jpg")
    def ground_s2chip(fid: str, when: str = "neu"):
        """Sentinel-2 cutout of a find, newest clear scene ('neu') or a summer three years ago ('alt') – s2chip.py"""
        from ..ground import s2chip, store
        from shapely import wkb
        if not fid.replace("-", "").replace("_", "").isalnum() or when not in s2chip.WHENS:
            raise HTTPException(400, "ungültige Kennung")
        con = store.connect(cfg())
        r = con.execute("SELECT ST_AsBinary(geom_zaun) FROM freiflaeche WHERE id = %s", [fid]).fetchone()
        if not r:
            raise HTTPException(404, "unbekannte Fläche")
        try:
            data, date = s2chip.get(cfg(), fid, wkb.loads(bytes(r[0])), when)
        except LookupError as e:
            raise HTTPException(404, str(e))
        return Response(data, media_type="image/jpeg", headers={"X-Aufnahme": date, "Cache-Control": "max-age=3600"})

    @app.get("/api/ground/openeo/jobs")
    def ground_openeo_jobs(limit: int = 30):
        from ..ground import coarse
        try:
            return coarse.openeo_jobs(cfg(), limit)
        except Exception as e:                                   # noqa: BLE001
            raise HTTPException(503, f"openEO nicht erreichbar: {e}")

    @app.post("/api/ground/openeo/jobs/{oid}/stop")
    def ground_openeo_stop(oid: str):
        from ..ground import coarse
        try:
            coarse.stop_openeo_job(cfg(), oid)
        except Exception as e:                                   # noqa: BLE001
            raise HTTPException(503, f"openEO: {e}")
        return {"ok": True}

    @app.get("/api/ground/zubau")
    def ground_zubau(region: str | None = None, cc: str | None = None, group: str = "none", confirmed: bool = False,
                     format: str = "json"):
        from ..ground import history as ghist
        with _gcon() as con:
            z = ghist.zubau(con, region, cc, group, confirmed)
            if region:
                z["register"] = ghist.register_quarters(con, region)
        if format == "csv":
            import csv as _csv
            buf = io.StringIO()
            wr = _csv.writer(buf, delimiter=";")
            wr.writerow(["quartal", "segment", "anlagen", "dc_mw_min", "dc_mw_max", "ac_mw_min", "ac_mw_max"])
            for e in z["reihe"]:
                wr.writerow([e["quartal"], e["segment"], e["n"], e["dc_mw_min"], e["dc_mw_max"], e["ac_mw_min"], e["ac_mw_max"]])
            return Response(buf.getvalue(), media_type="text/csv; charset=utf-8",
                            headers={"Content-Disposition": f"attachment; filename=zubau_{region or cc or 'alle'}_{group}.csv"})
        return z

    @app.get("/api/ground/register/gaps")
    def ground_gaps(region: str):
        from ..ground import register as greg
        with _gcon() as con:
            return {"region": region, "orte": greg.gaps(con, region)}

    @app.get("/api/ground/calibration/{region}")
    def ground_calibration(region: str):
        from ..ground import inventory as ginv
        p = os.path.join(ginv.workdir(cfg(), region), "calibration.json")
        if not os.path.exists(p):
            raise HTTPException(404, "Noch keine Kalibrierung für diese Region")
        with open(p) as f:
            return json.load(f)

    @app.post("/api/ground/{fid}/review")
    def ground_review(fid: str, body: dict = Body(...)):
        from ..ground import store as gstore
        with _gcon() as con:
            try:
                return gstore.review(con, fid, body.get("action"), body.get("reason"), body.get("typ"), body.get("note"))
            except KeyError:
                raise HTTPException(404, "Fläche nicht gefunden")
            except ValueError as e:
                raise HTTPException(400, str(e))

    @app.get("/api/ground/{fid}/adresse")
    def ground_address(fid: str):
        """place of an area for the review dock title (OSM Nominatim reverse at the centre, village level); cached in
        quellen.adresse – one request per area, Nominatim's usage policy (1/s, own user agent)"""
        import requests as _rq
        with _gcon() as con:
            row = con.execute("SELECT quellen->'adresse', ST_Y(ST_Centroid(geom_zaun)), ST_X(ST_Centroid(geom_zaun)) "
                              "FROM freiflaeche WHERE id = %s", [fid]).fetchone()
            if row is None:
                raise HTTPException(404, "Fläche nicht gefunden")
            if row[0]:
                return row[0]
            with _nominatim_lock:
                time.sleep(max(0.0, 1.0 - (time.time() - _nominatim_last[0])))
                _nominatim_last[0] = time.time()
                try:
                    r = _rq.get("https://nominatim.openstreetmap.org/reverse", timeout=15,
                                params={"lat": row[1], "lon": row[2], "format": "jsonv2", "zoom": 14, "addressdetails": 1,
                                        "accept-language": "de"},
                                headers={"User-Agent": "PV-Mapper (https://github.com/chri6o/deeppvmapper)"})
                    r.raise_for_status()
                except Exception as e:                           # noqa: BLE001
                    raise HTTPException(502, f"Adresse nicht abrufbar: {type(e).__name__}")
            ad = r.json().get("address") or {}
            place = ad.get("village") or ad.get("town") or ad.get("city") or ad.get("hamlet") or ad.get("municipality") or ""
            out = {"ort": place, "gemeinde": ad.get("municipality") if ad.get("municipality") != place else None,
                   "kreis": ad.get("county") or ad.get("state_district"), "land": ad.get("state"), "plz": ad.get("postcode"),
                   "text": ", ".join(x for x in [" ".join(x for x in [ad.get("postcode"), place] if x),
                                                 ad.get("county") or ad.get("state_district"), ad.get("state")] if x)}
            con.execute("UPDATE freiflaeche SET quellen = quellen || jsonb_build_object('adresse', %s::jsonb) WHERE id = %s",
                        [json.dumps(out), fid])
            return out

    # -- outline editing in the training editor (ground/editor.py) ------------------------------------------------------
    def _ged(name: str) -> tuple[str, str]:
        from ..ground import editor as ged
        d = ged.workdir(cfg())
        name = os.path.basename(name)
        if not os.path.exists(os.path.join(d, name + ".jpg")):
            raise HTTPException(404, "Bild nicht vorbereitet")
        return d, name

    @app.get("/api/ground/{fid}/editor")
    def ground_editor(fid: str, bg: str = "luftbild"):
        from ..ground import editor as ged
        with _gcon() as con:
            try:
                return ged.prepare(con, cfg(), fid, "s2" if bg == "s2" else "luftbild")
            except KeyError:
                raise HTTPException(404, "Fläche nicht gefunden")
            except LookupError as e:
                raise HTTPException(404, str(e))
            except Exception as e:                               # noqa: BLE001 – imagery services fail now and then
                raise HTTPException(502, f"Bild nicht abrufbar: {type(e).__name__}: {str(e)[:160]}")

    @app.get("/api/ground/editor/{name}/image")
    def ground_editor_image(name: str):
        d, name = _ged(name)
        return FileResponse(os.path.join(d, name + ".jpg"), media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    @app.get("/api/ground/editor/{name}/corners")
    def ground_editor_corners(name: str):
        d, name = _ged(name)
        return {"points": annotate.corner_points(d, name)}

    @app.get("/api/ground/editor/{name}/wandtol")
    def ground_editor_wandtol(name: str):
        d, name = _ged(name)
        return {"tol": annotate.suggest_tolerance(d, name)}

    @app.post("/api/ground/editor/{name}/outline")
    def ground_editor_outline(name: str, body: dict = Body(...)):
        d, name = _ged(name)
        tol = body.get("tol", "auto")
        return annotate.outline_at(d, name, float(body.get("x", 0)), float(body.get("y", 0)),
                                   None if tol in (None, "auto") else float(tol), max_share=0.8)   # a module field may fill most of the image

    @app.post("/api/ground/{fid}/editor")
    def ground_editor_save(fid: str, body: dict = Body(...)):
        from ..ground import editor as ged
        with _gcon() as con:
            try:
                return ged.save(con, cfg(), fid, body["name"], body.get("polygons") or [], body.get("adopt") or [])
            except KeyError:
                raise HTTPException(404, "Fläche oder Bild nicht gefunden")
            except ValueError as e:
                raise HTTPException(400, str(e))

    @app.post("/api/ground/{fid}/geometry")
    def ground_geometry(fid: str, body: dict = Body(...)):
        """new outline from the review dock (proposal taken or corrected): cut at other areas, added part as its own
        construction phase, saved as a training example for the extension model (extend.py)"""
        from shapely.geometry import shape
        from ..ground import extend as gext
        with _gcon() as con:
            try:
                prop = body.get("vorschlag")
                return gext.apply_geometry(con, fid, shape(body["geometry"]), shape(prop) if prop else None,
                                           "vorschlag" if body.get("quelle") == "vorschlag" else "hand", body.get("adopt") or [])
            except KeyError:
                raise HTTPException(404, "Fläche nicht gefunden")
            except (ValueError, TypeError) as e:
                raise HTTPException(400, str(e))

    @app.get("/api/roofshape/models")
    def roofshape_models():
        from .. import roofshape
        return roofshape.list_models(cfg())

    @app.get("/api/jobs/{jid}/roofimg/{bid}")
    def roofshape_image(jid: str, bid: str):
        path = os.path.join(_job(jid).dir, "dataset", os.path.basename(bid) + ".jpg")
        if not os.path.isfile(path):
            raise HTTPException(404)
        return FileResponse(path)

    @app.get("/api/jobs/{jid}/report")
    def job_report(jid: str):
        path = os.path.join(_job(jid).dir, "report.json")
        if not os.path.isfile(path):
            raise HTTPException(404, "noch kein Bericht")
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    # -- datasets & masks ---------------------------------------------------------------------

    def _ds(jid):
        d = annotate.ds_dir(_job(jid).dir)
        if not os.path.isdir(d):
            raise HTTPException(404, "Dieser Auftrag hat keinen Datensatz")
        return d

    def _item(jid, name):
        d = _ds(jid)
        name = os.path.basename(name)
        if not os.path.isfile(os.path.join(d, name + ".json")):
            raise HTTPException(404, "Bild nicht im Datensatz")
        return d, name

    @app.get("/api/datasets")
    def datasets():
        out = []
        for j in mgr.jobs.values():
            d = annotate.ds_dir(j.dir)
            if j.kind == "train" and os.path.isdir(d) and not j.params.get("dataset_from"):
                items = annotate.list_items(d)
                if items:
                    out.append({"id": j.id, "name": j.params.get("name") or j.params.get("cc") or "Labels",
                                "prepare_only": bool(j.params.get("prepare_only")), "status": j.status,
                                "profile": j.params.get("profile"), "sample": bool(j.params.get("sample")),
                                "from_job": j.params.get("from_job"), "stats": annotate.stats(items)})
        return sorted(out, key=lambda x: x["id"], reverse=True)

    @app.get("/api/datasets/{jid}/items")
    def dataset_items(jid: str):
        items = annotate.list_items(_ds(jid))
        keep = ("id", "name", "label", "effective_label", "label_kind", "sub", "size_bin", "pv_kwp", "has_mask",
                "mask_source", "status", "val", "source", "ai", "use_register", "review")
        return {"stats": annotate.stats(items), "items": [{**{k: m.get(k) for k in keep}, "has_register": bool(
            m.get("register") and any(b.get("register") for b in m["register"].get("buildings") or []))} for m in items]}

    @app.get("/api/datasets/{jid}/items/{name}")
    def dataset_item(jid: str, name: str):
        d, name = _item(jid, name)
        m = annotate.read_meta(d, name)
        w, h = annotate.image_size(d, name)
        return {"meta": m, "width": w, "height": h, "footprint": annotate.footprint_polygons(d, name),
                "polygons": annotate.current_polygons(d, name), "negatives": annotate.current_polygons(d, name, "neg"),
                "classes": annotate.class_polygons(d, name),
                "effective_label": annotate.effective_label(m)}

    @app.get("/api/docs/{doc}")
    def doc_page(doc: str):
        """a guide from docs/ as a simple page (mask editor: docs/maskieren.md)"""
        from fastapi.responses import HTMLResponse
        from . import mdpage
        if doc not in ("maskieren",):
            raise HTTPException(404, "unbekannt")
        path = os.path.join(os.path.dirname(__file__), "..", "..", "docs", doc + ".md")
        if not os.path.isfile(path):
            raise HTTPException(404, "nicht gefunden")
        with open(path, encoding="utf-8") as f:
            return HTMLResponse(mdpage.render(f.read()))

    @app.get("/api/datasets/{jid}/items/{name}/image")
    def dataset_image(jid: str, name: str):
        d, name = _item(jid, name)
        return FileResponse(os.path.join(d, name + ".jpg"), headers={"Cache-Control": "private, max-age=86400"})

    @app.post("/api/datasets/{jid}/items/{name}")
    def dataset_save(jid: str, name: str, body: dict = Body(...)):
        d, name = _item(jid, name)
        st = body.get("status", "done")
        if st not in ("open", "done", "skip"):
            raise HTTPException(400, "status: open, done oder skip")
        meta = annotate.save_annotation(d, name, body.get("polygons"), body.get("label"), st, "user",
                                        negatives=body.get("negatives"), classes=body.get("classes"))
        if st == "done" and cfg().get("sync_push_reviews", True) and cfg().get("pvmap_token"):
            threading.Thread(target=_push_review, args=(d, name, meta), daemon=True).start()
        return meta

    def _push_review(d, name, meta):
        """a mask checked by hand → PV-Map as a reviewed result (confirmed PV or no PV); buildings PV-Map does not know are ignored there"""
        try:
            from .. import pvmap
            item = annotate.review_result(d, name, meta, float(cfg().get("kwp_per_m2") or 0.2), cfg())
            if item:
                pvmap.Client.from_config(cfg()).send_results([item], run="review", model="review")
        except Exception:                                        # noqa: BLE001
            pass

    @app.get("/api/sync/status")
    def sync_status():
        """open buildings in the PV-Map work list per priority, the night window and the last sync jobs"""
        from .. import pvmap, sync
        c = cfg()
        out = {"enabled": bool(c.get("sync_enabled")), "requests": bool(c.get("sync_requests")), "start": c.get("sync_start"), "end": c.get("sync_end"),
               "filter": c.get("sync_filter"), "in_window": bool(sync.window(c)),
               "jobs": [j.as_dict() | {"log": None} for j in sorted(mgr.jobs.values(), key=lambda j: j.id, reverse=True)
                        if j.kind == "sync"][:5]}
        try:
            q = pvmap.parse_queue("pvmapqueue:" + (c.get("sync_filter") or "cc=DE"))
            q.pop("limit", None)
            out["queue"] = pvmap.Client.from_config(c).queue_count(model=(c.get("sync_profile") or c.get("profile")),
                                                                    recheck_days=int(c.get("sync_recheck_days") or 365), **q)
        except Exception as e:                                   # noqa: BLE001
            out["queue_error"] = str(e)[:300]
        return out

    @app.get("/api/pvmap/requests")
    def pvmap_requests():
        """check requests in PV-Map (#379) with progress and comparison of repeats"""
        from .. import pvmap
        try:
            return pvmap.Client.from_config(cfg()).requests()
        except pvmap.PVMapError as e:
            raise HTTPException(502, str(e))

    @app.post("/api/pvmap/requests/from-filter")
    def pvmap_request_filter(body: dict = Body(default={})):
        """"Arbeitsliste neu prüfen": a request in PV-Map for the work-list filter (`filter`, default the sync filter), `only`, `profile`;
        started at once"""
        from .. import pvmap
        flt = body.get("filter") or cfg().get("sync_filter") or "cc=DE"
        try:
            q = pvmap.parse_queue("pvmapqueue:" + flt)
            q.pop("limit", None); q.pop("model", None); q.pop("recheck_days", None); q.pop("requested", None)
            out = pvmap.Client.from_config(cfg()).request_filter(q, body.get("only") or "all", body.get("force", True) is not False)
        except pvmap.PVMapError as e:
            raise HTTPException(502, str(e))
        job = Job(cfg()["jobs_dir"], "sync", {"filter": "requested=true", "requests": True,
                                              **({"profile": body["profile"]} if body.get("profile") else {})})
        mgr.submit(job)
        out["job"] = job.as_dict()
        return out

    @app.post("/api/pvmap/requests/{rid}/repeat")
    def pvmap_repeat(rid: str, body: dict = Body(default={})):
        """repeat a request with the current model (e.g. after retraining); `start`: process it now instead of waiting for the poll"""
        from .. import pvmap
        try:
            out = pvmap.Client.from_config(cfg()).repeat(rid, body.get("only") or "all", body.get("force", True) is not False)
        except pvmap.PVMapError as e:
            raise HTTPException(502, str(e))
        if body.get("start"):
            job = Job(cfg()["jobs_dir"], "sync", {"filter": "requested=true", "requests": True,
                                                  **({"profile": body["profile"]} if body.get("profile") else {})})
            mgr.submit(job)
            out["job"] = job.as_dict()
        return out

    @app.post("/api/sync/start")
    def sync_start(body: dict = Body(default={})):
        """start a sync now (optionally limited to `hours` or `max` buildings)"""
        import datetime as _dt
        p = {"filter": body.get("filter") or cfg().get("sync_filter") or "cc=DE"}
        if body.get("hours"):
            p["until"] = (_dt.datetime.now().astimezone() + _dt.timedelta(hours=float(body["hours"]))).isoformat()
        if body.get("max"):
            p["max"] = int(body["max"])
        job = Job(cfg()["jobs_dir"], "sync", p)
        mgr.submit(job)
        return job.as_dict()

    @app.post("/api/datasets/{jid}/register")
    def dataset_register(jid: str, body: dict = Body(default={})):
        """register data (MaStR via PV-Map) for all images of a dataset or the given ones (`names`)"""
        from .. import pvmap
        job = _job(jid)
        d = annotate.ds_dir(job.dir)
        if not os.path.isdir(d):
            raise HTTPException(404, "Datensatz nicht gefunden")
        try:
            cl = pvmap.Client.from_config(cfg())
        except Exception as e:                                   # noqa: BLE001
            raise HTTPException(400, str(e))
        return annotate.register_lookup(d, cl, body.get("names"), float(body.get("radius_m") or 30))

    @app.post("/api/jobs/{jid}/sample")
    def make_sample(jid: str, body: dict = Body(default={})):
        """"Stichprobe prüfen": n random PV hits of a run as a dataset for the review in the mask editor (pvmapper/review.py)"""
        from .. import review
        src = _job(jid)
        if src.kind not in ("buildings", "sync"):
            raise HTTPException(400, "Eine Stichprobe geht für „Gebäude prüfen“ und den PV-Map-Abgleich.")
        n = max(1, min(int(body.get("n") or 100), 1000))
        ids = review.sample_ids(src.dir, n, body.get("seed"))
        if not ids:
            raise HTTPException(400, "Dieser Lauf hat noch keine Treffer mit PV.")
        params = {"from_job": jid, "ids": ids, "prepare_only": True, "sample": True,
                  "name": body.get("name") or f"Stichprobe {jid} – {len(ids)} Treffer",
                  "profile": src.params.get("profile") or cfg().get("profile"), "sources": src.params.get("sources")}
        job = Job(cfg()["jobs_dir"], "train", params)
        mgr.submit(job)
        return job.as_dict()

    @app.post("/api/datasets/{jid}/items/{name}/review")
    def dataset_review(jid: str, name: str, body: dict = Body(...)):
        """the verdict for one image of a sample: right, partly right, or the cause of a false hit (→ hard negative)"""
        from .. import review
        d, name = _item(jid, name)
        try:
            meta = review.set_cause(d, name, body.get("cause"), body.get("note"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        if meta.get("status") == "done" and cfg().get("sync_push_reviews", True) and cfg().get("pvmap_token"):
            threading.Thread(target=_push_review, args=(d, name, meta), daemon=True).start()
        meta["effective_label"] = annotate.effective_label(meta)
        return meta

    @app.get("/api/datasets/{jid}/review")
    def dataset_review_summary(jid: str):
        from .. import review
        return review.summary(_ds(jid))

    @app.get("/api/datasets/{jid}/review/rules")
    def dataset_review_rules(jid: str, max_loss: float = 0.05):
        """thresholds for 'possible' (area, share of the roof, score) from the reviewed sample, and their effect on the run"""
        from .. import review
        src = _job(jid).params.get("from_job")
        if not src:
            raise HTTPException(400, "Kein Stichproben-Datensatz (Lauf unbekannt).")
        rdb = os.path.join(_job(src).dir, "results.sqlite")
        res = review.rule_check(_ds(jid), rdb, max_loss)
        if res.get("beste"):
            res["wirkung_im_lauf"] = review.rule_effect(rdb, res["beste"])
        return res

    @app.post("/api/settings/roof_weak_rule")
    def set_weak_rule(body: dict = Body(...)):
        """switch the rule on (thresholds) or off (null); applies to the next runs"""
        c = dict(cfg())
        rule = body.get("rule")
        c["roof_weak_rule"] = {k: rule.get(k) for k in ("max_area_m2", "max_share", "max_prob")} if rule else None
        cfgmod.save(c, config_path)
        state["cfg"] = c
        return {"roof_weak_rule": c["roof_weak_rule"]}

    @app.post("/api/datasets/{jid}/items/{name}/flags")
    def dataset_flags(jid: str, name: str, body: dict = Body(...)):
        """per image: use its register capacity for the capacity calibration (`use_register`)"""
        d, name = _item(jid, name)
        meta = annotate.read_meta(d, name)
        if "use_register" in body:
            meta["use_register"] = bool(body["use_register"])
        with open(os.path.join(d, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        return {"use_register": meta.get("use_register", False)}

    @app.post("/api/datasets/{jid}/calibrate")
    def dataset_calibrate(jid: str, body: dict = Body(default={})):
        """capacity calibration from the register capacities of a dataset (use: marked | all); save=True stores it for
        `profile` (default: the dataset's model) and every later run with that model uses it"""
        from .. import calibration
        job = _job(jid)
        d = annotate.ds_dir(job.dir)
        if not os.path.isdir(d):
            raise HTTPException(404, "Datensatz nicht gefunden")
        c = cfg()
        use = body.get("use") or "marked"
        if use not in ("marked", "all"):
            raise HTTPException(400, "use: marked oder all")
        prof = body.get("profile") or job.params.get("profile") or c.get("profile")
        if body.get("lookup", True):
            calibration.ensure_register(d, c, use)
        cal = calibration.compute(d, {**c, "profile": prof}, use)
        cal["profile"] = prof
        if body.get("save") and cal["fill_factor"]:
            cal["path"] = calibration.save(c["model_dir"], prof, cal)
        return cal

    @app.get("/api/calibration/{profile}")
    def calibration_get(profile: str):
        from .. import calibration
        return calibration.load(cfg()["model_dir"], profile) or {}

    @app.delete("/api/calibration/{profile}")
    def calibration_delete(profile: str):
        from .. import calibration
        return {"removed": calibration.remove(cfg()["model_dir"], profile)}

    @app.get("/api/geocode")
    def geocode(q: str, limit: int = 6):
        """place / region search (OSM Nominatim): name, bbox and boundary (simplified) of matching places"""
        import requests as _rq
        q = (q or "").strip()
        if len(q) < 2:
            return []
        try:
            r = _rq.get("https://nominatim.openstreetmap.org/search", timeout=15,
                        params={"q": q, "format": "jsonv2", "polygon_geojson": 1, "polygon_threshold": 0.0003,
                                "limit": max(1, min(int(limit), 10)), "accept-language": "de"},
                        headers={"User-Agent": "PV-Mapper (https://github.com/chri6o/deeppvmapper)"})
            r.raise_for_status()
        except Exception as e:                                   # noqa: BLE001
            raise HTTPException(502, f"Ortssuche nicht erreichbar: {type(e).__name__}")
        out = []
        for x in r.json():
            s_, n_, w_, e_ = [float(v) for v in x["boundingbox"]]
            g = x.get("geojson") if (x.get("geojson") or {}).get("type") in ("Polygon", "MultiPolygon") else None
            out.append({"name": x.get("name") or x.get("display_name", "").split(",")[0], "label": x.get("display_name"),
                        "kind": x.get("addresstype") or x.get("type"), "bbox": [w_, s_, e_, n_], "geometry": g,
                        "lat": float(x["lat"]), "lon": float(x["lon"])})
        return out

    @app.post("/api/osm/buildings")
    def osm_buildings(body: dict = Body(...)):
        """OSM building footprints in a bbox [w, s, e, n] or a polygon (GeoJSON geometry); with `inside` only those whose
        centre lies in the polygon. At most 4 km² per request."""
        from shapely.geometry import box as _box, shape as _shape
        from .. import osm
        if body.get("geometry"):
            region = _shape(body["geometry"])
        elif body.get("bbox"):
            a, b_, c_, d_ = [float(x) for x in body["bbox"]]
            region = _box(min(a, c_), min(b_, d_), max(a, c_), max(b_, d_))
        else:
            raise HTTPException(400, "bbox oder geometry fehlt")
        if geo.ground_area_m2(region) > 4e6:
            raise HTTPException(400, "Gebiet zu groß (höchstens 4 km²) – bitte näher heranzoomen oder kleiner zeichnen.")
        try:
            feats = osm.buildings(region, quick=True)
        except Exception as e:                                   # noqa: BLE001
            raise HTTPException(502, str(e))
        if body.get("geometry") and body.get("inside", True):
            feats = [f for f in feats if region.contains(_shape(f["geometry"]).representative_point())]
        return {"type": "FeatureCollection", "features": feats[:5000], "truncated": len(feats) > 5000,
                "attribution": "© OpenStreetMap contributors, ODbL"}

    @app.post("/api/roofs/start")
    def roofs_start(body: dict = Body(...)):
        """roof potential (and PV check) for buildings picked on the map: the features are stored as an input file and a
        'check buildings' job with roof_potential starts"""
        feats = (body.get("features") or [])[:20000]
        if not feats:
            raise HTTPException(400, "Keine Gebäude ausgewählt")
        path = os.path.join(upload_dir, time.strftime("%Y%m%d-%H%M%S-") + f"dachpotenzial-{len(feats)}.geojson")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f, ensure_ascii=False)
        params = {"input": path, "roof_potential": body.get("roof_potential", True), "id_field": "id",
                  "sources": body.get("sources") or "auto", "profile": body.get("profile") or cfg().get("profile"),
                  "save_chips": body.get("save_chips") or "all",
                  **{k: body[k] for k in ("typology", "age_check", "cross_check") if body.get(k) is not None}}
        job = Job(cfg()["jobs_dir"], "buildings", params)
        mgr.submit(job)
        return job.as_dict()

    @app.post("/api/probe/dataset")
    def probe_dataset(body: dict = Body(...)):
        """the probe cut-out with its detected PV as an image of a training dataset (new dataset or appended)"""
        from shapely.geometry import shape, mapping
        from shapely.ops import unary_union
        lat, lon, radius = float(body["lat"]), float(body["lon"]), float(body.get("radius_m", 40))
        utm = f"EPSG:{geo.utm_epsg(lon, lat)}"
        area = geo.reproject(geo.reproject(Point(lon, lat), "EPSG:4326", utm).buffer(radius, cap_style=3), utm, "EPSG:4326")
        polys = [shape(f["geometry"]) for f in ((body.get("polygons") or {}).get("features") or [])]
        pv = unary_union(polys) if polys else None
        bid = f"PROBE-{lat:.5f}_{lon:.5f}"
        c = cfg()
        params = {"prepare_only": True, "profile": body.get("profile") or c.get("profile"),
                  "sources": [body["source"]] if body.get("source") and body["source"] != "auto" else None,
                  "name": body.get("name") or f"Probe {lat:.4f} {lon:.4f}", "append_to": body.get("append_to") or None,
                  "features": [{"type": "Feature", "id": bid, "geometry": mapping(area), "properties": {
                      "id": bid, "label": int(pv is not None), "label_kind": "det_pv" if pv is not None else "det_none",
                      "pv_geometry": mapping(pv) if pv is not None else None, "mask_source": "model",
                      "kwp_detected": body.get("kwp_est"), "source_model": body.get("profile") or c.get("profile"),
                      "extra": {"lon": lon, "lat": lat, "install_year": body.get("install_year"), "layout": body.get("layout")}}}]}
        if params["append_to"]:
            tgt = _job(params["append_to"])
            if not os.path.isdir(annotate.ds_dir(tgt.dir)):
                raise HTTPException(400, "Ziel-Datensatz nicht gefunden")
        job = Job(c["jobs_dir"], "train", params)
        mgr.submit(job)
        return job.as_dict()

    @app.post("/api/datasets/{jid}/items/{name}/typology")
    def dataset_typology(jid: str, name: str, body: dict = Body(default={})):
        """installation typology of the mask currently drawn in the editor (not saved)"""
        d, name = _item(jid, name)
        t = annotate.typology_of(d, name, annotate.read_meta(d, name), body.get("polygons"), cfg())
        return {"summary": t["summary"], "installations": t["installations"]}

    @app.post("/api/datasets/{jid}/items/{name}/outline")
    def dataset_outline(jid: str, name: str, body: dict = Body(...)):
        """editor tool "find outline": boundary of the uniform area around the clicked point"""
        d, name = _item(jid, name)
        tol = body.get("tol", "auto")
        return annotate.outline_at(d, name, float(body.get("x", 0)), float(body.get("y", 0)),
                                   None if tol in (None, "auto") else float(tol))

    @app.get("/api/datasets/{jid}/items/{name}/wandtol")
    def dataset_wandtol(jid: str, name: str):
        """starting tolerance of the wand for this image (texture of the roof)"""
        d, name = _item(jid, name)
        return {"tol": annotate.suggest_tolerance(d, name)}

    @app.get("/api/datasets/{jid}/items/{name}/corners")
    def dataset_corners(jid: str, name: str):
        d, name = _item(jid, name)
        return {"points": annotate.corner_points(d, name)}

    @app.post("/api/datasets/{jid}/items/{name}/suggest")
    def dataset_suggest(jid: str, name: str, body: dict = Body(default={})):
        d, name = _item(jid, name)
        src = "ai" if body.get("provider") else "model"
        det = runtime.detector(cfg(), _job(jid).params.get("profile"))
        if src == "model":
            return {"source": "model", **annotate.suggest_from_model(det, d, name, body.get("cls_threshold", 0.3))}
        try:
            r = ai_label.label_item(cfg(), d, name, body["provider"], body.get("mode", "candidates"), det,
                                    det.p.resolution_m)
        except ai_label.AIError as e:
            raise HTTPException(400, str(e))
        return {"source": "ai", **r}

    # -- jobs ------------------------------------------------------------------------------

    @app.post("/api/jobs")
    def create_job(body: dict = Body(...)):
        kind = body.get("kind")
        params = body.get("params") or {}
        if kind not in ("buildings", "area", "train", "ai_masks", "sync", "roofshape", "ground_inventory", "ground_scan", "ground_capacity", "ground_register", "ground_history", "ground_rerank", "ground_fine", "ground_grw", "ground_coarse_model", "ground_chain_eval", "ground_history_q", "ground_training", "ground_postfilter", "ground_ortho", "ground_extend", "history_eval", "nir_eval", "shape_eval"):
            raise HTTPException(400, "unknown job kind")
        if kind == "buildings" and not params.get("input"):
            raise HTTPException(400, "Keine Gebäudedatei gewählt")
        if kind == "train" and params.get("from_job"):
            src = _job(params["from_job"])
            if src.kind not in ("buildings", "sync", "area"):
                raise HTTPException(400, "Nur Ergebnisse von „Gebäude prüfen“ oder „Fläche auswerten“ lassen sich übernehmen.")
            params.setdefault("profile", src.params.get("profile") or cfg().get("profile"))   # the model that found these
            params.setdefault("sources", src.params.get("sources"))
            params["prepare_only"] = True
            if params.get("append_to"):
                tgt = _job(params["append_to"])
                if not os.path.isdir(annotate.ds_dir(tgt.dir)):
                    raise HTTPException(400, "Ziel-Datensatz nicht gefunden")
        if kind == "roofshape" and not (params.get("bbox") or params.get("geometry")):
            raise HTTPException(400, "Gebiet fehlt: Rechteck/Polygon in der Karte zeichnen oder Begrenzung eintragen (NRW).")
        if kind == "area":
            try:
                params["estimate"] = area_mode.estimate(params, cfg())
            except Exception as e:                               # noqa: BLE001
                raise HTTPException(400, str(e))
        job = Job(cfg()["jobs_dir"], kind, params)
        mgr.submit(job)
        return job.as_dict()

    @app.post("/api/area/estimate")
    def estimate(body: dict = Body(...)):
        try:
            return area_mode.estimate(body, cfg())
        except Exception as e:                                   # noqa: BLE001
            raise HTTPException(400, str(e))

    @app.get("/api/jobs")
    def list_jobs():
        out = [{k: v for k, v in j.as_dict().items() if k not in ("log",)} for j in mgr.jobs.values()]
        return sorted(out, key=lambda d: d["id"], reverse=True)

    def _job(jid) -> Job:
        if jid not in mgr.jobs:
            raise HTTPException(404, "Job unbekannt")
        return mgr.jobs[jid]

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str):
        return _job(jid).as_dict()

    def _delete_job(job: Job) -> dict:
        import shutil
        if job.status in ("running", "queued") or mgr.current is job:
            raise HTTPException(409, "Auftrag läuft noch – erst abbrechen.")
        hand = 0
        d = annotate.ds_dir(job.dir)
        if os.path.isdir(d):
            hand = sum(1 for m in annotate.list_items(d) if m.get("mask_source") == "user" or m.get("has_neg"))
        shutil.rmtree(job.dir, ignore_errors=True)
        mgr.jobs.pop(job.id, None)
        return {"id": job.id, "kind": job.kind, "hand_masks": hand}

    @app.get("/api/cleanup")
    def cleanup_preview(kinds: str = "train,ai_masks"):
        """what 'delete old training data' would remove (trained models in model_dir/custom stay)"""
        ks = set(kinds.split(","))
        out = []
        for j in mgr.jobs.values():
            if j.kind in ks and j.status not in ("running", "queued"):
                d = annotate.ds_dir(j.dir)
                items = annotate.list_items(d) if os.path.isdir(d) else []
                out.append({"id": j.id, "kind": j.kind, "name": j.params.get("name") or "",
                            "images": len(items),
                            "hand_masks": sum(1 for m in items if m.get("mask_source") == "user" or m.get("has_neg"))})
        return sorted(out, key=lambda x: x["id"])

    @app.post("/api/cleanup")
    def cleanup(body: dict = Body(...)):
        ids = body.get("ids") or []
        return {"deleted": [_delete_job(_job(i)) for i in ids if i in mgr.jobs]}

    @app.delete("/api/jobs/{jid}")
    def delete_job(jid: str):
        return _delete_job(_job(jid))

    @app.post("/api/jobs/{jid}/cancel")
    def cancel(jid: str):
        job = _job(jid)
        job.cancel()
        if job.status == "queued":                       # not started yet: cancelled right away (also on disk)
            job.status = "cancelled"
            job.save()
        return {"ok": True}

    @app.post("/api/jobs/{jid}/resume")
    def resume(jid: str):
        old = _job(jid)
        if old.status in ("running", "queued"):
            raise HTTPException(400, "Job läuft bereits")
        job = Job.load(cfg()["jobs_dir"], jid)
        mgr.submit(job)
        return job.as_dict()

    @app.post("/api/jobs/{jid}/restart")
    def restart_job(jid: str, body: dict = Body(default={})):
        """the same check once more from the start (e.g. after retraining): `profile`, `only` = all | pv | none – a new job;
        "Fortsetzen" stays the way to continue a cancelled job"""
        from .. import restart
        try:
            job = restart.restart(_job(jid), cfg()["jobs_dir"], body.get("profile") or None, body.get("only") or "all")
        except ValueError as e:
            raise HTTPException(400, str(e))
        mgr.submit(job)
        return job.as_dict()

    @app.get("/api/jobs/{jid}/files/{name}")
    def job_file(jid: str, name: str):
        path = os.path.join(_job(jid).dir, os.path.basename(name))
        if not os.path.isfile(path):
            raise HTTPException(404)
        return FileResponse(path, filename=f"{jid}_{os.path.basename(name)}")

    @app.get("/api/jobs/{jid}/chips/{name}")
    def chip(jid: str, name: str):
        path = os.path.join(_job(jid).dir, "chips", os.path.basename(name))
        if not os.path.isfile(path):
            raise HTTPException(404)
        return FileResponse(path)

    @app.get("/api/jobs/{jid}/results")
    def results(jid: str, status: str = "", size_class: str = "", limit: int = 500, offset: int = 0):
        job = _job(jid)
        db_path = os.path.join(job.dir, "results.sqlite")
        if not os.path.isfile(db_path):
            return {"rows": [], "geojson": {"type": "FeatureCollection", "features": []}}
        con = sqlite3.connect(db_path)
        if job.kind != "area" and not con.execute("SELECT 1 FROM sqlite_master WHERE name='results'").fetchone():
            return {"rows": [], "total": 0, "geojson": {"type": "FeatureCollection", "features": []}}   # job just started
        if job.kind == "area":
            feats, rows = [], []
            path = os.path.join(job.dir, "installations.geojson")
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as f:
                    fc = json.load(f)
                feats = [ft for ft in fc["features"]
                         if not size_class or ft["properties"]["size_class"] == size_class]
                rows = [ft["properties"] for ft in feats]
            else:                                 # still running: show raw polygons
                for (w,) in con.execute("SELECT wkt FROM polys LIMIT 5000"):
                    feats.append({"type": "Feature", "geometry": mapping(shp_wkt.loads(w)), "properties": {}})
            chips = [{"cell": r[0], "chip": f"cell_{r[0]}.jpg"} for r in
                     con.execute("SELECT id FROM cells WHERE n_polys>0 LIMIT 200")]
            outl = []
            po = os.path.join(job.dir, "installation_outlines.geojson")
            if os.path.isfile(po):
                with open(po, encoding="utf-8") as f:
                    outl = json.load(f)["features"]
                if size_class:
                    keep = {f"#{r['installation_id']}" for r in rows}
                    outl = [o for o in outl if o["properties"]["id"] in keep]
            return {"rows": rows[offset:offset + limit], "total": len(rows),
                    "geojson": {"type": "FeatureCollection", "features": feats[:20000]}, "chips": chips,
                    "installations": {"type": "FeatureCollection", "features": outl[:20000]}}
        where, args = [], []
        nach = status == "nacharbeit"                            # incomplete or missed detections (batch rework)
        from .. import building_mode as _bm
        _bm.ensure_columns(con)
        if status == "gefuehrt":                                 # found only because the register led the way (training examples)
            where.append("guided=1")
        elif status and not nach:
            where.append("status=?")
            args.append(status)
        if nach:
            where.append("status!='fehler'")
        if size_class:
            where.append("size_class=?")
            args.append(size_class)
        sql_where = (" WHERE " + " AND ".join(where)) if where else ""
        total = con.execute("SELECT count(*) FROM results" + sql_where, args).fetchone()[0]
        from .. import building_mode, training
        building_mode.ensure_columns(con)
        cur = con.execute(
            "SELECT id,status,pv_area_m2,kwp_est,size_class,in_range,max_prob,footprint_m2,source,lon,lat,"
            'error,chip,footprint_wkt,pv_wkt,"check",source2,removed,props,kwp_low,kwp_high,layout,installations,'
            'roof_type,roof_area_m2,usable_area_m2,kwp_potential,kwp_pot_low,kwp_pot_high,roof '
            'FROM results' + sql_where +
            (" ORDER BY kwp_est DESC, rowid" if nach else " ORDER BY kwp_est DESC, rowid LIMIT ? OFFSET ?"),
            args if nach else args + [limit, offset])
        allr = cur.fetchall()
        if nach:
            order = {"verpasst": 0, "unvollständig": 1, "verdacht": 2}
            tagged = []
            for r in allr:
                pr = json.loads(r[18] or "{}")
                why = training._nacharbeit(r[1], r[3], pr, r[6])
                if why:
                    tagged.append((order[why], -float(pr.get("pv_kwp") or 0), -(r[6] or 0), why, r))
            tagged.sort(key=lambda t: t[:3])
            total = len(tagged)
            allr = [t[4] for t in tagged][offset:offset + limit]
            whys = {t[4][0]: t[3] for t in tagged}
        rows, feats, insts, roofs_fc = [], [], [], []
        for r in allr:
            d = dict(zip(["id", "status", "pv_area_m2", "kwp_est", "size_class", "in_range", "max_prob",
                          "footprint_m2", "source", "lon", "lat", "error", "chip"], r[:13]))
            pr = json.loads(r[18] or "{}")
            d.update(check=r[15], source2=r[16], removed=json.loads(r[17]) if r[17] else [],
                     pv_kwp_register=pr.get("pv_kwp"), nacharbeit=whys.get(r[0]) if nach else None,
                     kwp_low=r[19], kwp_high=r[20], layout=r[21],
                     installations=[{k: f["properties"].get(k) for k in (
                         "layout", "azimuth_deg", "azimuth2_deg", "tilt_class", "fill_factor", "fill_factor_source",
                         "outline_area_m2", "kwp_est", "kwp_low", "kwp_high", "install_year", "install_year_low",
                         "install_year_high", "module_efficiency", "system")} for f in json.loads(r[22] or "[]")])
            rows.append(d)
            if r[13]:
                feats.append({"type": "Feature", "geometry": mapping(shp_wkt.loads(r[13])),
                              "properties": {"id": d["id"], "status": d["status"], "kind": "building"}})
            else:
                feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [d["lon"], d["lat"]]},
                              "properties": {"id": d["id"], "status": d["status"], "kind": "building"}})
            if r[14]:
                feats.append({"type": "Feature", "geometry": mapping(shp_wkt.loads(r[14])),
                              "properties": {"id": d["id"], "kind": "pv"}})
            # installation outlines from the typology (rows with their gaps), own map layer
            insts += typology.map_features(json.loads(r[22] or "[]"), d["id"])
            # free roof area and obstacles (roofs.py)
            d.update(roof_type=r[23], roof_area_m2=r[24], usable_area_m2=r[25], kwp_potential=r[26], kwp_pot_low=r[27],
                     kwp_pot_high=r[28])
            if r[29]:
                rf = json.loads(r[29])
                d["roof"] = {k: rf.get(k) for k in ("roof_type_basis", "obstacles_area_m2", "shade_area_m2", "pv_area_m2",
                                                     "layout_assumed", "tilt_assumed_deg", "module_efficiency", "faces")}
                for kind in ("free", "obstacles"):
                    if rf.get(kind):
                        roofs_fc.append({"type": "Feature", "geometry": rf[kind], "properties": {
                            "id": d["id"], "kind": kind, "usable_area_m2": d["usable_area_m2"],
                            "kwp_potential": d["kwp_potential"], "kwp_pot_low": d["kwp_pot_low"],
                            "kwp_pot_high": d["kwp_pot_high"], "roof_type": d["roof_type"]}})
        return {"rows": rows, "total": total, "geojson": {"type": "FeatureCollection", "features": feats},
                "installations": {"type": "FeatureCollection", "features": insts},
                "roofs": {"type": "FeatureCollection", "features": roofs_fc}}

    @app.post("/api/jobs/{jid}/export")
    def reexport(jid: str):
        job = _job(jid)
        if job.kind != "buildings":
            raise HTTPException(400, "Nur für Gebäude-Jobs")
        building_mode.export(job)
        job.save()
        return job.as_dict()

    @app.exception_handler(Exception)
    async def on_error(request, exc):                            # noqa: ARG001
        return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)

    return app
