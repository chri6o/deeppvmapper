"""
System monitor of the PV-Mapper PC (page /system, 29.11.2026): load (CPU, RAM, GPU, temperatures, network, disk), health checks,
requests to the web UI, ETA of running and queued jobs, and switching the PC off – now, after the running job(s), after the whole
queue, or at a time.

Readings come straight from /proc and /sys (no extra packages): CPU from /proc/stat, memory from /proc/meminfo, AMD GPUs from
/sys/class/drm/card*/device (gpu_busy_percent, mem_info_vram_*, hwmon), NVIDIA via nvidia-smi if present. A background thread
samples every 5 s and keeps the last hour.

Switching off needs a sudo rule for the service user (deploy/ssd/files/pvmapper-system.sh writes /etc/sudoers.d/pvmapper-power):
systemctl poweroff, shutdown -h <time>, shutdown -c.
"""

from __future__ import annotations

import collections
import glob
import os
import shutil
import statistics
import subprocess
import threading
import time

SAMPLE_S = 5
KEEP = 720                                       # one hour at 5 s

_lock = threading.Lock()
_hist: collections.deque = collections.deque(maxlen=KEEP)
_req: collections.deque = collections.deque(maxlen=2000)
_started = time.time()
_power = {"mode": None, "since": None, "jobs": [], "by": None}   # mode: current | queue (switch off when done)


# ---------------------------------------------------------------------------------------------------------------------
# readings

def _read(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except Exception:                                              # noqa: BLE001
        return default


def _cpu_times():
    line = (_read("/proc/stat", "") or "").splitlines()[0:1]
    if not line:
        return None
    v = [int(x) for x in line[0].split()[1:]]
    idle = v[3] + (v[4] if len(v) > 4 else 0)
    return sum(v), idle


def meminfo() -> dict:
    out = {}
    for ln in (_read("/proc/meminfo", "") or "").splitlines():
        k, _, rest = ln.partition(":")
        try:
            out[k] = int(rest.split()[0]) * 1024
        except (ValueError, IndexError):
            pass
    total, avail = out.get("MemTotal"), out.get("MemAvailable")
    return {"total": total, "used": (total - avail) if total and avail is not None else None,
            "swap_used": (out.get("SwapTotal", 0) - out.get("SwapFree", 0)) or 0}


def _hwmon_temp(dev_dir):
    for t in sorted(glob.glob(os.path.join(dev_dir, "hwmon", "hwmon*", "temp*_input"))):
        v = _read(t)
        if v and v.lstrip("-").isdigit():
            return round(int(v) / 1000, 1)
    return None


_GPU_NAME = {}


def _gpu_name(dev):
    """the product name: sysfs has it for some cards only; else the name PyTorch reports for the first GPU"""
    if dev in _GPU_NAME:
        return _GPU_NAME[dev]
    n = _read(os.path.join(dev, "product_name"))
    if not n:
        try:
            import torch
            n = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        except Exception:                                          # noqa: BLE001
            n = None
    _GPU_NAME[dev] = n or os.path.basename(os.path.dirname(dev))
    return _GPU_NAME[dev]


def gpus() -> list:
    out = []
    for dev in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        busy = _read(os.path.join(dev, "gpu_busy_percent"))
        if busy is None:
            continue
        used, total = _read(os.path.join(dev, "mem_info_vram_used")), _read(os.path.join(dev, "mem_info_vram_total"))
        pw = None
        for p in glob.glob(os.path.join(dev, "hwmon", "hwmon*", "power1_average")) + glob.glob(os.path.join(dev, "hwmon", "hwmon*", "power1_input")):
            v = _read(p)
            if v and v.isdigit():
                pw = round(int(v) / 1e6, 1)
                break
        out.append({"name": _gpu_name(dev),
                    "util": int(busy) if busy.isdigit() else None,
                    "vram_used": int(used) if used and used.isdigit() else None,
                    "vram_total": int(total) if total and total.isdigit() else None,
                    "temp": _hwmon_temp(dev), "power_w": pw})
    if not out and shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
            for ln in r.stdout.strip().splitlines():
                n, u, mu, mt, t, p = [x.strip() for x in ln.split(",")]
                out.append({"name": n, "util": int(float(u)), "vram_used": int(float(mu)) * 2**20, "vram_total": int(float(mt)) * 2**20,
                            "temp": float(t), "power_w": float(p) if p.replace(".", "").isdigit() else None})
        except Exception:                                          # noqa: BLE001
            pass
    return out


def cpu_temp():
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        if (_read(os.path.join(h, "name")) or "") in ("k10temp", "coretemp", "zenpower", "cpu_thermal"):
            v = _read(os.path.join(h, "temp1_input"))
            if v and v.isdigit():
                return round(int(v) / 1000, 1)
    v = _read("/sys/class/thermal/thermal_zone0/temp")
    return round(int(v) / 1000, 1) if v and v.isdigit() else None


def _net_bytes():
    rx = tx = 0
    for ln in (_read("/proc/net/dev", "") or "").splitlines()[2:]:
        name, _, rest = ln.partition(":")
        if name.strip() in ("lo",) or name.strip().startswith(("docker", "veth", "br-")):
            continue
        f = rest.split()
        if len(f) >= 9:
            rx += int(f[0]); tx += int(f[8])
    return rx, tx


def disk(path="/") -> dict:
    try:
        u = shutil.disk_usage(path)
        return {"path": path, "total": u.total, "used": u.used, "free": u.free}
    except Exception:                                              # noqa: BLE001
        return {"path": path}


# ---------------------------------------------------------------------------------------------------------------------
# sampling thread (also switches the PC off when a "after the job / queue" wish is due)

def _loop(get_mgr):
    prev_cpu, prev_net, prev_t = _cpu_times(), _net_bytes(), time.time()
    while True:
        time.sleep(SAMPLE_S)
        try:
            now, cpu, net = time.time(), _cpu_times(), _net_bytes()
            dt = max(0.001, now - prev_t)
            cpu_pct = None
            if cpu and prev_cpu and cpu[0] > prev_cpu[0]:
                cpu_pct = round(100 * (1 - (cpu[1] - prev_cpu[1]) / (cpu[0] - prev_cpu[0])), 1)
            mem = meminfo()
            g = gpus()
            s = {"t": round(now), "cpu": cpu_pct, "mem": round(100 * mem["used"] / mem["total"], 1) if mem.get("total") and mem.get("used") is not None else None,
                 "gpu": g[0]["util"] if g else None, "vram": round(100 * g[0]["vram_used"] / g[0]["vram_total"], 1) if g and g[0]["vram_total"] else None,
                 "gpu_temp": g[0]["temp"] if g else None, "cpu_temp": cpu_temp(),
                 "rx": round((net[0] - prev_net[0]) / dt), "tx": round((net[1] - prev_net[1]) / dt)}
            with _lock:
                _hist.append(s)
            prev_cpu, prev_net, prev_t = cpu, net, now
            _power_tick(get_mgr())
        except Exception:                                          # noqa: BLE001 – the monitor must never stop
            pass


def start(get_mgr):
    threading.Thread(target=_loop, args=(get_mgr,), name="sysmon", daemon=True).start()


def history(minutes: int = 60) -> list:
    lim = time.time() - minutes * 60
    with _lock:
        return [s for s in _hist if s["t"] >= lim]


# ---------------------------------------------------------------------------------------------------------------------
# requests to the web UI

POLL_PATHS = ("/api/system/", "/api/jobs", "/api/sync/status", "/static/")


def record_request(ip: str, method: str, path: str, status: int, ms: float):
    with _lock:
        _req.append((time.time(), ip or "?", method, path, status, round(ms, 1)))


def requests_summary(minutes: int = 60) -> dict:
    now = time.time()
    with _lock:
        rows = [r for r in _req if r[0] >= now - minutes * 60]
    real = [r for r in rows if not r[3].startswith(POLL_PATHS)]
    per_min = collections.Counter(int((now - r[0]) // 60) for r in rows)
    ips = collections.Counter(r[1] for r in rows)
    errors = [r for r in rows if r[4] >= 500]
    return {"total": len(rows), "per_min": [per_min.get(i, 0) for i in range(minutes - 1, -1, -1)],
            "clients": [{"ip": ip, "n": n} for ip, n in ips.most_common(8)],
            "errors": len(errors), "slow": sorted(({"path": r[3], "ms": r[5]} for r in real), key=lambda x: -x["ms"])[:5],
            "last": [{"t": round(r[0]), "ip": r[1], "method": r[2], "path": r[3][:120], "status": r[4], "ms": r[5]} for r in real[-25:]][::-1]}


# ---------------------------------------------------------------------------------------------------------------------
# jobs: ETA of the running ones, an estimate for the queued ones from earlier jobs of the same kind

def _typical_s(mgr, kind):
    done = [j for j in mgr.jobs.values() if j.kind == kind and j.status == "done" and j.started and j.finished]
    done.sort(key=lambda j: j.finished, reverse=True)
    vals = [j.finished - j.started for j in done[:6]]
    return statistics.median(vals) if vals else None


def jobs_eta(mgr) -> dict:
    now = time.time()
    lanes = []
    for lane, cur, q in (("gpu", mgr.current, mgr.q), ("cpu", mgr.current_cpu, mgr.q_cpu),
                         ("net", getattr(mgr, "current_net", None), getattr(mgr, "q_net", None))):
        if q is None:
            continue
        t = now
        items = []
        if cur is not None:
            d = cur.as_dict()
            eta = d.get("eta_s")
            if eta is None:
                typ = _typical_s(mgr, cur.kind)
                eta = max(0, typ - d["elapsed_s"]) if typ else None
            items.append({"id": cur.id, "kind": cur.kind, "name": (cur.params or {}).get("name"), "status": "running",
                          "done": d["done"], "total": d["total"], "elapsed_s": d["elapsed_s"], "eta_s": eta,
                          "end": round(now + eta) if eta is not None else None})
            t = now + eta if eta is not None else None
        with q.mutex:
            queued = [j for j in list(q.queue) if j.status == "queued" and not j._cancel.is_set()]
        for j in queued:
            typ = _typical_s(mgr, j.kind)
            start_t = t
            t = (t + typ) if (t is not None and typ is not None) else None
            items.append({"id": j.id, "kind": j.kind, "name": (j.params or {}).get("name"), "status": "queued",
                          "typical_s": round(typ) if typ else None, "start": round(start_t) if start_t else None,
                          "end": round(t) if t else None})
        lanes.append({"lane": lane, "items": items, "idle_at": round(t) if t else None, "busy": bool(items)})
    return {"lanes": lanes}


# ---------------------------------------------------------------------------------------------------------------------
# health

def health(cfg: dict, mgr, deep: bool = True) -> list:
    out = []

    def add(name, ok, detail, level=None):
        out.append({"name": name, "status": level or ("ok" if ok else "fail"), "detail": detail})

    up = time.time() - _started
    add("Dienst", True, f"läuft seit {int(up // 3600)} h {int(up % 3600 // 60)} min")
    try:
        sys_up = float((_read("/proc/uptime", "0") or "0").split()[0])
        add("Rechner", True, f"an seit {int(sys_up // 86400)} d {int(sys_up % 86400 // 3600)} h")
    except Exception:                                              # noqa: BLE001
        pass
    seen = set()
    for p in sorted({"/", cfg.get("jobs_dir") or "/", cfg.get("model_dir") or "/"}):
        try:
            dev = os.stat(p).st_dev
        except OSError:
            continue
        if dev in seen:                                            # same file system: once
            continue
        seen.add(dev)
        d = disk(p)
        if d.get("total"):
            free = d["free"] / d["total"]
            add(f"Speicher {p}", free > 0.05, f"{d['free'] / 2**30:.0f} GB frei ({free:.0%})", "warn" if 0.05 < free <= 0.15 else None)
    g = gpus()
    if g:
        t = g[0]["temp"]
        add("Grafikkarte", True, f"{g[0]['name']}, {t} °C" if t is not None else g[0]["name"], "warn" if t and t >= 90 else None)
    else:
        add("Grafikkarte", False, "keine GPU-Daten gefunden", "warn")
    ct = cpu_temp()
    if ct is not None:
        add("Prozessor", ct < 90, f"{ct} °C", "warn" if 80 <= ct < 90 else None)
    mem = meminfo()
    if mem.get("total"):
        r = mem["used"] / mem["total"]
        add("Arbeitsspeicher", r < 0.95, f"{mem['used'] / 2**30:.1f} von {mem['total'] / 2**30:.0f} GB belegt", "warn" if 0.85 <= r < 0.95 else None)
    failed = [j for j in mgr.jobs.values() if j.status in ("failed", "error") and j.finished and j.finished > time.time() - 86400]
    add("Aufträge (24 h)", not failed, f"{len(failed)} fehlgeschlagen" if failed else "keine Fehler", "warn" if failed else None)
    if deep:
        import requests
        t0 = time.time()
        try:                                                       # PV-Map with the token: reachable and the token valid
            from .. import pvmap
            n = pvmap.Client.from_config(cfg).pending()
            add("PV-Map", True, f"erreichbar, Token gültig, {n} Gebäude in Prüfaufträgen offen ({(time.time() - t0) * 1000:.0f} ms)")
        except Exception as e:                                     # noqa: BLE001
            add("PV-Map", False, (str(e) or type(e).__name__)[:120], "warn" if not cfg.get("pvmap_token") else None)
        checks = [("Luftbilder NRW", "https://www.wms.nrw.de/geobasis/wms_nw_dop?SERVICE=WMS&REQUEST=GetCapabilities"),
                  ("openEO (Copernicus)", (cfg.get("openeo_backend") or "https://openeo.dataspace.copernicus.eu").rstrip("/") + "/openeo/1.2/")]
        for name, url in checks:
            t0 = time.time()
            try:
                r = requests.get(url, timeout=6, stream=True)
                ms = (time.time() - t0) * 1000
                add(name, r.status_code < 500, f"HTTP {r.status_code}, {ms:.0f} ms", "warn" if r.status_code >= 400 else None)
                r.close()
            except Exception as e:                                 # noqa: BLE001
                add(name, False, type(e).__name__)
        try:
            from ..ground import store
            con = store.connect(cfg)
            con.execute("SELECT 1")
            con.close()
            add("PostGIS (Freiflächen)", True, "erreichbar")
        except Exception as e:                                     # noqa: BLE001
            add("PostGIS (Freiflächen)", False, type(e).__name__, "warn")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# switching off

def _sudo(*args) -> tuple:
    try:
        r = subprocess.run(["sudo", "-n", *args], capture_output=True, text=True, timeout=10)
        return r.returncode == 0, (r.stderr or r.stdout).strip()[:300]
    except Exception as e:                                         # noqa: BLE001
        return False, str(e)[:300]


def scheduled_shutdown():
    """a shutdown planned with `shutdown -h <time>` (systemd keeps it in /run/systemd/shutdown/scheduled)"""
    txt = _read("/run/systemd/shutdown/scheduled")
    if not txt:
        return None
    kv = dict(ln.split("=", 1) for ln in txt.splitlines() if "=" in ln)
    try:
        usec = int(kv.get("USEC", "0"))
    except ValueError:
        return None
    return {"at": round(usec / 1e6), "mode": kv.get("MODE")} if usec else None


def power_state(mgr) -> dict:
    return {**{k: v for k, v in _power.items()}, "scheduled": scheduled_shutdown(),
            "running": [j.id for j in (mgr.current, mgr.current_cpu, getattr(mgr, "current_net", None)) if j is not None]}


def poweroff_now(delay_s: float = 3.0):
    """switch off after a short delay (the answer to the browser still goes out)"""
    def go():
        time.sleep(delay_s)
        _sudo("/usr/bin/systemctl", "poweroff")
    ok, msg = _sudo("-l", "/usr/bin/systemctl", "poweroff")             # sudo -n -l <cmd>: is it allowed?
    if not ok:
        return False, msg or "keine Berechtigung (sudo-Regel fehlt – pvmapper-update ausführen)"
    threading.Thread(target=go, daemon=True).start()
    return True, "wird ausgeschaltet"


def schedule(at_hhmm: str):
    ok, msg = _sudo("/usr/sbin/shutdown", "-h", at_hhmm)
    return ok, msg


def cancel_all():
    _power.update(mode=None, since=None, jobs=[], by=None)
    if scheduled_shutdown():
        return _sudo("/usr/sbin/shutdown", "-c")
    return True, ""


def after(mgr, mode: str, by: str | None = None):
    """switch off when the running job(s) are done (mode 'current') or when the whole queue is done ('queue')"""
    jobs = [j.id for j in (mgr.current, mgr.current_cpu, getattr(mgr, "current_net", None)) if j is not None]
    if mode == "current" and not jobs:
        return False, "Es läuft gerade kein Auftrag – „sofort“ oder „nach der Warteschlange“ wählen."
    ok, msg = _sudo("-l", "/usr/bin/systemctl", "poweroff")
    if not ok:
        return False, msg or "keine Berechtigung (sudo-Regel fehlt – pvmapper-update ausführen)"
    _power.update(mode=mode, since=round(time.time()), jobs=jobs, by=by)
    return True, ""


def _power_tick(mgr):
    mode = _power.get("mode")
    if not mode or mgr is None:
        return
    running = {j.id for j in (mgr.current, mgr.current_cpu, getattr(mgr, "current_net", None)) if j is not None}
    if mode == "current":
        due = not (running & set(_power["jobs"]))
    else:
        with mgr.q.mutex, mgr.q_cpu.mutex:
            waiting = [j for j in list(mgr.q.queue) + list(mgr.q_cpu.queue) if j.status == "queued" and not j._cancel.is_set()]
        due = not running and not waiting
    if due:
        _power.update(mode=None)
        _sudo("/usr/bin/systemctl", "poweroff")
