"""System monitor (/system): readings, job ETA, requests, switching off (sudo calls replaced)."""
import queue
import threading
import time
import types

from pvmapper.web import sysmon


class _J:
    def __init__(self, jid, kind, status="queued", started=None, finished=None, done=0, total=0):
        self.id, self.kind, self.status, self.params = jid, kind, status, {"name": jid}
        self.started, self.finished, self.done, self.total = started, finished, done, total
        self._cancel = threading.Event()

    def as_dict(self):
        el = time.time() - self.started if self.started else 0
        rate = self.done / el if el else 0
        return {"done": self.done, "total": self.total, "elapsed_s": round(el, 1),
                "eta_s": round((self.total - self.done) / rate) if rate and self.total else None}


def _mgr(running=None, queued=()):
    m = types.SimpleNamespace(q=queue.Queue(), q_cpu=queue.Queue(), current=running, current_cpu=None, jobs={})
    for j in queued:
        m.q.put(j)
    now = time.time()
    for i in range(3):                                  # earlier trainings took 10 min
        j = _J(f"old{i}", "train", "done", now - 3000 - i, now - 2400 - i); m.jobs[j.id] = j
    if running:
        m.jobs[running.id] = running
    return m


def test_readings_do_not_fail():
    m = sysmon.meminfo(); assert m.get("total") is None or m["total"] > 0
    assert isinstance(sysmon.gpus(), list) and sysmon.disk("/")["total"] > 0
    sysmon.cpu_temp()


def test_jobs_eta():
    now = time.time()
    run = _J("sync1", "sync", "running", now - 600, None, 300, 900)       # 1/3 done in 10 min → 20 min left
    m = _mgr(run, [_J("t1", "train")])
    lanes = {l["lane"]: l for l in sysmon.jobs_eta(m)["lanes"]}
    g = lanes["gpu"]["items"]
    assert g[0]["status"] == "running" and 1100 < g[0]["eta_s"] < 1300
    assert g[1]["status"] == "queued" and abs(g[1]["typical_s"] - 600) < 5 and g[1]["start"] == g[0]["end"]
    assert lanes["gpu"]["idle_at"] == g[1]["end"] and not lanes["cpu"]["busy"]


def test_requests_summary():
    sysmon.record_request("192.168.178.20", "GET", "/api/datasets", 200, 12.5)
    sysmon.record_request("192.168.178.20", "GET", "/api/system/stats", 200, 3)
    sysmon.record_request("192.168.178.21", "POST", "/api/jobs/x", 500, 40)
    r = sysmon.requests_summary(5)
    assert r["total"] >= 3 and r["errors"] >= 1 and len(r["per_min"]) == 5
    assert all(not x["path"].startswith("/api/system/") for x in r["last"]), "the monitor's own polling is not listed"


def test_power_after_jobs(monkeypatch):
    calls = []
    monkeypatch.setattr(sysmon, "_sudo", lambda *a: (calls.append(a) or (True, "")))
    run = _J("sync1", "sync", "running", time.time() - 60, None, 1, 10)
    m = _mgr(run, [_J("t1", "train")])
    assert sysmon.after(_mgr(None), "current")[0] is False, "nothing running: 'after the job' makes no sense"
    ok, _ = sysmon.after(m, "current"); assert ok and sysmon.power_state(m)["mode"] == "current"
    sysmon._power_tick(m); assert ("/usr/bin/systemctl", "poweroff") not in calls, "job still running"
    m.current = None
    sysmon._power_tick(m); assert ("/usr/bin/systemctl", "poweroff") in calls, "job done → switched off"
    calls.clear()
    m2 = _mgr(None, [_J("t2", "train")])
    sysmon.after(m2, "queue"); sysmon._power_tick(m2)
    assert ("/usr/bin/systemctl", "poweroff") not in calls, "queue not empty"
    m2.q.get(); sysmon._power_tick(m2)
    assert ("/usr/bin/systemctl", "poweroff") in calls
    sysmon.cancel_all(); assert sysmon.power_state(m2)["mode"] is None


def test_power_endpoint(tmp_path, monkeypatch):
    import os
    os.environ["PVMAPPER_NO_SCHEDULER"] = "1"
    from fastapi.testclient import TestClient
    from pvmapper import config
    from pvmapper.web.app import create_app
    import yaml
    cfgp = tmp_path / "c.yml"; yaml.safe_dump(dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m")), open(cfgp, "w"))
    calls = []
    monkeypatch.setattr(sysmon, "_sudo", lambda *a: (calls.append(a) or (True, "")))
    c = TestClient(create_app(str(cfgp)), client=("192.168.178.20", 5000))
    assert c.get("/system").status_code == 200 and "system.js?v=" in c.get("/system").text
    s = c.get("/api/system/stats").json(); assert "history" in s and "jobs" in s and "power" in s
    assert c.post("/api/system/power", json={"action": "at", "at": "23:00"}).status_code == 400, "confirmation needed"
    assert c.post("/api/system/power", json={"action": "at", "at": "25:00", "confirm": "AUS"}).status_code == 400
    assert c.post("/api/system/power", json={"action": "at", "at": "23:00", "confirm": "AUS"}).status_code == 200
    assert ("/usr/sbin/shutdown", "-h", "23:00") in calls
    assert c.post("/api/system/power", json={"action": "current", "confirm": "AUS"}).status_code == 409
    far = TestClient(create_app(str(cfgp)), client=("8.8.8.8", 5000))
    assert far.post("/api/system/power", json={"action": "now", "confirm": "AUS"}).status_code == 403
