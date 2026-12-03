"""openEO credit budget (Christoph 03.12.2026: the 10,000 free monthly credits were gone after three days).

Every openEO job of the ground-mounted work (coarse search, histories, second check) checks before it is created that the
credits used this month plus an estimate for the job stay under `ground_openeo_budget` (default 8,000 of the 10,000 free
credits, reset on the 1st); otherwise the PV-Mapper job stops cleanly and can be resumed next month. Costs of finished and
failed openEO jobs are booked in <ground_dir>/openeo_credits.json.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading

_lock = threading.Lock()


class BudgetExceeded(RuntimeError):
    pass


def _path(cfg: dict) -> str:
    base = cfg.get("ground_dir") or os.path.join(cfg.get("jobs_dir") or "jobs", "_ground")
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "openeo_credits.json")


def _month() -> str:
    return dt.date.today().strftime("%Y-%m")


def used(cfg: dict, month: str | None = None) -> float:
    try:
        return float(json.load(open(_path(cfg))).get(month or _month(), 0))
    except (OSError, ValueError):
        return 0.0


def add(cfg: dict, credits) -> None:
    try:
        c = float(credits or 0)
    except (TypeError, ValueError):
        return
    if c <= 0:
        return
    with _lock:
        p = _path(cfg)
        try:
            d = json.load(open(p))
        except (OSError, ValueError):
            d = {}
        d[_month()] = round(float(d.get(_month(), 0)) + c, 1)
        json.dump(d, open(p, "w"))


def book(cfg: dict, bj) -> float | None:
    """book the costs of a finished or failed openEO job; → credits or None"""
    try:
        md = bj.describe()
        c = md.get("costs") or (md.get("usage") or {}).get("credits")
    except Exception:                                                # noqa: BLE001
        return None
    add(cfg, c)
    return c


def guard(job, cfg: dict, estimate: float) -> None:
    limit = float(cfg.get("ground_openeo_budget", 8000))
    u = used(cfg)
    if u + estimate > limit:
        raise BudgetExceeded(f"openEO-Budget erreicht: {u:.0f} von {limit:.0f} Credits in {_month()} verbraucht, nächster Auftrag "
                             f"ca. {estimate:.0f}. Neue Credits am Monatsersten; der Auftrag lässt sich dann fortsetzen.")


def status(cfg: dict) -> dict:
    return {"monat": _month(), "verbraucht": round(used(cfg)), "budget": float(cfg.get("ground_openeo_budget", 8000))}
