"""Settings with defaults; persisted as YAML (pvmapper.yml in the working dir)."""

from __future__ import annotations

import copy
import os

import yaml

DEFAULTS = {
    "model_dir": "models",
    "jobs_dir": "jobs",
    "profile": "nrw",                 # nrw | ign | google
    "device": "auto",                 # auto | cuda | cpu | mps
    "batch_size": 32,                 # patches per GPU batch (16 GB VRAM: 32–64)
    "cls_threshold": None,            # None = profile default
    "seg_threshold": None,
    "patch_overlap": 0.25,            # 0 = no overlap; 0.25–0.5 finds arrays cut by patch borders
    "fetch_workers": 8,               # parallel imagery downloads
    "buffer_m": 3.0,                  # margin around building footprints
    "point_radius_m": 20.0,           # search radius when only a point is given
    "min_pv_area_m2": 3.0,            # smaller detections are treated as noise
    "kwp_per_m2": 0.20,               # rough installed capacity per m² of detected module area
    "kwp_min": None,                  # keep only buildings/installations in this kWp range
    "kwp_max": None,
    "size_classes": [                 # by estimated kWp, upper bound exclusive
        {"name": "S", "label": "bis 30 kWp", "max": 30},
        {"name": "M", "label": "30–100 kWp", "max": 100},
        {"name": "L", "label": "100–750 kWp", "max": 750},
        {"name": "XL", "label": "ab 750 kWp", "max": None},
    ],
    "save_chips": "positive",         # none | positive | all — JPEG previews for review
    "sources": "auto",                # 'auto' or list of source ids / country codes
    "sources_extra": None,            # path to an additional sources YAML
    "area_cell_px": 2560,             # area mode: image cell edge length in pixels
    "pvmap_url": "https://pv-map.solar",  # PV-Map connector (building lists, training samples)
    "pvmap_token": "",                # API token from PV-Map: Verwaltung → Datenquellen → API-Tokens
    "anthropic_api_key": "",          # AI mask suggestions (Claude)
    "anthropic_model": "claude-sonnet-5-5",
    "openai_api_key": "",             # AI mask suggestions (ChatGPT)
    "openai_model": "gpt-5.1",
    "ai_masks": "reviewed",           # training uses AI masks: reviewed (default) | all | none
    "ai_prompt_hint": "",             # extra instruction appended to the AI prompt (e.g. regional roof types)
    "seg_tta": True,                  # average segmentation over flipped images
    "precision": "auto",              # auto = half precision (fp16) on the GPU, fp32 on the CPU; fp32 forces full precision
    "neighbor_factor": 0.2,           # segment every patch scoring ≥ this × classification threshold: the classifier misses
                                      # many PV roofs (scores of 0.2–0.3 on obvious arrays), the segmentation decides
    "register_guided": True,          # PV-Map says a register knows PV on the building: segment it whole, without the classifier's gate
    "cross_check": True,              # second aerial image (other year) as cross-check, where the source has one
    "cross_check_drop": False,        # True: drop fields the second image does not confirm (old rule; lost real PV)
    "postproc": True,                 # mask post-processing (see pvmapper/postproc.py; postproc_* thresholds)
    "roof_filter_outside": True,      # roof search: drop detected areas lying mostly outside the footprint (carport, neighbour, field)
    "roof_min_inside_share": 0.5,     # … share of a detected area that must lie inside the exact footprint
    "roof_clip_buffer_m": 0.5,        # what remains counts up to this distance beyond the footprint (outline offset, eaves)
    "roof_weak_rule": None,           # {max_area_m2, max_share, max_prob}: hits below all three → 'possible' (tier 2); from the sample review
    "ground_db": "postgresql:///pvmapper_ground",   # PostGIS for ground-mounted PV (docs/freiflaechen.md); peer login as the service user
    "ground_dir": None,               # downloads and intermediate files (None = <jobs_dir>/_ground)
    "ground_pilot": "pl-wielkopolskie",   # region key (pvmapper/ground/inventory.py REGIONS, extend with ground_regions)
    "ground_regions": {},             # extra regions: {key: {cc, name, geofabrik: "europe/<path>"}}
    "ground_min_ha": 0.5,             # smaller ground-mounted installations are ignored
    "ground_max_building_share": 0.2, # candidates covered by OSM buildings beyond this share are discarded
    "ground_calibration": None,       # region key whose MaStR density calibration applies (e.g. de-brandenburg); None = start values
    "ground_scan_enabled": False,     # monthly coarse search (openEO, Copernicus Data Space) for the pilot region
    "ground_scan_day": 5,             # day of the month (Sentinel-2 L2A of the last month is complete by then)
    "ground_scan_months": 3,          # window length: temporal median over the last … months
    "ground_scan_skip_months": [12, 1, 2],   # windows ending in these months are skipped (snow, clouds, low sun)
    "ground_scan_worldcover": True,   # second band with ESA WorldCover 2021 per pixel (confidence, not a hard mask)
    "ground_tile_km": 20,             # tile edge (the Eurac process was validated up to 20 km)
    "ground_scan_engine": "lokal",
    "ground_scan_model": "kette",     # local engine: 'kette' = two of Eurac, EarthPV, own model (18.12.2026); or 'eurac'
    "ground_kette_model": "grob-s1s2-v2-2026-12-05.joblib",
    "ground_earthpv_python": "/home/claude/epv/venv/bin/python",          # EarthPV environment (tools/earthpv_infer.py)
    "ground_earthpv_checkpoint": "/home/claude/epv/earthpv_segmentation_v28.ckpt",
    "ground_overture": True,          # Overture building footprints in the building exclusion    # coarse search on the PC from Earth Search COGs ('lokal', 04.12.2026) or via 'openeo'
    "ground_local_threads": 48,       # parallel reads of COG windows (local engine); more requests in flight fill the line
    "ground_s2_source": "pc",         # Sentinel-2 COGs: 'pc' (Planetary Computer, Azure West Europe) or 'earthsearch' (AWS)
    "ground_local_max_cloud": 85,     # scene cloud cover filter, as in the Eurac process
    "ground_history_engine": "lokal", # Sentinel-2 history of the fences on the PC ('lokal') or via 'openeo'
    "ground_history_local_cell_km": 20,   # fences per read window (local history)
    "ground_ortho_use": True,      # module area from orthophotos where the model sees modules (share ≥ 20 %), 20.12.2026
    "ground_history_local_per_month": 3,  # clearest scenes per month (local history)
    "ground_history_local_max_cloud": 60,
    "ground_openeo_parallel": 2,      # batch jobs at the same time (CDSE free tier: 2)
    "ground_openeo_poll_s": 30,
    "openeo_backend": "https://openeo.dataspace.copernicus.eu",
    "sync_enabled": False,            # night sync with PV-Map: fetch the work list, check, send results (PV-Map docs/pvmapper-ergebnisse.md)
    "sync_start": "22:00",            # time window, local time
    "sync_end": "06:00",
    "sync_filter": "cc=DE",           # which buildings: cc, nuts3 (any NUTS level, e.g. DEA2), lau, sub, cls
    "sync_profile": None,             # model for the sync (None = default model)
    "sync_recheck_days": 365,         # look at a building's aerial image again after … days (new image → new check)
    "sync_confirm_score": 0.9,        # cross-check confirmed and score ≥ this → "confirmed" (tier 1) in PV-Map
    "sync_chunk": 500,                # buildings per request to the work list
    "sync_requests": False,           # check requests from PV-Map at once: poll every sync_requests_every_s when the GPU is free (PV-Map #379)
    "sync_requests_every_s": 120,
    "sync_push_reviews": True,        # masks checked in the editor go to PV-Map as "checked by hand"
    "typology": True,                 # classify every detected installation (layout, azimuth, tilt class, fill factor) and
                                      # estimate kWp from outline × fill factor × efficiency (pvmapper/typology.py)
    "typology_file": None,            # own typology.yml (defaults, thresholds); None = the one shipped with pvmapper
    "age_check": True,                # build year of every installation from older flights (pvmapper/age.py) → efficiency, kWp
    "age_max_res_m": 0.4,             # older flights coarser than this are not used
    "roof_potential": False,          # also the free roof area and PV potential of every building (pvmapper/roofs.py)
    "roof_setback_flat_m": 1.0,       # edge distance on flat roofs
    "roof_setback_pitched_m": 0.5,    # … on pitched roofs
    "roof_obstacle_clearance_m": 0.5, # clearance around obstacles (dormers, skylights, units)
    "lod2": True,                     # official 3D building models (NRW) for roof faces and tilt – downloaded per 1 km tile
    "lod2_dir": None,                 # cache for the LoD2 tiles (None = jobs/_lod2)
    "roof_model": None,               # trained roof-shape model (roofshape.py) for buildings without LoD2
    "kwp_calibration": True,          # use the capacity calibration of the active model (pvmapper/calibration.py)
    "typology_push": False,           # send the installations to PV-Map (PV-Map migration 137 and later, docs/typology.md)
    "config_version": 2,
    "web_password": "",               # if set: the web UI asks for this password (any user name)
    "user_agent": "pvmapper/0.1 (+https://github.com/chri6o/deeppvmapper)",
}


SECRET_KEYS = ("pvmap_token", "anthropic_api_key", "openai_api_key", "web_password")
MASK = "••••••"


def public(cfg: dict) -> dict:
    """config for the UI: secrets replaced by a placeholder"""
    return {k: (MASK if k in SECRET_KEYS and v else v) for k, v in cfg.items()}


def load(path: str = "pvmapper.yml") -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            stored = yaml.safe_load(f) or {}
        cfg.update(stored)
        if int(stored.get("config_version") or 1) < 2:
            # saved settings carry the old defaults: move them to the new ones (unless changed by hand)
            if cfg.get("neighbor_factor") == 0.5:
                cfg["neighbor_factor"] = DEFAULTS["neighbor_factor"]
            cfg["config_version"] = DEFAULTS["config_version"]
    return cfg


def save(cfg: dict, path: str = "pvmapper.yml"):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def size_class(kwp: float, classes) -> str:
    for c in classes:
        if c.get("max") is None or kwp < float(c["max"]):
            return c["name"]
    return classes[-1]["name"] if classes else ""


def in_kwp_range(kwp: float, cfg: dict) -> bool:
    lo, hi = cfg.get("kwp_min"), cfg.get("kwp_max")
    return (lo is None or kwp >= float(lo)) and (hi is None or kwp <= float(hi))
