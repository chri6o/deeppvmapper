"""Ground-mounted PV, step 2: baseline (docs/freiflaechen.md). DB tests need PostGIS: PVMAPPER_GROUND_TEST_DSN."""

import json
import math
import os

import pytest
from shapely.geometry import Polygon, box

from pvmapper.ground import inventory as inv
from pvmapper.ground import store

CFG = {"ground_min_ha": 0.5, "ground_max_building_share": 0.2, "ground_scan_engine": "openeo", "ground_overture": False}
DSN = os.environ.get("PVMAPPER_GROUND_TEST_DSN", "postgresql://postgres@/pvmapper_ground_test?host=/tmp&port=5433")
D = 1 / 111320                         # ≈ 1 m in degrees of latitude


def sq(x, y, m):
    """square of edge m metres at lon x / lat y (lon degrees stretched for ~52°N)"""
    dx = m * D / 0.6157
    return box(x, y, x + dx, y + m * D)


def feat(geom, **tags):
    return json.dumps({"type": "Feature", "geometry": json.loads(json.dumps(geom.__geo_interface__)), "properties": tags})


# -- building overlap (> 20 % → discarded) ---------------------------------------------------------------------------

@pytest.mark.parametrize("share,discard", [(0.19, False), (0.21, True), (1.0, True)])
def test_building_share_rule(share, discard):
    fence = sq(17.0, 52.0, 100)                              # 1 ha
    w = (fence.bounds[2] - fence.bounds[0]) * share
    bld = [box(fence.bounds[0], fence.bounds[1], fence.bounds[0] + w, fence.bounds[3])]
    assert inv.building_share(fence, bld) == pytest.approx(share, abs=0.01)
    rows, c = inv.osm_rows([{"key": "w1", "tags": {"power": "plant", "plant:source": "solar"}, "geom": fence}], bld, "PL", "t", CFG)
    assert (rows[0]["pruefstatus"] == "verworfen") is discard
    assert (rows[0].get("verwurf_grund") == "gebaeude") is discard


def test_roof_and_small_and_parsing():
    lines = [feat(sq(17, 52, 100), **{"@type": "way", "@id": 1, "power": "plant", "plant:source": "solar",
                                      "plant:output:electricity": "1,2 MWp", "start_date": "2021-05"}),
             feat(sq(17.1, 52, 100), **{"@type": "way", "@id": 2, "power": "generator", "generator:source": "solar",
                                        "location": "roof"}),
             feat(sq(17.2, 52, 50), **{"@type": "way", "@id": 3, "power": "plant", "plant:source": "solar"}),   # 0.25 ha
             feat(sq(17.3, 52, 100), **{"@type": "way", "@id": 4, "power": "plant", "plant:source": "wind"})]
    feats = inv.osm_features(lines)
    assert [f["key"] for f in feats] == ["w1", "w3"]                     # roof and wind gone
    rows, c = inv.osm_rows(feats, [], "PL", "t", CFG)
    assert [r["id"] for r in rows] == ["ff-pl-osm-w1"] and c["zu_klein"] == 1
    r = rows[0]
    assert r["quellen"]["osm_leistung_kwp"] == 1200 and r["baujahr_schaetzung"] == 2021
    assert r["split"] in ("train", "test") and r["flaeche_zaun_m2"] == pytest.approx(10000, rel=0.02)
    assert inv.parse_power("5000 kW") == 5000 and inv.parse_power("750000 W") == 750
    assert inv.parse_power("yes") is None and inv.parse_power("12") is None and inv.parse_power("1.5 GW") == 1.5e6


def test_generators_become_module_rows_and_duplicates_merge():
    plant = sq(17, 52, 200)                                              # 4 ha
    x0, y0, x1, y1 = plant.bounds
    rows_geo = [box(x0 + (x1 - x0) * 0.1, y0 + (y1 - y0) * (0.1 + 0.1 * i), x1 - (x1 - x0) * 0.1, y0 + (y1 - y0) * (0.14 + 0.1 * i))
                for i in range(8)]
    feats = [{"key": "w10", "tags": {"power": "plant", "plant:source": "solar"}, "geom": plant},
             {"key": "r11", "tags": {"power": "plant", "plant:source": "solar"}, "geom": plant.buffer(D)}]
    feats += [{"key": f"w{20 + i}", "tags": {"power": "generator", "generator:source": "solar"}, "geom": g}
              for i, g in enumerate(rows_geo)]
    rows, c = inv.osm_rows(feats, [], "PL", "t", CFG)
    assert len(rows) == 1 and c["dubletten"] == 1
    r = rows[0]
    assert set(r["quellen"]["osm"]) == {"w10", "r11"} or set(r["quellen"]["osm"]) == {"r11", "w10"}
    assert r["geom_module"] is not None and r["quellen"]["osm_generatoren"] == 8
    assert 0.2 < r["flaeche_module_m2"] / r["flaeche_zaun_m2"] < 0.4


def test_whole_plant_generator_is_not_module_geometry():
    plant = sq(17, 52, 100)
    feats = [{"key": "w1", "tags": {"power": "plant", "plant:source": "solar"}, "geom": plant},
             {"key": "w2", "tags": {"power": "generator", "generator:source": "solar"}, "geom": plant.buffer(-D)}]
    rows, _ = inv.osm_rows(feats, [], "PL", "t", CFG)
    assert rows[0]["geom_module"] is None and rows[0]["quellen"]["osm_module_flaechig"]


def test_loose_generator_rows_cluster():
    rows_geo = [sq(17, 52 + i * 12 * D, 100).intersection(box(0, 52 + i * 12 * D, 90, 52 + i * 12 * D + 5 * D)) for i in range(10)]
    feats = [{"key": f"w{i}", "tags": {"power": "generator", "generator:source": "solar"}, "geom": g} for i, g in enumerate(rows_geo)]
    rows, _ = inv.osm_rows(feats, [], "PL", "t", CFG)
    assert len(rows) == 1 and len(rows[0]["quellen"]["osm"]) == 10 and rows[0]["geom_module"] is not None


def test_tzsam_merge_and_new():
    osm, _ = inv.osm_rows([{"key": "w1", "tags": {"power": "plant", "plant:source": "solar"}, "geom": sq(17, 52, 100)}],
                          [], "PL", "t", CFG)
    recs = [{"cluster_id": 7, "capacity_mw": 0.9, "constructed_before": "2019-08-01T10:00", "geom": sq(17, 52, 100).buffer(2 * D)},
            {"cluster_id": 8, "capacity_mw": 2.0, "constructed_before": "2022-03-05", "geom": sq(17.5, 52, 150)},
            {"cluster_id": 9, "capacity_mw": 0.1, "geom": sq(17.6, 52, 40)}]
    new, c = inv.tzsam_rows(recs, None, osm, [], "PL", "t", CFG, "zenodo:1")
    assert c["tzsam_zusammengefuehrt"] == 1 and c["tzsam_neu"] == 1 and c["zu_klein"] == 1
    q = osm[0]["quellen"]
    assert q["tzsam"] == ["7"] and q["lizenz_nc"] and q["tzsam_kwp_schaetzung"] == 900 and osm[0]["baujahr_schaetzung"] == 2019
    assert new[0]["id"] == "ff-pl-tz-8" and new[0]["first_seen"] == "2022-03-01" and new[0]["quellen"]["lizenz_nc"]


def test_tzsam_large_cluster_does_not_swallow_small_plant():
    small = sq(17, 52, 150)                                              # 2.25 ha
    osm, _ = inv.osm_rows([{"key": "w1", "tags": {"power": "plant", "plant:source": "solar"}, "geom": small}], [], "PL", "t", CFG)
    big = sq(17, 52, 900)                                                # 81 ha cluster that contains the small plant
    new, c = inv.tzsam_rows([{"cluster_id": 5, "capacity_mw": 83, "geom": big}], None, osm, [], "PL", "t", CFG, "z")
    q = osm[0]["quellen"]
    assert "tzsam_kwp_schaetzung" not in q and q["tzsam_teilweise"] == ["5"]
    assert len(new) == 1 and new[0]["quellen"]["ohne_osm_teil"] and new[0]["flaeche_zaun_m2"] == pytest.approx(81e4 - 2.25e4, rel=0.03)


def test_split_is_spatial_and_stable():
    a, b = sq(17.0, 52.0, 50), sq(17.0 + 20 * D / 0.6157, 52.0, 50)       # 20 m apart: same 10 km block
    assert inv.split_of(a) == inv.split_of(b) == inv.split_of(a)
    blocks = {inv.split_of(sq(15 + i * 0.2, 52, 50)) for i in range(40)}
    assert blocks == {"train", "test"}


def test_read_poly():
    g = inv.read_poly("x\n1\n  0 0\n  0 1\n  1 1\n  1 0\nEND\n!2\n  0.2 0.2\n  0.2 0.4\n  0.4 0.4\n  0.4 0.2\nEND\nEND\n")
    assert g.area == pytest.approx(1 - 0.04)


# -- store -------------------------------------------------------------------------------------------------------------

@pytest.fixture()
def con():
    psycopg = pytest.importorskip("psycopg")
    try:
        admin = psycopg.connect(DSN.replace("/pvmapper_ground_test", "/postgres"), autocommit=True)
    except Exception:                                                  # noqa: BLE001
        pytest.skip("no PostGIS test server")
    admin.execute("DROP DATABASE IF EXISTS pvmapper_ground_test")
    admin.execute("CREATE DATABASE pvmapper_ground_test")
    c = store.connect({"ground_db": DSN})
    store.migrate(c)
    yield c
    c.close()
    admin.execute("DROP DATABASE IF EXISTS pvmapper_ground_test")
    admin.close()


def _row(i="ff-pl-osm-w1", **kw):
    r = {"id": i, "land": "PL", "region": "t", "geom_zaun": sq(17, 52, 100), "flaeche_zaun_m2": 10000, "status": "in_betrieb",
         "herkunft": "bestand_osm", "split": "train", "quellen": {"osm": ["w1"]}, "pruefstatus": "kandidat", "typ": "unbekannt"}
    r.update(kw)
    return r


def test_store_upsert_idempotent_and_protects_reviews(con):
    assert store.upsert(con, [_row()]) == {"neu": 1, "aktualisiert": 0, "geschuetzt": 0}
    assert store.upsert(con, [_row()])["aktualisiert"] == 1
    con.execute("UPDATE freiflaeche SET pruefstatus='manuell_geprueft', typ='tracker' WHERE id='ff-pl-osm-w1'")
    n = store.upsert(con, [_row(typ="unbekannt", quellen={"tzsam": ["7"]})])
    assert n["geschuetzt"] == 1
    st, typ, q = con.execute("SELECT pruefstatus, typ, quellen FROM freiflaeche").fetchone()
    assert (st, typ) == ("manuell_geprueft", "tracker") and q == {"osm": ["w1"], "tzsam": ["7"]}
    fc = store.features(con)
    assert fc["features"][0]["geometry"]["type"] == "MultiPolygon" and fc["features"][0]["properties"]["typ"] == "tracker"
    assert store.stats(con)["rows"][0]["n"] == 1
    store.mark_imported(con, "osm:t", "v1", 1)
    assert store.imported(con, "osm:t", "v1") and not store.imported(con, "osm:t", "v2")


def test_store_rejects_unknown_type(con):
    import psycopg
    with pytest.raises(psycopg.errors.CheckViolation):
        store.upsert(con, [_row(typ="quer")])


def test_inventory_job_end_to_end(con, tmp_path, monkeypatch):
    """job with mocked downloads: OSM plant + TZ-SAM extra row stored, re-run keeps ids"""
    from pvmapper.jobs import Job, runner

    class R:
        text = "r\n1\n  16 51\n  16 54\n  20 54\n  20 51\nEND\nEND\n"
        def raise_for_status(self): pass
    monkeypatch.setattr(inv.requests, "get", lambda *a, **k: R())
    monkeypatch.setattr(inv, "geofabrik_latest", lambda p: ("https://x/w-261117.osm.pbf", "w-261117.osm.pbf"))
    monkeypatch.setattr(inv, "download", lambda url, path, timeout=60: open(path, "wb").write(b"pbf"))
    fence = sq(17, 52, 100)
    monkeypatch.setattr(inv, "extract_osm", lambda pbf, d, log=print: (
        [{"key": "w1", "tags": {"power": "plant", "plant:source": "solar"}, "geom": fence}], []))
    monkeypatch.setattr(inv, "tzsam_file", lambda cfg, d, log=print: ("tz.gpkg", "zenodo:1"))
    monkeypatch.setattr(inv, "read_tzsam", lambda path, bbox: [{"cluster_id": 8, "capacity_mw": 2.0, "geom": sq(18, 52, 150)}])
    cfg = {**CFG, "ground_db": DSN, "jobs_dir": str(tmp_path)}
    for _ in range(2):
        job = Job(str(tmp_path), "ground_inventory", {"region": "pl-wielkopolskie"})
        runner("ground_inventory")(job, cfg)
    ids = [r[0] for r in con.execute("SELECT id FROM freiflaeche ORDER BY id")]
    assert ids == ["ff-pl-osm-w1", "ff-pl-tz-8"] and job.counters["test"] + 0 >= 0
    assert any("2 aktualisiert" in ln for ln in job.log_lines)


# -- step 3: coarse search ---------------------------------------------------------------------------------------------

from pvmapper.ground import coarse  # noqa: E402


def write_tif(path, bands, x0, y0, res=10.0, epsg=32633):
    import numpy as np
    import tifffile
    arr = np.stack(bands).astype("uint8")
    extra = [(33550, "d", 3, (res, res, 0.0)), (33922, "d", 6, (0.0, 0.0, 0.0, x0, y0, 0.0)),
             (34735, "H", 16, (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg))]
    tifffile.imwrite(path, arr if len(bands) > 1 else arr[0], extratags=extra, planarconfig="separate" if len(bands) > 1 else None)


def test_tiles_window_skip():
    reg = box(16.9, 52.0, 17.3, 52.25)                                   # ~27 × 28 km
    ts = coarse.tiles(reg, 20)
    assert 4 <= len(ts) <= 9 and all(t["id"].startswith("E") for t in ts)
    assert sum(t["km2"] for t in ts) == pytest.approx(geo_area(reg) / 1e6, rel=0.02)
    assert coarse.window("2026-10") == ("2026-08-01", "2026-11-01")
    assert coarse.window("2026-01") == ("2025-11-01", "2026-02-01")
    assert coarse.window("2026-12") == ("2026-10-01", "2027-01-01")
    assert coarse.skipped("2026-01", {}) and not coarse.skipped("2026-06", {})
    import datetime as dt
    assert coarse.last_month(dt.date(2026, 1, 5)) == "2025-12"


def geo_area(g):
    from pvmapper import geo
    return geo.ground_area_m2(g)


def test_geotiff_and_polygons(tmp_path):
    import numpy as np
    pv = np.zeros((200, 200), np.uint8)
    pv[20:80, 30:130] = 1                                                # 60 × 100 px = 60 ha at 10 m
    pv[40:50, 60:70] = 0                                                 # hole 1 ha
    pv[150:152, 150:152] = 1                                             # noise
    wc = np.full((200, 200), 40, np.uint8)
    wc[20:80, 30:80] = 10
    f = str(tmp_path / "t.tif")
    write_tif(f, [pv, wc], 500000.0, 5800000.0)
    arr, aff, crs = coarse.read_geotiff(f)
    assert arr.shape == (2, 200, 200) and crs == "EPSG:32633" and aff == (500000.0, 10.0, 5800000.0, -10.0)
    ps = coarse.polygons(arr[0], aff, crs)
    assert len(ps) == 1
    assert geo_area(ps[0]) == pytest.approx(60e4 - 1e4, rel=0.03)
    import cv2
    m = np.zeros((200, 200), np.uint8)
    m[20:80, 30:130] = 1
    wcf = arr[1].astype("float32")
    wcf[20:25, 30:130] = float("nan")
    assert coarse.worldcover_shares(wcf, m)["baum"] > 0.4
    sh = coarse.worldcover_shares(arr[1], m)
    assert sh["baum"] == pytest.approx(0.5, abs=0.01) and sh["acker"] == pytest.approx(0.5, abs=0.01)


def test_match_known_new_and_buildings(con):
    known = _row(geom_zaun=sq(17, 52, 200), flaeche_zaun_m2=40000, split="test")
    store.upsert(con, [known])
    new = sq(17.5, 52, 150)
    housing = sq(17.8, 52, 100)
    n = coarse.match(con, [sq(17, 52, 190), new, housing, sq(18, 52, 30)], "2026-10", "PL", "t", CFG,
                     [housing.buffer(-D)], [None, {"wasser": 0.9}, None, None])
    assert n == {"flaechen": 3, "zu_klein": 1, "gebaeude": 1, "bekannt": 1, "neu": 1}
    assert con.execute("SELECT zeitreihe FROM freiflaeche WHERE id='ff-pl-osm-w1'").fetchone()[0] is None   # see coverage()
    r = con.execute("SELECT herkunft, first_seen::text, typ, methode, quellen FROM freiflaeche WHERE herkunft='suche'").fetchone()
    assert r[:4] == ("suche", "2026-10-01", "floating", "s2_polygon") and r[4]["worldcover_2021"] == {"wasser": 0.9}
    # seen again next month: same id, confidence from the time series
    coarse.match(con, [new.buffer(D)], "2026-11", "PL", "t", CFG, [], None)
    coarse.confidence(con, "t")
    rows = con.execute("SELECT id, konfidenz, zeitreihe FROM freiflaeche WHERE herkunft='suche'").fetchall()
    assert len(rows) == 1 and rows[0][1] == 1.0 and set(rows[0][2]) == {"2026-10", "2026-11"}


def test_coverage_per_plant_on_the_raster(con):
    """a park split into many blobs: coverage from all PV pixels in its fence; tile edge without data ignored"""
    import numpy as np
    from pvmapper import geo as g
    fence = sq(17, 52, 400)                                               # 16 ha
    store.upsert(con, [_row(geom_zaun=fence, flaeche_zaun_m2=160000, split="test")])
    c = g.reproject(fence.centroid, "EPSG:4326", "EPSG:32633")
    x0, y0 = round(c.x) - 1000, round(c.y) + 1000
    aff, crs = (x0, 10.0, y0, -10.0), "EPSG:32633"
    pv = np.zeros((200, 200), np.float32)
    pv[80:120, 80:120] = 1
    pv[90:110, 90:110] = 0                                                # holes: one plant, several fragments
    pv[:, 190:] = 1                                                       # phantom strip at the edge without data
    wc = np.full((200, 200), 40, np.float32)
    wc[:, 190:] = np.nan
    bbox = list(box(*g.reproject(box(x0, y0 - 2000, x0 + 2000, y0), crs, "EPSG:4326").bounds).bounds)
    valid = coarse.valid_area(pv, wc, aff, crs, bbox)
    assert not valid[:, 195].any() and valid[100, 100]
    masks, n = coarse.coverage(con, np.where(valid, pv, 0), valid, aff, crs, bbox, "2026-10")
    z = con.execute("SELECT zeitreihe FROM freiflaeche WHERE id='ff-pl-osm-w1'").fetchone()[0]
    assert n == 1 and z["2026-10"]["s2"] == pytest.approx(0.75, abs=0.05)
    assert coarse.recall(con, "t", "2026-10") == {"n": 1, "hits": 1}
    assert coarse.recall(con, "t", "2026-09") == {"n": 0, "hits": 0}          # not looked at in that month


def test_scan_job_with_mocked_openeo(con, tmp_path, monkeypatch):
    import numpy as np
    from pvmapper.jobs import Job, runner
    base = tmp_path / "_ground" / "pl-wielkopolskie"
    base.mkdir(parents=True)
    (base / "region.poly").write_text("r\n1\n  16.9 52.0\n  16.9 52.1\n  17.1 52.1\n  17.1 52.0\nEND\nEND\n")
    calls = []

    def fake_tiles(conn, todo, start, end, d, cfg, job, state, save_state):
        calls.append((len(todo), start, end))
        from pvmapper import geo as g
        for t in todo:
            pv = np.zeros((100, 100), np.uint8)
            c = g.reproject(box(*t["bbox"]).centroid, "EPSG:4326", "EPSG:32633")
            pv[10:40, 10:60] = 1                                         # 15 ha
            write_tif(os.path.join(d, t["id"] + ".tif"), [pv], round(c.x) - 500, round(c.y) + 500)
            state.setdefault("done", []).append(t["id"])
    monkeypatch.setattr(coarse, "connect", lambda cfg, log=print: object())
    monkeypatch.setattr(coarse, "run_tiles", fake_tiles)
    cfg = {**CFG, "ground_db": DSN, "jobs_dir": str(tmp_path)}
    job = Job(str(tmp_path), "ground_scan", {"region": "pl-wielkopolskie", "month": "2026-01"})
    runner("ground_scan")(job, cfg)
    assert not calls and any("Winterfenster" in ln for ln in job.log_lines)
    job = Job(str(tmp_path), "ground_scan", {"region": "pl-wielkopolskie", "month": "2026-09", "dry_run": True})
    runner("ground_scan")(job, cfg)
    assert not calls and any("Credits" in ln for ln in job.log_lines)
    job = Job(str(tmp_path), "ground_scan", {"region": "pl-wielkopolskie", "month": "2026-09", "max_tiles": 2})
    runner("ground_scan")(job, cfg)
    assert calls == [(2, "2026-07-01", "2026-10-01")]
    assert con.execute("SELECT count(*) FROM freiflaeche WHERE herkunft='suche'").fetchone()[0] == 2
    assert job.counters["neu"] == 2
    con.execute("UPDATE freiflaeche SET first_seen='2026-09-01', zeitreihe='{\"2026-09\":{\"s2\":1}}' WHERE herkunft='suche'")
    store.upsert(con, [_row("ff-pl-s2-202609-phantom", herkunft="suche", region="pl-wielkopolskie", first_seen="2026-09-01", zeitreihe={"2026-09": {"s2": 1}},
                            geom_zaun=box(*coarse.tiles(inventory_poly(base), 20)[0]["bbox"]).centroid.buffer(0.001))])
    job = Job(str(tmp_path), "ground_scan", {"region": "pl-wielkopolskie", "month": "2026-09", "max_tiles": 2})
    runner("ground_scan")(job, cfg)
    ids = [r[0] for r in con.execute("SELECT id FROM freiflaeche WHERE herkunft='suche'")]
    assert "ff-pl-s2-202609-phantom" not in ids and len(ids) == 2           # rerun of the month replaced its candidates


def inventory_poly(base):
    from pvmapper.ground import inventory as gi
    return gi.read_poly((base / "region.poly").read_text())


def test_cpu_lane_and_monthly_tick(tmp_path, monkeypatch):
    import datetime as dt
    from fastapi.testclient import TestClient
    monkeypatch.setenv("PVMAPPER_NO_SCHEDULER", "1")
    from pvmapper.web import app as webapp
    p = tmp_path / "pvmapper.yml"
    p.write_text(f"jobs_dir: {tmp_path}/jobs\nground_scan_enabled: true\nground_pilot: pl-wielkopolskie\n")
    a = webapp.create_app(str(p))
    TestClient(a)
    started = []
    monkeypatch.setattr(webapp.JobManager, "submit", lambda self, job: started.append(job))
    tick = a.state.ground_tick
    assert tick(dt.datetime(2026, 11, 3, 2)) is None                     # before the scan day
    assert tick(dt.datetime(2026, 11, 6, 14)) is None                    # daytime
    j = tick(dt.datetime(2026, 11, 6, 2))
    assert j.kind == "ground_scan" and j.params["month"] == "2026-10"
    assert [x.kind for x in started] == ["ground_inventory", "ground_scan"]      # OSM refreshed before the search
    assert tick(dt.datetime(2026, 11, 7, 2)) is None                     # once per month
    assert tick(dt.datetime(2027, 2, 6, 2)) is None                      # January window skipped
    assert "ground_scan" in webapp.CPU_KINDS


def test_review_by_hand_survives_imports(con):
    store.upsert(con, [_row(), _row("ff-pl-osm-w2", quellen={"osm": ["w2"]})])
    assert store.review(con, "ff-pl-osm-w1", "type", typ="tracker")["typ"] == "tracker"
    store.upsert(con, [_row()])                                              # re-import: type set by hand stays
    assert con.execute("SELECT typ, pruefstatus FROM freiflaeche WHERE id='ff-pl-osm-w1'").fetchone() == ("tracker", "kandidat")
    store.review(con, "ff-pl-osm-w2", "discard", reason="gewaechshaus")
    n = store.upsert(con, [_row("ff-pl-osm-w2", quellen={"osm": ["w2"], "neu": 1})])
    assert n["geschuetzt"] == 1
    r = con.execute("SELECT pruefstatus, verwurf_grund, jsonb_array_length(historie) FROM freiflaeche WHERE id='ff-pl-osm-w2'").fetchone()
    assert r == ("verworfen", "manuell:gewaechshaus", 1)
    store.review(con, "ff-pl-osm-w1", "confirm")
    r = store.review(con, "ff-pl-osm-w1", "confirm", typ="fest_ost_west")          # one click: confirm and classify
    assert (r["pruefstatus"], r["typ"]) == ("manuell_geprueft", "fest_ost_west")
    with pytest.raises(ValueError):
        store.review(con, "ff-pl-osm-w1", "confirm", typ="dach")
    assert store.features(con, "id = %s", ["ff-pl-osm-w1"])["features"][0]["properties"]["historie"][-1]["aktion"] == "confirm"
    assert store.review(con, "ff-pl-osm-w2", "reset")["pruefstatus"] == "kandidat"
    with pytest.raises(ValueError):
        store.review(con, "ff-pl-osm-w1", "discard")                       # reason required
    with pytest.raises(KeyError):
        store.review(con, "gibt-es-nicht", "confirm")


def test_rescan_does_not_resurrect_discarded_candidate(con):
    g = sq(17.5, 52, 150)
    coarse.match(con, [g], "2026-09", "PL", "t", CFG, [], None)
    fid = con.execute("SELECT id FROM freiflaeche WHERE herkunft='suche'").fetchone()[0]
    store.review(con, fid, "discard", reason="keine_pv")
    n = coarse.match(con, [g.buffer(D)], "2026-10", "PL", "t", CFG, [], None)
    assert n["neu"] == 0 and n["bekannt"] == 1
    assert con.execute("SELECT count(*) FROM freiflaeche WHERE herkunft='suche'").fetchone()[0] == 1


# -- step 5 (first stage): capacity ------------------------------------------------------------------------------------

from pvmapper.ground import capacity  # noqa: E402


def test_density_table_and_estimate():
    c = capacity.conf()
    assert capacity.density("fest_sued", 2010, c) == (0.45, 0.65)
    assert capacity.density("fest_sued", 2026, c) == (1.3, 1.7)
    lo, hi = capacity.density("fest_sued", 2024, c)
    assert lo == pytest.approx(1.15) and hi == pytest.approx(1.5)                 # halfway between 2023 and 2025
    assert capacity.density("tracker", None, c) == (0.5, 0.7)
    assert capacity.density("agri_vertikal", 2023, c) == (0.3, 0.4)
    assert capacity.density("unbekannt", None, c) == (0.5, 1.5)
    from pvmapper import typology
    t = typology.settings({})
    e = capacity.estimate({"typ": "fest_sued", "baujahr_schaetzung": 2023, "flaeche_zaun_m2": 100000, "herkunft": "bestand_osm"}, c, t)
    assert (e["kwp_min"], e["kwp_max"], e["methode"]) == (10000, 13000, "zaunflaeche")
    assert e["ac_kw_min"] == pytest.approx(10000 / 1.25, abs=0.1) and e["ac_kw_max"] == pytest.approx(13000 / 1.05, abs=0.1)
    m = capacity.estimate({"typ": "fest_sued", "baujahr_schaetzung": 2023, "flaeche_zaun_m2": 100000, "flaeche_module_m2": 40000,
                           "herkunft": "bestand_osm"}, c, t)
    assert m["methode"] == "modulflaeche" and 40000 * 0.215 / 0.97 < m["kwp_min"] < m["kwp_max"] < 40000 * 0.215 / 0.8
    v = capacity.estimate({"typ": "agri_vertikal", "flaeche_zaun_m2": 100000, "flaeche_module_m2": 5000, "herkunft": "bestand_osm"}, c, t)
    assert v["methode"] == "zaunflaeche"                                         # vertical: module area method not applicable
    s = capacity.estimate({"typ": "unbekannt", "first_seen": "2026-09-01", "flaeche_zaun_m2": 20000, "herkunft": "suche"}, c, t)
    assert s["methode"] == "s2_polygon" and s["kwp_min"] == pytest.approx(2 * 1.3 * 1.15 * 1000)
    # the quarterly retrospective decides the build year: before 2020 → old density, a quarter → its year
    o = capacity.estimate({"typ": "unbekannt", "vor_2020": True, "first_seen": "2026-09-01", "flaeche_zaun_m2": 100000,
                           "herkunft": "bestand_osm"}, c, t)
    assert o["kwp_max"] == pytest.approx(7500)
    n = capacity.estimate({"typ": "unbekannt", "bau_quartal": "2025-04", "first_seen": "2017-01-01", "flaeche_zaun_m2": 100000,
                           "herkunft": "bestand_osm"}, c, t)
    assert n["kwp_min"] == 13000


def test_capacity_apply_with_pvgis_cache(con):
    store.upsert(con, [_row(baujahr_schaetzung=2023, flaeche_zaun_m2=100000, quellen={"osm": ["w1"], "osm_leistung_kwp": 11500}),
                       _row("ff-pl-osm-w2", flaeche_zaun_m2=50000, geom_zaun=sq(17.01, 52.0, 100))])
    calls = []

    class R:
        def raise_for_status(self): pass
        def json(self): return {"outputs": {"totals": {"fixed": {"E_y": 1086.2}}},
                                "inputs": {"mounting_system": {"fixed": {"slope": {"value": 40}}}, "meteo_data": {"radiation_db": "X"}}}

    class Sess:
        def get(self, url, **k):
            calls.append(k["params"]); return R()
    out = capacity.apply(con, "t", {}, log=lambda m: None, session=Sess())
    assert out["anlagen"] == 2 and out["in_spanne"] == 1 and out["median_fehler"] == pytest.approx(0.0)
    assert len(calls) == 1                                                        # both in the same 0.1° cell
    r = con.execute("SELECT kwp_min, kwp_max, methode, ertrag_kwh_kwp FROM freiflaeche WHERE id='ff-pl-osm-w1'").fetchone()
    assert r == (10000, 13000, "zaunflaeche", pytest.approx(1086.2))
    capacity.apply(con, "t", {}, log=lambda m: None, session=Sess())
    assert len(calls) == 1                                                        # cached


# -- registers: MaStR (calibration, DE) and MIOZE (search priority, PL) ------------------------------------------------

from pvmapper.ground import register as greg  # noqa: E402


def test_mioze_parse_and_locate():
    xml = ("<MIOZERegistries>" + "".join(
        f"<MIOZERegistry><DKN>{i}</DKN><Nazwa>X</Nazwa><IdInstalacji>1</IdInstalacji><MiejscowoscInstalacji>{o}</MiejscowoscInstalacji>"
        f"<WojewodztwoInstalacji>{w}</WojewodztwoInstalacji><RodzajInstalacji>{t}</RodzajInstalacji><MocEEInstalacji>{mw}</MocEEInstalacji>"
        f"<DataRozpoczeciaDzialalnosci>2023-05-02</DataRozpoczeciaDzialalnosci></MIOZERegistry>"
        for i, (o, w, t, mw) in enumerate([("Kłodawa", "wielkopolskie", "PVA", "0.999"), ("Nowa Wieś", "wielkopolskie", "PVA", "1"),
                                           ("Gniezno", "wielkopolskie", "WIL", "0.5"), ("Łódź", "łódzkie", "PVA", "1"),
                                           ("Brak", "Wielkopolskie", "PVA", "0,2")])) + "</MIOZERegistries>").encode()
    u = greg.parse_mioze(xml, "wielkopolskie")
    assert [x["ort"] for x in u] == ["Kłodawa", "Nowa Wieś", "Brak"] and u[0]["netto_kw"] == 999 and u[2]["netto_kw"] == 200
    pl = {"klodawa": [(18.9, 52.25, "town")], "nowa wies": [(17.1, 52.1, "village"), (17.9, 52.4, "village")]}
    n = greg.locate(u, pl)
    assert n == {"ort": 1, "mehrdeutig": 1, "fehlt": 1} and u[0]["lonlat"] == (18.9, 52.25)


def test_mastr_parse_synthetic_zip(tmp_path):
    import zipfile
    kat = "<Katalogwerte>" + "".join(f"<Katalogwert><Id>{i}</Id><Wert>{w}</Wert></Katalogwert>" for i, w in
                                     [(1400, "Brandenburg"), (1401, "Berlin"), (852, "Freiflächensolaranlage"), (853, "Gebäudesolaranlage"),
                                      (35, "In Betrieb"), (31, "In Planung")]) + "</Katalogwerte>"
    def unit(n, bl, lage, st, lon="13.5", lat="52.3"):
        return (f"<EinheitSolar><EinheitMastrNummer>SEE{n}</EinheitMastrNummer><Bundesland>{bl}</Bundesland><ArtDerSolaranlage>{lage}</ArtDerSolaranlage>"
                f"<EinheitBetriebsstatus>{st}</EinheitBetriebsstatus><Laengengrad>{lon}</Laengengrad><Breitengrad>{lat}</Breitengrad>"
                f"<Bruttoleistung>9500.5</Bruttoleistung><Nettonennleistung>8000</Nettonennleistung><Inbetriebnahmedatum>2021-06-30</Inbetriebnahmedatum>"
                f"<Gemeinde>Werder</Gemeinde><AnzahlModule>22000</AnzahlModule></EinheitSolar>")
    body = "<EinheitenSolar>" + unit(1, 1400, 852, 35) + unit(2, 1400, 853, 35) + unit(3, 1401, 852, 35) + unit(4, 1400, 852, 31) \
        + unit(5, 1400, 852, 35, "", "") + "</EinheitenSolar>"
    zp = tmp_path / "Gesamtdatenexport_20261118_26.2.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("Katalogwerte.xml", kat.encode("utf-16"))
        z.writestr("EinheitenSolar_1.xml", body.encode("utf-16"))
    u = greg.parse_mastr(str(zp), "Brandenburg", log=lambda m: None)
    assert [x["unit_id"] for x in u] == ["SEE1", "SEE5"]
    assert u[0]["brutto_kw"] == 9500.5 and u[0]["netto_kw"] == 8000 and u[0]["lonlat"] == (13.5, 52.3)
    assert u[0]["attrs"]["module"] == 22000 and u[0]["attrs"]["art"] == "Freiflächensolaranlage" and u[1]["geom_kind"] == "fehlt"


def test_mastr_match_calibrate_evaluate(con):
    from pvmapper import typology
    rows, units = [], []
    for i in range(14):                                                 # 14 parks of 10 ha, 0.9 MWp/ha, built 2023
        x = 13.0 + i * 0.05
        rows.append(_row(f"ff-de-osm-w{i}", land="DE", region="bb", geom_zaun=sq(x, 52.3, 316), flaeche_zaun_m2=100000,
                         split="test" if i % 3 == 0 else "train"))
        c = sq(x, 52.3, 316).centroid
        units.append({"unit_id": f"SEE{i}a", "brutto_kw": 5000, "netto_kw": 4200, "start_date": "2023-04-01", "lonlat": (c.x, c.y), "geom_kind": "einheit"})
        units.append({"unit_id": f"SEE{i}b", "brutto_kw": 4000, "netto_kw": 3300, "start_date": "2023-05-01", "lonlat": (c.x + 0.0005, c.y), "geom_kind": "einheit"})
    units.append({"unit_id": "SEEodd", "brutto_kw": 90000, "netto_kw": 80000, "start_date": "2023-01-01",       # absurd → dropped
                  "lonlat": (13.0 + 14 * 0.05 + 0.0005, 52.3 + 0.0005), "geom_kind": "einheit"})
    rows.append(_row("ff-de-osm-wodd", land="DE", region="bb", geom_zaun=sq(13.0 + 14 * 0.05, 52.3, 100), flaeche_zaun_m2=10000))
    units.append({"unit_id": "SEEfar", "brutto_kw": 1000, "lonlat": (14.9, 52.9), "geom_kind": "einheit"})          # no fence
    store.upsert(con, rows)
    assert greg.save(con, "mastr", "bb", units) == 30
    m = greg.match_mastr(con, "bb")
    assert m == {"einheiten": 30, "zugeordnet": 29, "flaechen": 15}
    ps = greg.pairs(con, "bb")
    cal = greg.calibrate(ps)
    assert cal["verworfen_unplausibel"] == 1 and cal["table"]["2022-"]["median"] == pytest.approx(0.9, abs=0.02)
    ev = greg.evaluate(ps, cal, capacity.conf(), typology.settings({}))
    assert ev["kalibriert"]["median_abs_fehler"] <= ev["startwerte"]["median_abs_fehler"] + 1e-9
    # a re-import of the baseline does not touch matches
    store.upsert(con, rows)
    assert greg.match_mastr(con, "bb")["zugeordnet"] == 29


def test_mioze_gaps(con):
    store.upsert(con, [_row(region="pl", geom_zaun=sq(17.0, 52.0, 100))])
    greg.save(con, "mioze", "pl", [
        {"unit_id": "1-1", "ort": "A", "netto_kw": 999, "lonlat": (17.001, 52.001), "geom_kind": "ort"},
        {"unit_id": "2-1", "ort": "B", "netto_kw": 1000, "lonlat": (17.5, 52.2), "geom_kind": "ort"},
        {"unit_id": "3-1", "ort": "B", "netto_kw": 1000, "lonlat": (17.5, 52.2), "geom_kind": "ort"},
        {"unit_id": "4-1", "ort": "C", "netto_kw": 100, "lonlat": (17.7, 52.2), "geom_kind": "ort"}])
    g = {x["ort"]: x for x in greg.gaps(con, "pl")}
    assert set(g) == {"A", "B"} and g["A"]["luecke"] == 0 and g["B"]["luecke"] == 2 and g["B"]["kw_ac"] == 2000



KONC_MIXED = """1. PRZEDMIOT I ZAKRES DZIAŁALNOŚCI.
Przedmiot działalności objętej niniejszą koncesją stanowi działalność gospodarcza polegająca na
wytwarzaniu energii elektrycznej w następujących instalacjach odnawialnych źródeł energii:
1. elektrowni wiatrowej (WIL), o nazwie Elektrownie Wiatrowe 4xVestas V90 – 2000 kW
   Dzierlin, GPZ Sieradz, o łącznej mocy zainstalowanej 8,080 MW (4 × 2,020 MW),
   zlokalizowanej w miejscowości Charłupia Wielka i w miejscowości Tworkowizna, gmina
   Wróblew, powiat sieradzki, województwo łódzkie,
2. elektrowni fotowoltaicznej (PVA), o łącznej mocy zainstalowanej 4,998 MW,
   zlokalizowanej w miejscowości Ludkowo, gmina Pakość, powiat inowrocławski,
   województwo kujawsko – pomorskie.
2. WARUNKI PROWADZENIA DZIAŁALNOŚCI.
2.1.    Warunki ogólne."""


def test_koncesja_plants_from_decision_text():
    p = greg.koncesja_plants(KONC_MIXED)
    assert [x["rodzaj"] for x in p] == ["WIL", "PVA"]
    assert p[0]["mw"] == pytest.approx(8.08) and p[0]["ort"] == "Charłupia Wielka" and p[0]["woj"] == "łódzkie"
    assert p[1] == {"rodzaj": "PVA", "mw": pytest.approx(4.998), "ort": "Ludkowo", "gmina": "Pakość", "powiat": "inowrocławski",
                    "woj": "kujawsko-pomorskie"}
    one = ("1. PRZEDMIOT I ZAKRES DZIAŁALNOŚCI Przedmiot działalności ... w instalacji odnawialnego źródła energii: elektrowni "
           "fotowoltaicznej (PVA), o łącznej mocy zainstalowanej elektrycznej 1 199,5 MW, zlokalizowanej w miejscowości Leżachów, gmina "
           "Sieniawa, powiat przeworski, województwo podkarpackie. 2. Warunki wykonywania działalności.")
    q = greg.koncesja_plants(one)
    assert len(q) == 1 and q[0]["mw"] == pytest.approx(1199.5) and q[0]["gmina"] == "Sieniawa"
    gas = ("1. PRZEDMIOT I ZAKRES DZIAŁALNOŚCI 1.1. ... w jednostce kogeneracji (SSP), o łącznej mocy zainstalowanej elektrycznej "
           "0,999 MW, wykorzystującej w procesie spalania gaz ziemny, zlokalizowanej w miejscowości Wola Korzeniowa, gmina Szydłowiec, "
           "powiat szydłowiecki, województwo mazowieckie. 2. WARUNKI WYKONYWANIA DZIAŁALNOŚCI.")
    assert greg.koncesja_plants(gas)[0]["rodzaj"] == "SSP"
    alt = ("1. Przedmiot i zakres działalności Przedmiot ... elektrowni fotowoltaicznej (PVA), o łącznej zainstalowanej mocy "
           "elektrycznej 1,998 MW, zlokalizowanej w miejscowości Jakuszów i Dobrzejów, gmina Miłkowice, w województwie dolnośląskim. "
           "2. Warunki wykonywania działalności.")
    r = greg.koncesja_plants(alt)[0]
    assert r["mw"] == pytest.approx(1.998) and r["ort"] == "Jakuszów" and r["woj"] == "dolnośląskie"
    assert greg._voivodeship("warmińsko- mazurskie") == "warmińsko-mazurskie" and greg._voivodeship("pomorskie") == "pomorskie"
    assert greg._voivodeship("zachodniopomorskie") == "zachodniopomorskie"
    u = greg.koncesja_units([dict(x, dkn=7, nr=i + 1, name="TEST sp. z o.o.", nip="1", od="2024-03-01", do="2044-03-01")
                             for i, x in enumerate(p)], "Kujawsko-Pomorskie")
    assert [x["unit_id"] for x in u] == ["K7-2"] and u[0]["netto_kw"] == pytest.approx(4998) and u[0]["start_date"] == "2024-03-01"



def test_register_get_retry_survives_dropped_connection():
    """the URE server dropped connections (SSL EOF, 24.12.2026): a few retries instead of a failed job"""
    calls = []

    class S:
        def get(self, url, headers=None, timeout=None):
            calls.append(url)
            if len(calls) < 3:
                raise requests.exceptions.SSLError("EOF occurred in violation of protocol")
            return type("R", (), {"status_code": 200})()
    import requests
    r = greg.get_retry(S(), "https://example.invalid/x", sleep=lambda s: None)
    assert r.status_code == 200 and len(calls) == 3
    with pytest.raises(requests.RequestException):
        greg.get_retry(type("S2", (), {"get": lambda self, *a, **k: (_ for _ in ()).throw(requests.ConnectionError("x"))})(),
                       "https://example.invalid/y", tries=2, sleep=lambda s: None)



def test_register_429_waits_and_download_is_shared(tmp_path):
    """URE answered 429 when 16 jobs fetched MIOZE within minutes (25.12.2026): wait as told, and fetch the file once per day"""
    waits, codes = [], [429, 200]

    class R:
        def __init__(self, c):
            self.status_code, self.headers, self.content = c, {"Retry-After": "30"}, b"<x/>"

        def raise_for_status(self):
            pass

    class S:
        def get(self, url, headers=None, timeout=None):
            return R(codes.pop(0))
    r = greg.get_retry(S(), "https://example.invalid/x", sleep=waits.append)
    assert r.status_code == 200 and waits == [30.0]
    n = []
    get = lambda s, u: (n.append(u), R(200))[1]
    assert greg.cached_get(str(tmp_path), "m.xml", "u", get=get) == b"<x/>"
    assert greg.cached_get(str(tmp_path), "m.xml", "u", get=get) == b"<x/>" and len(n) == 1

def test_register_match_by_place(con):
    """a place with exactly one area nearby gets its units; a place with two areas stays open (no guessing)"""
    store.upsert(con, [_row("ff-pl-TEST-a", region="pl", geom_zaun=sq(17.0, 52.0, 100), kwp_min=1500, kwp_max=2500),
                       _row("ff-pl-TEST-b", region="pl", geom_zaun=sq(17.5, 52.2, 100)),
                       _row("ff-pl-TEST-c", region="pl", geom_zaun=sq(17.505, 52.2, 100))])
    greg.save(con, "mioze", "pl", [
        {"unit_id": "1-1", "ort": "A", "netto_kw": 999, "lonlat": (17.001, 52.001), "geom_kind": "ort"},
        {"unit_id": "1-2", "ort": "A", "netto_kw": 700, "lonlat": (17.001, 52.001), "geom_kind": "ort"},
        {"unit_id": "2-1", "ort": "B", "netto_kw": 1000, "lonlat": (17.502, 52.2), "geom_kind": "ort"},
        {"unit_id": "3-1", "ort": "C", "netto_kw": 1000, "lonlat": None, "geom_kind": "mehrdeutig"}])
    m = greg.match_places(con, "mioze", "pl")
    assert m == {"einheiten_mit_ort": 3, "zugeordnet": 2, "flaechen": 1}
    c = greg.compare(con, "mioze", "pl")
    assert c["n"] == 1 and c["summe_register_mwp"] == 2 and c["in_spanne"] == 1
    u = greg.place_units(con, ["ff-pl-TEST-a", "ff-pl-TEST-b"])                  # the review panel's register row
    assert list(u) == ["ff-pl-TEST-a"] and u["ff-pl-TEST-a"]["kw"] == 1699 and u["ff-pl-TEST-a"]["quellen"] == ["MIOZE"]



def test_capmodel_trains_gates_and_applies(con, tmp_path):
    """a capacity model that learns the true density beats a crude baseline and becomes active; capacity.apply uses it"""
    import random
    from pvmapper.ground import capmodel, capacity
    random.seed(1)
    rows, units = [], []
    for i in range(120):
        reg = "de-a" if i % 2 else "de-b"
        x, y = 13 + (i % 12) * 0.05, 52 + (i // 12) * 0.05
        ha = random.uniform(2, 40)
        year = random.choice([2018, 2020, 2022, 2024])
        true_kwp = ha * 1e4 * (0.04 + 0.03 * (year - 2018) / 6) * random.uniform(0.95, 1.05)    # density rises with the year
        fid = f"ff-de-TEST-cm{i}"
        rows.append(_row(fid, region=reg, geom_zaun=sq(x, y, math.sqrt(ha * 1e4)), flaeche_zaun_m2=ha * 1e4,
                         kwp_min=ha * 800, kwp_max=ha * 1200, herkunft="suche"))
        units.append((fid, true_kwp, x, y, year))
    store.upsert(con, rows)
    from pvmapper.ground import history_q
    history_q.schema(con)
    for fid, kw, x, y, year in units:
        con.execute("INSERT INTO ground_history_q (fid, bau_quartal, vor_2020, vorlaeufig) VALUES (%s, %s, false, false)", [fid, f"{year}-04"])
    greg.save(con, "mastr", "de-a", [{"unit_id": f"U{i}", "name": "TEST", "brutto_kw": kw, "netto_kw": kw / 1.2, "lonlat": (x, y),
                                       "geom_kind": "einheit", "start_date": f"{year}-05-01"} for i, (fid, kw, x, y, year) in enumerate(units)])
    for i, (fid, *_r) in enumerate(units):
        con.execute("INSERT INTO ground_register_match (source, unit_id, fid, dist_m) VALUES ('mastr', %s, %s, 0) ON CONFLICT DO NOTHING", [f"U{i}", fid])
    cfg = {"jobs_dir": str(tmp_path)}
    rep = capmodel.run_training(con, cfg, log=lambda m: None)
    assert "luftbild" not in rep                                          # no orthophoto areas in this set
    s2 = rep["s2"]
    assert s2["besser"] and s2["modell"]["median_abs"] < 0.15 < s2["bisher"]["median_abs"]
    assert "s2" in capmodel.active(cfg)
    capacity.apply(con, "de-a", cfg, log=lambda m: None, session=type("S", (), {"get": lambda *a, **k: (_ for _ in ()).throw(OSError())})())
    meth = con.execute("SELECT DISTINCT methode FROM freiflaeche WHERE region = 'de-a'").fetchall()
    assert meth == [("s2_modell",)]


def test_method_check_allows_every_capacity_method(con):
    """capacity writes 's2_kalibriert' since the orthophoto calibration – the check must allow it (failed 21.12.2026)"""
    store.upsert(con, [_row()])
    for m in ("modulflaeche", "zaunflaeche", "zaunflaeche_kalibriert", "s2_polygon", "s2_kalibriert", "modulflaeche_modell", "s2_modell"):
        con.execute("UPDATE freiflaeche SET methode = %s", [m])
    store.migrate(con)                                                  # idempotent once widened


def test_capacity_uses_calibration_only_when_switched_on(tmp_path):
    import json as _j
    from pvmapper import typology
    from pvmapper.ground import inventory as gi
    d = gi.workdir({"jobs_dir": str(tmp_path)}, "de-brandenburg")
    _j.dump({"table": {"2022-": {"median": 0.9, "range": [0.85, 0.95], "n": 30}}}, open(os.path.join(d, "calibration.json"), "w"))
    c, t = capacity.conf(), typology.settings({})
    row = {"typ": "unbekannt", "baujahr_schaetzung": 2023, "flaeche_zaun_m2": 100000, "herkunft": "bestand_osm"}
    assert capacity.calibration({"jobs_dir": str(tmp_path)}) is None
    cal = capacity.calibration({"jobs_dir": str(tmp_path), "ground_calibration": "de-brandenburg"})
    e = capacity.estimate(row, c, t, cal)
    assert (e["kwp_min"], e["kwp_max"], e["methode"]) == (8500, 9500, "zaunflaeche_kalibriert")
    assert capacity.estimate({**row, "typ": "tracker"}, c, t, cal)["methode"] == "zaunflaeche"          # own type: start values
    assert capacity.estimate({**row, "baujahr_schaetzung": 2015}, c, t, cal)["methode"] == "zaunflaeche"  # bin not calibrated


def test_scan_measure_only_variant(tmp_path, monkeypatch):
    from pvmapper.jobs import Job, runner
    base = tmp_path / "_ground" / "pl-wielkopolskie"
    base.mkdir(parents=True)
    (base / "region.poly").write_text("r\n1\n  16.9 52.0\n  16.9 52.4\n  17.5 52.4\n  17.5 52.0\nEND\nEND\n")
    seen = {}

    def fake_tiles(conn, todo, start, end, d, cfg, job, state, save_state):
        seen.update(d=d, n=len(todo), wc=state["worldcover"], ids=[t["id"] for t in todo])
        for t in todo:
            state.setdefault("seconds", {})[t["id"]] = 240
            state.setdefault("credits", {})[t["id"]] = 10
    monkeypatch.setattr(coarse, "connect", lambda cfg, log=print: object())
    monkeypatch.setattr(coarse, "run_tiles", fake_tiles)
    monkeypatch.setattr(coarse.store, "connect", lambda cfg: (_ for _ in ()).throw(AssertionError("no DB in measure mode")))
    cfg = {**CFG, "jobs_dir": str(tmp_path)}
    job = Job(str(tmp_path), "ground_scan", {"month": "2026-09", "tile_km": 40, "worldcover": False, "max_tiles": 1, "measure_only": True})
    runner("ground_scan")(job, cfg)
    assert seen["d"].endswith(os.path.join("2026-09", "km40-ohne-wc")) and seen["wc"] is False and seen["n"] == 1
    assert seen["ids"][0].startswith("E") and any("4.0 min, 10 Credits" in ln for ln in job.log_lines)


# -- build date from the Sentinel-2 history and addition per quarter ---------------------------------------------------

from pvmapper.ground import history as ghist  # noqa: E402


def _months(a, b):
    y, m = map(int, a.split("-"))
    out = []
    while f"{y}-{m:02d}" <= b:
        out.append(f"{y}-{m:02d}")
        y, m = (y + (m == 12), m % 12 + 1)
    return out


def synth(build="2021-05", start="2015-07", end="2026-10", winter_gaps=True, noise=0.02, pre_built=False):
    import random
    rnd = random.Random(1)
    ser = {}
    for m in _months(start, end):
        mon = int(m[5:])
        if winter_gaps and mon in (12, 1) and rnd.random() < 0.7:
            continue                                                      # clouds/snow
        built = pre_built or m >= build
        constr = not built and m >= "%s" % (_months("2000-01", build)[-4] if build else "9999")
        d_ndvi = (0.35 if built else 0.25 if constr else 0.0) + rnd.uniform(-noise, noise)
        d_bri = (-0.3 if built else 0.4 if constr else 0.0) + rnd.uniform(-noise, noise)
        ser[m] = (d_ndvi, d_bri)
    return ser


def test_change_point_cases():
    cp = ghist.change_point(synth("2021-05"))
    assert cp["status"] == "gebaut" and cp["bau"] == "2021-05" and cp["beginn"] in ("2021-02", "2021-03", "2021-04")
    assert cp["konfidenz"] > 0.6
    assert ghist.change_point(synth(None, pre_built=True))["status"] == "vor"
    flat = {m: (0.01, 0.0) for m in _months("2016-01", "2026-10")}
    assert ghist.change_point(flat)["status"] == "keine_aenderung"
    assert ghist.change_point({m: (0, 0) for m in _months("2026-01", "2026-05")})["status"] == "zu_wenig_daten"
    late = ghist.change_point(synth("2026-06"))
    assert late["status"] == "gebaut" and late["bau"] == "2026-06"


def test_features_and_parse():
    f = {"2021-06": [0.05, 0.05, 0.05, 0.10, 0.12, 0.10]}                # dark modules, low NDVI
    r = {"2021-06": [0.04, 0.07, 0.05, 0.35, 0.20, 0.12]}                # meadow
    (dn, db), = ghist.features(f, r).values()
    assert dn > 0.3 and db < 0
    js = json.dumps({"2021-06-01T00:00:00Z": [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]], "2021-07-01T00:00:00Z": [[None] * 6, [1] * 6]})
    p = ghist.parse_result(js, 2)
    assert p[0] == {"2021-06": [1, 2, 3, 4, 5, 6]} and set(p[1]) == {"2021-06", "2021-07"}
    cs = "\n".join(["date,feature_index,avg_band_0,avg_band_1,avg_band_2,avg_band_3,avg_band_4,avg_band_5",
                    "2021-06-01T00:00:00Z,1,1,2,3,4,5,6"])
    assert ghist.parse_result(cs, 2)[1]["2021-06"] == [1, 2, 3, 4, 5, 6]
    fc = ghist.geometries([("a", sq(17, 52, 200)), ("b", sq(17.004, 52, 200))])
    parts = [x["properties"]["teil"] for x in fc["features"]]
    assert parts == ["flaeche", "ring", "flaeche", "ring"]
    from shapely.geometry import shape
    assert not shape(fc["features"][1]["geometry"]).intersects(sq(17.004, 52, 200).buffer(-D))       # ring excludes neighbours


def test_history_apply_accuracy_and_zubau(con):
    ghist.schema(con)
    rows = [_row(f"ff-de-osm-w{i}", land="DE", region="bb", geom_zaun=sq(13 + i * 0.05, 52.3, 300), flaeche_zaun_m2=90000)
            for i in range(4)]
    store.upsert(con, rows)
    con.execute("UPDATE freiflaeche SET kwp_min = 7000, kwp_max = 9000, ac_kw_min = 6000, ac_kw_max = 8000")
    for i, b in enumerate(["2021-05", "2021-06", "2022-11", None]):
        cp = ghist.change_point(synth(b, pre_built=b is None))
        ghist.save(con, f"ff-de-osm-w{i}", cp, {})
    assert ghist.apply(con, "bb") == 3
    assert con.execute("SELECT baujahr_schaetzung FROM freiflaeche WHERE id='ff-de-osm-w2'").fetchone()[0] == 2022
    store.upsert(con, rows)                                               # re-import resets the year ...
    ghist.apply(con, "bb")                                                # ... and apply restores it
    assert con.execute("SELECT first_seen::text FROM freiflaeche WHERE id='ff-de-osm-w0'").fetchone()[0] == "2021-05-01"
    greg.save(con, "mastr", "bb", [{"unit_id": "SEE0", "brutto_kw": 8000, "start_date": "2021-04-20",
                                    "lonlat": tuple(sq(13, 52.3, 300).centroid.coords[0]), "geom_kind": "einheit"},
                                   {"unit_id": "SEE2", "brutto_kw": 8000, "start_date": "2022-12-01",
                                    "lonlat": tuple(sq(13.1, 52.3, 300).centroid.coords[0]), "geom_kind": "einheit"}])
    greg.match_mastr(con, "bb")
    acc = ghist.accuracy(con, "bb")
    assert acc["n"] == 2 and acc["median_abs_monate"] == 1
    con.execute("UPDATE freiflaeche SET kwp_min = 7000, kwp_max = 9000, ac_kw_min = 6000, ac_kw_max = 8000")
    z = ghist.zubau(con, "bb")
    assert [(e["quartal"], e["n"], e["dc_mw_min"]) for e in z["reihe"]] == [("2021-Q2", 2, 14.0), ("2022-Q4", 1, 7.0)]
    assert z["ohne_quartal"]["vor_2015"] == 1
    zg = ghist.zubau(con, "bb", group="groesse")
    assert {e["segment"] for e in zg["reihe"]} == {"5–20 MW"}
    rq = ghist.register_quarters(con, "bb")
    assert [(r["quartal"], r["dc_mw"]) for r in rq] == [("2021-Q2", 8.0), ("2022-Q4", 8.0)]


def test_openeo_retry(monkeypatch):
    monkeypatch.setattr(coarse.time, "sleep", lambda s: None)

    class J:
        log_lines = []
        def log(self, m): self.log_lines.append(m)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("[502] Bad Gateway")
        return "finished"
    j = J()
    assert coarse.retry(flaky, j, "Status") == "finished" and len(j.log_lines) == 2
    with pytest.raises(RuntimeError):
        coarse.retry(lambda: (_ for _ in ()).throw(RuntimeError("down")), j, "Status", tries=3)


def test_mastr_url_newest_by_date():
    class R:
        text = ('<a href="https://download.marktstammdatenregister.de/Gesamtdatenexport_20261118_26.2.zip">a</a>'
                '<a href="https://download.marktstammdatenregister.de/Stichtag/Gesamtdatenexport_20261001_26.1.zip">b</a>')
        def raise_for_status(self): pass

    class S:
        def get(self, *a, **k): return R()
    assert greg.mastr_url(S()).endswith("Gesamtdatenexport_20261118_26.2.zip")


def test_ground_jobs_resume_after_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("PVMAPPER_NO_SCHEDULER", "1")
    from pvmapper.jobs import Job
    from pvmapper.web import app as webapp
    jd = tmp_path / "jobs"
    a = Job(str(jd), "ground_scan", {"month": "2026-09"}); a.status = "running"; a.save()
    b = Job(str(jd), "buildings", {"input": "x"}); b.status = "queued"; b.save()
    got = []
    monkeypatch.setattr(webapp.JobManager, "_worker", lambda self, cpu=False: None)
    mgr = webapp.JobManager(lambda: {"jobs_dir": str(jd)})
    monkeypatch.setattr(mgr, "submit", lambda job: got.append(job.id))
    mgr.load_existing()
    assert got == [a.id] and mgr.jobs[b.id].status == "cancelled"
    assert Job.load(str(jd), b.id).status == "cancelled"                  # stays cancelled after the next restart


def test_history_spatial_groups():
    fences = [(f"a{i}", sq(13.0 + i * 0.001, 52.3, 50)) for i in range(5)] + [(f"b{i}", sq(14.5 + i * 0.001, 52.9, 50)) for i in range(3)]
    gs = ghist.spatial_groups(fences, 10, 4)
    assert sorted(len(g) for g in gs) == [1, 3, 4] and all(len({f[0][0] for f in g}) == 1 for g in gs)


def test_migrate_concurrently_without_deadlock(con):
    import threading
    import psycopg
    store._MIGRATED.clear()
    errs = []

    def go():
        try:
            c = psycopg.connect(DSN, autocommit=True)
            for _ in range(5):
                store._MIGRATED.clear()
                store.migrate(c)
            c.close()
        except Exception as e:                                          # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=go) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs
    d = con.execute("SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'freiflaeche_methode_check'").fetchone()[0]
    assert "zaunflaeche_kalibriert" in d


# -- second check of the coarse search (rerank, docs/freiflaechen.md › Trainingsprogramm) ------------------------------------

def test_rerank_shape_features():
    from pvmapper.ground import rerank
    park = rerank.shape_features(sq(13, 52.3, 300))                       # 9 ha square, axis-parallel
    assert park["log_ha"] == pytest.approx(0.954, abs=0.02) and park["rect"] > 0.98 and park["orient"] < 0.1   # LAEA grid is rotated a few degrees here
    ring = rerank.shape_features(sq(13, 52.3, 300).difference(sq(13.0005, 52.3005, 150)))
    assert ring["holes"] == 1 and ring["compact"] < park["compact"]


def test_rerank_s2_features():
    from pvmapper.ground import rerank
    pv = [600, 700, 650, 900, 1500, 1200]                                  # dark, low NDVI
    field = [400, 700, 500, 3500, 2200, 1300]                              # green field
    win, prev = ["2026-07", "2026-08"], ["2025-07", "2025-08"]
    f = rerank.s2_features({"2026-07": pv, "2026-08": pv, "2025-07": field, "2025-08": field},
                           {m: field for m in win + prev}, win, prev)
    assert f["n_months"] == 2 and f["d_ndvi"] > 0.3 and f["d_ndvi_prev"] > 0.3 and f["ndvi"] < f["ndvi_ring"]
    assert rerank.s2_features({}, {}, win, prev) == {"n_months": 0}


def _poly_rows(con, rerank, n, x0, label_kind):
    """n polygons near x0; label_kind 'pv' (dark, low NDVI) or 'acker' (bright field) with feature noise"""
    import numpy as np
    from shapely.geometry import MultiPolygon
    rng = np.random.default_rng(len(label_kind) * 7 + n)
    for i in range(n):
        g = sq(x0 + (i % 20) * 0.02, 52.0 + (i // 20) * 0.02, 150 + 10 * (i % 5))
        pvlike = label_kind == "pv"
        f = {k: 0.0 for k in rerank.FEATURES}
        f.update({"log_ha": 0.5 + rng.normal(0, 0.2), "rect": 0.9 + rng.normal(0, 0.05), "n_months": 3,
                  "ndvi": (0.2 if pvlike else 0.6) + rng.normal(0, 0.08), "ndvi_ring": 0.6 + rng.normal(0, 0.05),
                  "d_bright": (-0.4 if pvlike else 0.1) + rng.normal(0, 0.15), "wc_acker": 0.8})
        f["d_ndvi"] = f["ndvi_ring"] - f["ndvi"]
        con.execute("INSERT INTO ground_scan_poly (region, month, idx, geom, area_m2, feats, split) VALUES (%s,%s,%s, "
                    "ST_Multi(ST_SetSRID(ST_GeomFromWKB(decode(%s,'hex')),4326)), %s, %s::jsonb, %s)",
                    ["de-t", "2026-09", (0 if pvlike else 10000) + i, MultiPolygon([g]).wkb_hex, geo_area(g), json.dumps(f),
                     inv.split_of(g)])
        c = g.centroid
        if pvlike:
            con.execute("INSERT INTO ground_register (source, unit_id, region, geom, geom_kind, brutto_kw, start_date) VALUES "
                        "('mastr', %s, 'de-t', ST_SetSRID(ST_MakePoint(%s,%s),4326), 'einheit', 3000, '2024-05-01')",
                        [f"SEEt{i}", c.x, c.y])


def test_rerank_labels_train_apply(con, tmp_path):
    pytest.importorskip("sklearn")
    from pvmapper.ground import rerank
    rerank.schema(con)
    cfg = {**CFG, "ground_dir": str(tmp_path), "ground_scan_months": 3,
           "ground_regions": {"de-t": {"cc": "DE", "name": "T", "register": "mastr"}, "pl-t": {"cc": "PL", "name": "P"}}}
    _poly_rows(con, rerank, 120, 13.0, "pv")
    _poly_rows(con, rerank, 160, 14.0, "acker")
    # a later unit (after the window start) next to a field: unknown, not negative
    con.execute("INSERT INTO ground_register (source, unit_id, region, geom, geom_kind, brutto_kw, start_date) "
                "SELECT 'mastr', 'SEElate', 'de-t', ST_Centroid(geom), 'einheit', 900, '2026-08-15' FROM ground_scan_poly WHERE idx = 10000")
    lab = rerank.labels(con, cfg, "de-t", "2026-09")
    assert lab["mastr:1"] == 120 and lab["mastr:0"] == 159 and lab["ohne:"] == 1
    rep = rerank.train(con, cfg, ["de-t"], "t1", log=lambda m: None)
    assert rep["training_oof"]["gefunden_ab_1ha"] >= 0.85 and rep["test"]["auc"] > 0.9
    assert os.path.exists(tmp_path / "rerank" / "t1.pkl") and (tmp_path / "rerank" / "t1.json").exists()
    # apply writes the score to the candidates of the search that overlap a polygon
    g = con.execute("SELECT ST_AsBinary(geom) FROM ground_scan_poly WHERE idx = 10005").fetchone()[0]
    from shapely import wkb as _wkb
    store.upsert(con, [_row("ff-de-s2-x", land="DE", region="de-t", herkunft="suche", geom_zaun=_wkb.loads(bytes(g)).geoms[0])])
    out = rerank.apply(con, cfg, "de-t", "2026-09", "t1", log=lambda m: None)
    assert out["kandidaten"] == 1
    k, q = con.execute("SELECT konfidenz, quellen FROM freiflaeche WHERE id = 'ff-de-s2-x'").fetchone()
    assert k < 0.5 and q["nachpruefung"]["modell"] == "t1"


def test_rerank_review_labels_win(con):
    from shapely.geometry import MultiPolygon
    from pvmapper.ground import rerank
    rerank.schema(con)
    g = sq(17, 52, 200)
    con.execute("INSERT INTO ground_scan_poly (region, month, idx, geom, area_m2, split) VALUES ('pl-t', '2026-09', 1, "
                "ST_Multi(ST_SetSRID(ST_GeomFromWKB(decode(%s,'hex')),4326)), 40000, 'train')", [MultiPolygon([g]).wkb_hex])
    store.upsert(con, [_row("ff-pl-s2-1", region="pl-t", herkunft="suche", geom_zaun=g)])
    con.execute("UPDATE freiflaeche SET pruefstatus = 'verworfen', verwurf_grund = 'manuell:acker' WHERE id = 'ff-pl-s2-1'")
    cfg = {"ground_regions": {"pl-t": {"cc": "PL", "name": "P"}}}
    assert rerank.labels(con, cfg, "pl-t", "2026-09") == {"review:0": 1}


def test_region_pbf_is_the_largest_extract(tmp_path):
    for name, size in [("places.osm.pbf", 50), ("solar.osm.pbf", 10), ("wielkopolskie-261117.osm.pbf", 500), ("power.osm.pbf", 80)]:
        (tmp_path / name).write_bytes(b"x" * size)
    assert inv.region_pbf(str(tmp_path)).endswith("wielkopolskie-261117.osm.pbf")
    assert inv.region_pbf(str(tmp_path / "nichts")) is None


def test_rerank_geometries_small_enough():
    import math
    from shapely.geometry import Polygon
    from pvmapper.ground import rerank
    pts = [(13 + 0.003 * math.cos(a / 200 * 2 * math.pi) + (0.00002 if a % 2 else 0), 52 + 0.002 * math.sin(a / 200 * 2 * math.pi))
           for a in range(400)]                                      # jagged, pixel-like outline with 400 vertices
    items = [(str(i), Polygon([(x + i * 0.01, y) for x, y in pts])) for i in range(40)]
    fc = rerank.geometries(items)
    assert len(fc["features"]) == 80 and len(json.dumps(fc)) < 400_000
    assert fc["features"][0]["properties"] == {"fid": "0", "teil": "flaeche"}


def test_rerank_s2_jobs_split_on_error_and_store(con, tmp_path, monkeypatch):
    """openEO mocked: the first job of 4 polygons fails → split in two halves, both succeed; features land per polygon"""
    from shapely.geometry import MultiPolygon
    from pvmapper.ground import coarse as gc, history as gh, rerank
    rerank.schema(con)
    for i in range(4):
        g = sq(13 + i * 0.01, 52.3, 120)
        con.execute("INSERT INTO ground_scan_poly (region, month, idx, geom, area_m2, split) VALUES ('de-t', '2026-09', %s, "
                    "ST_Multi(ST_SetSRID(ST_GeomFromWKB(decode(%s,'hex')),4326)), 14400, 'train')", [i, MultiPolygon([g]).wkb_hex])
    calls = []

    class Asset:
        def __init__(self, n): self.name, self.n = "r.json", n
        def download(self, path):
            per = [[600, 700, 650, 900, 1500, 1200] if k % 2 == 0 else [400, 700, 500, 3500, 2200, 1300] for k in range(self.n)]
            json.dump({"2026-07-01T00:00:00Z": per, "2026-08-01T00:00:00Z": per}, open(path, "w"))

    class BJ:
        def __init__(self, n): self.n, self.fail = n, n == 8               # first job: 4 polygons + 4 rings
        def start(self): pass
        def status(self): return "error" if self.fail else "finished"
        def logs(self, level=None): return [{"message": "boom"}]
        def get_results(self): return type("R", (), {"get_assets": lambda s: [Asset(self.n)]})()

    class Cube:
        def __init__(self, fc): self.n = len(fc["features"])
        def create_job(self, **kw): calls.append(self.n); return BJ(self.n)
    monkeypatch.setattr(rerank, "build", lambda conn, fc, s, e: Cube(fc))
    monkeypatch.setattr(gc, "connect", lambda cfg, log=None: object())
    monkeypatch.setattr(rerank.time, "sleep", lambda s: None)
    logs = []
    job = type("J", (), {"log": lambda s, m: logs.append(m), "check_cancel": lambda s: None, "step": lambda s, **k: None,
                         "total": 0, "done": 0})()
    cfg = {"ground_dir": str(tmp_path), "ground_scan_months": 3, "ground_openeo_poll_s": 0}
    monkeypatch.setattr(inv, "workdir", lambda c, r: str(tmp_path))
    assert rerank.s2(con, cfg, "de-t", "2026-09", job) == 2
    assert calls == [8, 4, 4] and any("geteilt" in m and "boom" in m for m in logs)
    f = con.execute("SELECT feats FROM ground_scan_poly WHERE idx = 3").fetchone()[0]
    assert f["n_months"] == 2 and f["d_ndvi"] > 0.3
    assert rerank.s2(con, cfg, "de-t", "2026-09", job) == 0              # all done: nothing to do


def test_rerank_geometries_are_valid():
    from shapely.geometry import Polygon, shape
    from pvmapper.ground import rerank
    bow = Polygon([(13, 52), (13.002, 52.002), (13.002, 52), (13, 52.002)])          # self-intersecting
    near = [(str(i), sq(13 + i * 0.0021, 52.3, 230)) for i in range(5)]               # neighbours eat the rings
    fc = rerank.geometries([("b", bow)] + near)
    assert all(shape(f["geometry"]).is_valid and not shape(f["geometry"]).is_empty for f in fc["features"])


def test_rerank_rings_keep_a_gap_to_all_polygons():
    from shapely.geometry import shape
    from pvmapper.ground import rerank
    near = [(str(i), sq(13 + i * 0.0045, 52.3, 230)) for i in range(4)]
    fc = rerank.geometries(near)
    polys = [shape(f["geometry"]) for f in fc["features"][0::2]]
    for f in fc["features"][1::2]:
        r = shape(f["geometry"])
        assert r.is_valid and all(r.distance(p) > 3e-5 for p in polys)          # ≥ ~3 m apart


def test_rerank_polygon_on_tile_border_counts_once():
    from pvmapper import geo
    from pvmapper.ground import rerank
    ts = coarse.tiles(box(16.9, 52.0, 17.3, 52.25), 20)
    x0, y0 = (int(v) * 1000 for v in ts[0]["id"][1:].split("N"))
    g = geo.reproject(box(x0 + 500, y0 + 500, x0 + 900, y0 + 900), "EPSG:3035", "EPSG:4326")
    assert sum(rerank.in_core(g, t["id"], 20) for t in ts) == 1


def test_rerank_extent_is_union_of_boxes():
    from shapely.geometry import shape
    from pvmapper.ground import rerank
    fc = rerank.geometries([(str(i), sq(13 + i * 0.003, 52.3, 150)) for i in range(3)])
    ex = rerank.extent(fc)
    g = shape(ex["features"][0]["geometry"])
    assert len(ex["features"]) == 1 and g.is_valid and all(g.contains(shape(f["geometry"])) for f in fc["features"])


def test_mastr_auto_confirm_candidates(con):
    g1, g2, g3 = sq(13.0, 52.3, 200), sq(13.1, 52.3, 200), sq(13.2, 52.3, 200)
    store.upsert(con, [_row("ff-de-s2-a", land="DE", region="bb", herkunft="suche", geom_zaun=g1, first_seen="2026-09-01"),
                       _row("ff-de-s2-b", land="DE", region="bb", herkunft="suche", geom_zaun=g2, first_seen="2026-09-01"),
                       _row("ff-de-s2-c", land="DE", region="bb", herkunft="suche", geom_zaun=g3, first_seen="2026-09-01")])
    con.execute("UPDATE freiflaeche SET pruefstatus = 'verworfen' WHERE id = 'ff-de-s2-c'")      # hand review stays
    units = [{"unit_id": "SEEa", "brutto_kw": 5000, "start_date": "2024-04-01", "lonlat": tuple(g1.centroid.coords[0]), "geom_kind": "einheit"},
             {"unit_id": "SEEb", "brutto_kw": 5000, "start_date": "2026-11-01", "lonlat": tuple(g2.centroid.coords[0]), "geom_kind": "einheit"},
             {"unit_id": "SEEc", "brutto_kw": 5000, "start_date": "2020-01-01", "lonlat": tuple(g3.centroid.coords[0]), "geom_kind": "einheit"}]
    greg.save(con, "mastr", "bb", units)
    assert greg.auto_confirm(con, "bb") == 1                              # b: unit only after the window
    st = dict(con.execute("SELECT id, pruefstatus FROM freiflaeche").fetchall())
    assert st == {"ff-de-s2-a": "gegenprobe_bestaetigt", "ff-de-s2-b": "kandidat", "ff-de-s2-c": "verworfen"}
    h = con.execute("SELECT historie FROM freiflaeche WHERE id = 'ff-de-s2-a'").fetchone()[0]
    assert h[-1]["von"] == "mastr" and h[-1]["zeit"]
    ohne = store.features(con, "NOT " + greg.NEAR_SQL.format(m=100, date=""))
    assert ohne["features"] == []                                         # all three have a unit nearby
    near = greg.nearest_units(con, ["ff-de-s2-a", "ff-de-s2-b"])
    assert near["ff-de-s2-a"]["n"] == 1 and near["ff-de-s2-a"]["abstand_m"] == 0 and near["ff-de-s2-b"]["von"] == "2026-11-01"
    # hand rejection as "no PV" with a unit from 2024 on: lifted (20.12.2026); c's unit is from 2020: stays rejected
    con.execute("UPDATE freiflaeche SET pruefstatus = 'verworfen', verwurf_grund = 'manuell:keine_pv' WHERE id IN ('ff-de-s2-b', 'ff-de-s2-c')")
    assert greg.confirm_rejected(con, "bb") == 1
    st, q = con.execute("SELECT pruefstatus, quellen FROM freiflaeche WHERE id = 'ff-de-s2-b'").fetchone()
    assert st == "gegenprobe_bestaetigt" and q["erstpruefung"] == {"status": "verworfen", "grund": "manuell:keine_pv"}
    assert con.execute("SELECT pruefstatus FROM freiflaeche WHERE id = 'ff-de-s2-c'").fetchone()[0] == "verworfen"


def test_review_no_image_sets_aside_and_reset_clears(con):
    store.upsert(con, [_row("ff-de-s2-n", land="DE", region="bb", herkunft="suche")])
    r = store.review(con, "ff-de-s2-n", "no_image")
    assert (r["pruefstatus"], r["wartet_auf"]) == ("kandidat", "luftbild")
    assert store.features(con, "wartet_auf IS DISTINCT FROM 'luftbild'")["features"] == []
    r = store.review(con, "ff-de-s2-n", "reset")
    assert r["wartet_auf"] is None


@pytest.mark.parametrize("reason", ["acker", "wiese", "brache", "see"])
def test_review_discard_land_reasons(con, reason):
    store.upsert(con, [_row("ff-de-s2-r", land="DE", region="bb", herkunft="suche")])
    assert store.review(con, "ff-de-s2-r", "discard", reason=reason)["verwurf_grund"] == f"manuell:{reason}"


def test_rerank_reject_low_only_without_register_and_not_as_label(con):
    from shapely.geometry import MultiPolygon
    from pvmapper.ground import rerank
    rerank.schema(con)
    cfg = {"ground_regions": {"de-t": {"cc": "DE", "name": "T", "register": "mastr"}, "pl-t": {"cc": "PL", "name": "P"}}}
    gs = {k: sq(13 + i * 0.05, 52.3, 200) for i, k in enumerate("abcd")}
    store.upsert(con, [_row(f"ff-de-s2-{k}", land="DE", region="de-t", herkunft="suche", geom_zaun=g,
                            quellen={"nachpruefung": {"wert": w}}) for (k, g), w in zip(gs.items(), [0.02, 0.5, 0.03, 0.01])])
    con.execute("UPDATE freiflaeche SET wartet_auf = 'luftbild' WHERE id = 'ff-de-s2-d'")             # set aside: stays
    c = gs["c"].centroid
    greg.save(con, "mastr", "de-t", [{"unit_id": "SEEx", "brutto_kw": 900, "start_date": "2020-01-01",   # unit near c: stays
                                      "lonlat": (c.x, c.y), "geom_kind": "einheit"}])
    assert rerank.reject_low(con, cfg, "de-t", log=lambda m: None) == 1
    st = dict(con.execute("SELECT id, pruefstatus FROM freiflaeche").fetchall())
    assert st == {"ff-de-s2-a": "verworfen", "ff-de-s2-b": "kandidat", "ff-de-s2-c": "kandidat", "ff-de-s2-d": "kandidat"}
    con.execute("INSERT INTO ground_scan_poly (region, month, idx, geom, area_m2, split) VALUES ('de-t', '2026-09', 1, "
                "ST_Multi(ST_SetSRID(ST_GeomFromWKB(decode(%s,'hex')),4326)), 40000, 'train')", [MultiPolygon([gs["a"]]).wkb_hex])
    lab = rerank.labels(con, cfg, "de-t", "2026-09")
    assert "review:0" not in lab                                           # a model decision is no training label
    with pytest.raises(ValueError):
        rerank.reject_low(con, cfg, "pl-t", log=lambda m: None)


def test_rerank_region_outline_limits_register_rules(con, tmp_path, monkeypatch):
    from pvmapper.ground import rerank
    rerank.schema(con)
    monkeypatch.setattr(inv, "workdir", lambda c, r: str(tmp_path))
    (tmp_path / "region.poly").write_text("r\n1\n  12.9 52.2\n  13.12 52.2\n  13.12 52.4\n  12.9 52.4\nEND\nEND\n")
    cfg = {"ground_regions": {"de-t": {"cc": "DE", "name": "T", "register": "mastr"}}}
    inside, outside = sq(13.0, 52.3, 200), sq(13.2, 52.3, 200)              # 13.2 lies across the border
    store.upsert(con, [_row("ff-de-s2-in", land="DE", region="de-t", herkunft="suche", geom_zaun=inside, quellen={"nachpruefung": {"wert": 0.01}}),
                       _row("ff-de-s2-out", land="DE", region="de-t", herkunft="suche", geom_zaun=outside, quellen={"nachpruefung": {"wert": 0.01}})])
    assert rerank.reject_low(con, cfg, "de-t", log=lambda m: None) == 1
    assert dict(con.execute("SELECT id, pruefstatus FROM freiflaeche").fetchall())["ff-de-s2-out"] == "kandidat"


# -- orthophoto check (ground/fine.py) ---------------------------------------------------------------------------------

def test_fine_decide_cases():
    from pvmapper.ground import fine
    d = fine.decide
    assert d("2025-06", 0.95, 0.5, "2024-03", "gebaut", "2026-09-01")["empfehlung"] == "bestaetigen"
    assert d("2025-06", 0.05, 0.5, None, "keine_aenderung", "2026-09-01")["empfehlung"] == "verwerfen"
    assert d("2023-05", 0.05, 0.5, "2025-04", "gebaut", "2026-09-01")["empfehlung"] == "pruefen"      # photo before the build
    assert d("2019-05", None, 0.5, None, "keine_aenderung", "2026-09-01")["empfehlung"] == "verwerfen"  # old photo, no build
    assert d(None, None, 0.5, None, None, "2026-09-01")["empfehlung"] == "pruefen"


def test_fine_photo_month_by_time_probing():
    import datetime as dt
    import numpy as np
    from pvmapper.ground import fine
    taken = "2024-05"                                                  # the current photo exists from May 2024 on

    class Fake:
        crs, native_resolution_m = "EPSG:2180", 0.25
        def __init__(self, t=None): self.t = t
        def fetch(self, win):
            t = (self.t or "9999-99")[:7]
            v = 120 if t >= taken else (60 if t >= "2019-01" else 0)        # older photo 2019, nothing before
            a = np.full((48, 48, 3), v, np.uint8)
            a[::2] += 10 if v else 0
            return a
    import dataclasses
    orig = dataclasses.replace
    dataclasses.replace = lambda s, **kw: Fake(kw.get("extra_params", {}).get("TIME"))
    try:
        assert fine.photo_month(Fake(), sq(17, 52, 100), dt.date(2026, 11, 30)) == taken
    finally:
        dataclasses.replace = orig


def test_fine_train_and_predict_tiny(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import numpy as np
    from pvmapper.ground import fine
    monkeypatch.setattr(fine, "_net", lambda pretrained=True, log=print: fine.__dict__["_net_orig"](False, log))
    cfg = {"ground_dir": str(tmp_path)}
    d = fine.chip_dir(cfg)
    rng = np.random.default_rng(0)
    items = []
    for i in range(60):
        pv = i % 2
        img = np.full((64, 64, 3), 60 if pv else 170, np.uint8) + rng.integers(0, 20, (64, 64, 3)).astype(np.uint8)
        mask = np.zeros((64, 64), np.uint8); mask[16:48, 16:48] = 255
        fine.save_chip(d, f"t{i}", img, mask)
        items.append((f"t{i}", pv, "test" if i >= 50 else "train"))
    rep = fine.train(cfg, items, "tiny", epochs=3, log=lambda m: None, device="cpu")
    assert rep["n_train"] == 50 and rep["test"]["auc"] > 0.8
    net, thr = fine.load(cfg, "tiny", "cpu")
    assert 0 <= thr <= 1


def test_fine_training_rows_and_history_status(con):
    from pvmapper.ground import fine, history as gh
    store.upsert(con, [_row("ff-pl-s2-ok", region="pl-t", herkunft="suche"),
                       _row("ff-pl-s2-no", region="pl-t", herkunft="suche", geom_zaun=sq(17.1, 52, 100)),
                       _row("ff-pl-s2-auto", region="pl-t", herkunft="suche", geom_zaun=sq(17.2, 52, 100))])
    store.review(con, "ff-pl-s2-ok", "confirm")
    store.review(con, "ff-pl-s2-no", "discard", reason="acker")
    con.execute("UPDATE freiflaeche SET pruefstatus = 'verworfen', verwurf_grund = 'modell:nachpruefung' WHERE id = 'ff-pl-s2-auto'")
    rows = {r[0]: r[2:] for r in fine.training_rows(con)}
    assert rows == {"ff-pl-s2-ok": (1, "test"), "ff-pl-s2-no": (0, "test")}          # model decisions are no labels
    gh.schema(con)
    gh.save(con, "ff-pl-s2-ok", {"status": "gebaut", "bau": "2025-04", "sprung": 0.3, "konfidenz": 0.8}, {})
    gh.save(con, "ff-pl-s2-no", {"status": "keine_aenderung", "sprung": 0.02}, {})
    assert fine.history_status(con) == {"ff-pl-s2-ok": ("gebaut", "2025-04"), "ff-pl-s2-no": ("keine_aenderung", None)}


def test_grw_load_annotate_and_labels(con, tmp_path):
    """Global Renewables Watch: EPSG:3857 file → region rows, quellen.grw on overlapping finds, PL positives for the
    second check only when built before the scan window; hand reviews still win"""
    pyogrio = pytest.importorskip("pyogrio")
    import numpy as np
    from pyproj import Transformer
    from shapely import to_wkb
    from shapely.geometry import MultiPolygon
    from shapely.ops import transform
    from pvmapper.ground import grw, rerank
    rerank.schema(con)
    grw.schema(con)
    cfg = {"ground_dir": str(tmp_path), "ground_regions": {"pl-t": {"cc": "PL", "name": "P"}}}
    (tmp_path / "pl-t").mkdir()
    (tmp_path / "pl-t" / "region.poly").write_text("r\n1\n  16.9 52.0\n  16.9 52.4\n  17.5 52.4\n  17.5 52.0\nEND\nEND\n")
    (tmp_path / "grw").mkdir()
    to3857 = Transformer.from_crs(4326, 3857, always_xy=True).transform
    plants = [(sq(17.0, 52.1, 200), 2021, 3), (sq(17.2, 52.1, 200), 2024, 2), (sq(18.5, 52.1, 200), 2020, 1)]   # last: outside
    from pyogrio.raw import write
    write(str(tmp_path / "grw" / "solar_all_2024q2_v1.gpkg"),
          np.array([to_wkb(transform(to3857, g)) for g, _, _ in plants], dtype=object),
          [np.array([y for _, y, _ in plants]), np.array([q for _, _, q in plants]), np.array(["landcover_10"] * 3, dtype=object),
           np.array([40000.0] * 3)],
          ["construction_year", "construction_quarter", "landcover_in_2018", "area"], geometry_type="Polygon", crs="EPSG:3857")
    assert grw.load(con, cfg, "pl-t", log=lambda m: None) == 2
    store.upsert(con, [_row("ff-pl-s2-1", region="pl-t", herkunft="suche", geom_zaun=sq(17.0, 52.1, 180))])
    a = grw.annotate(con, "pl-t")
    assert a["suche:kandidat"] == 1 and a["grw_ohne_bestand"] == 1
    q = con.execute("SELECT quellen FROM freiflaeche WHERE id = 'ff-pl-s2-1'").fetchone()[0]
    assert q["grw"]["jahr"] == 2021 and q["grw"]["quartal"] == 3
    for i, g in enumerate([sq(17.0, 52.1, 200), sq(17.2, 52.1, 200), sq(17.3, 52.1, 200)]):
        con.execute("INSERT INTO ground_scan_poly (region, month, idx, geom, area_m2, split) VALUES ('pl-t', '2024-06', %s, "
                    "ST_Multi(ST_SetSRID(ST_GeomFromWKB(decode(%s,'hex')),4326)), 40000, 'train')", [i, MultiPolygon([g]).wkb_hex])
    # window 2024-04 … 2024-06: the 2024-Q2 plant is not yet "before the window", the third polygon has no GRW plant
    assert rerank.labels(con, {**cfg, "ground_scan_months": 3}, "pl-t", "2024-06") == {"grw:1": 1, "ohne:": 2}
    con.execute("UPDATE freiflaeche SET pruefstatus = 'verworfen', verwurf_grund = 'manuell:acker' WHERE id = 'ff-pl-s2-1'")
    assert rerank.labels(con, {**cfg, "ground_scan_months": 3}, "pl-t", "2024-06") == {"review:0": 1, "ohne:": 2}


def test_fine_decide_grw():
    from pvmapper.ground import fine
    g = {"jahr": 2021, "quartal": 3}
    assert fine.decide(None, None, 0.5, None, None, "2026-09-01", g)["empfehlung"] == "bestaetigen"
    assert fine.decide("2020-05", 0.05, 0.5, None, "keine_aenderung", "2026-09-01", g)["empfehlung"] == "bestaetigen"  # photo older
    assert fine.decide("2024-05", 0.05, 0.5, None, None, "2026-09-01", g)["empfehlung"] == "pruefen"     # newer photo shows no PV


def test_rerank_s1_features_and_parse():
    import numpy as np
    from pvmapper.ground import history, rerank
    txt = json.dumps({"2026-07-01T00:00:00Z": [[0.2, 0.02], [0.05, 0.01]], "2026-08-01T00:00:00Z": [[0.25, 0.03], [0.05, 0.012]]})
    res = history.parse_result(txt, 2, 2)
    assert res[0]["2026-07"] == [0.2, 0.02] and len(res[1]) == 2
    f = rerank.s1_features(res[0], res[1], ["2026-07", "2026-08", "2026-09"])
    assert f["s1_n"] == 2 and f["s1_d_vv"] > 5 and -12 < f["s1_ratio"] < -8      # panels: ~6 dB brighter than the field
    assert rerank.s1_features({}, {}, ["2026-07"]) == {"s1_n": 0}
    m = rerank._matrix([{"s1_vv": -3.0}], ["s1_vv", "ndvi"])
    assert m[0, 0] == -3.0 and np.isnan(m[0, 1])


def test_fine_newest_photo_prefers_newer_layer():
    import datetime as dt
    from pvmapper.ground import fine
    today = dt.date(2026, 12, 1)
    assert fine.newest_photo(None, today, {"high": "2026-05", "std": "2026-08"}.get) == ("2026-05", "high")   # recent: no 2nd probe
    assert fine.newest_photo(None, today, {"high": "2024-04", "std": "2025-06"}.get) == ("2025-06", "std")
    assert fine.newest_photo(None, today, {"high": None, "std": "2024-09"}.get) == ("2024-09", "std")
    assert fine.newest_photo(None, today, {"high": "2024-04", "std": "2022-06"}.get) == ("2024-04", "high")
    assert fine.newest_photo(None, today, {"high": None, "std": None}.get) == (None, None)


def test_fine_decide_old_photo_without_history_is_not_rejected():
    from pvmapper.ground import fine
    assert fine.decide("2024-10", 0.05, 0.5, None, None, "2026-09-01")["empfehlung"] == "pruefen"
    assert fine.decide("2026-05", 0.05, 0.5, None, None, "2026-09-01")["empfehlung"] == "pruefen"
    assert fine.decide("2026-07", 0.05, 0.5, None, None, "2026-09-01")["empfehlung"] == "verwerfen"
    assert fine.decide("2014-03", 0.05, 0.5, None, "keine_aenderung", "2026-09-01")["empfehlung"] == "verwerfen"


def test_fine_decide_with_score():
    from pvmapper.ground import fine
    # open case + sure score → confirm; + low score and a photo without PV → reject
    assert fine.decide("2024-10", 0.05, 0.5, None, None, "2026-09-01", None, 0.97, 0.95, 0.10)["empfehlung"] == "bestaetigen"
    assert fine.decide("2024-10", 0.05, 0.5, None, None, "2026-09-01", None, 0.05, 0.95, 0.10)["empfehlung"] == "verwerfen"
    assert fine.decide(None, None, 0.5, None, None, "2026-09-01", None, 0.05, 0.95, 0.10)["empfehlung"] == "pruefen"    # no photo: stays open
    # a rejection against a sure score goes back to the hand check; S2 'no change' is not overridden by the score
    assert fine.decide("2026-08", 0.05, 0.5, None, None, "2026-09-01", None, 0.98, 0.95, 0.10)["empfehlung"] == "pruefen"
    assert fine.decide(None, None, 0.5, None, "keine_aenderung", "2026-09-01", None, 0.98, 0.95, 0.10)["empfehlung"] == "pruefen"
    assert fine.decide("2024-10", 0.05, 0.5, None, None, "2026-09-01")["empfehlung"] == "pruefen"           # no score: as before
    assert fine.decide("2024-10", 0.05, 0.5, None, None, "2026-09-01", None, 0.99)["empfehlung"] == "pruefen"  # default: rule off


def test_rerank_edge_features_and_geometries():
    import numpy as np
    from shapely.geometry import shape
    from pvmapper.ground import rerank
    win = ["2026-07", "2026-08"]
    inner = {m: [800, 900, 1000, 1500, 2000, 1800] for m in win}
    outer = {m: [400, 600, 500, 3000, 2200, 1400] for m in win}
    f = rerank.edge_features(inner, outer, win, radar=False)
    assert f["e2_n"] == 2 and f["e_d_ndvi"] < -0.3 and f["e_d_bright"] < 0.1
    r = rerank.edge_features({m: [0.03, 0.006] for m in win}, {m: [0.08, 0.012] for m in win}, win, radar=True)
    assert r["e1_n"] == 2 and r["e_d_vv"] < -4
    sh = rerank.add_sharpness({"e_d_vv": -3.0, "s1_d_vv": -3.4, "e_d_bright": 0.02, "d_bright": 0.04})
    assert 0.8 < sh["e_sharp_vv"] < 0.95 and sh["e_sharp_bright"] == 0.5
    fc = rerank.edge_geometries([("1", sq(13.0, 52.0, 200)), ("2", sq(13.004, 52.0, 200))])
    parts = [shape(x["geometry"]) for x in fc["features"]]
    assert len(parts) == 4 and [x["properties"]["teil"] for x in fc["features"]] == ["innen", "aussen", "innen", "aussen"]
    assert not parts[1].intersects(sq(13.004, 52.0, 199)) and not parts[1].intersects(parts[3].buffer(-1e-7))
    assert np.isnan(rerank._matrix([{}], ["e_d_vv"])[0, 0])


def test_wms_bbox_axis_order_north_first():
    """WMS 1.3.0 follows the EPSG axis order: EPSG:2180 (Poland) is northing/easting – swapped requests showed farmland far away"""
    from pvmapper import sources
    assert sources._north_first("EPSG:2180") and sources._north_first("EPSG:4326") and sources._north_first("EPSG:3035")
    assert not sources._north_first("EPSG:25832") and not sources._north_first("EPSG:3857") and not sources._north_first("EPSG:2154")
    seen = {}
    s = sources.Source(id="t", name="t", type="wms", url="http://x", layers="L", crs="EPSG:2180", native_resolution_m=0.25)
    s._get = lambda url, params: seen.update(params) or (_ for _ in ()).throw(RuntimeError("stop"))
    try:
        s._wms_request(350000, 500000, 350100, 500100, 10, 10)
    except RuntimeError:
        pass
    assert seen["BBOX"] == "500000,350000,500100,350100"


def test_history_s1_change_point_and_series():
    from pvmapper.ground import history_s1 as h1
    ms = [f"{y}-{m:02d}" for y in range(2019, 2024) for m in range(1, 13)]
    ser = {m: ((0.2 if m < "2021-05" else -3.2), -0.5) for m in ms}
    cp = h1.change_point(ser)
    assert cp["status"] == "gebaut" and cp["bau"] == "2021-05" and cp["sprung"] < -3
    assert h1.change_point({m: (0.1, 0.0) for m in ms})["status"] == "keine_aenderung"
    assert h1.change_point({m: (-3.0, -1.0) for m in ms})["status"] == "vor"
    assert h1.change_point({m: (0.0, 0.0) for m in ms[:6]})["status"] == "zu_wenig_daten"
    s = h1.series({"2020-01": [0.05, 0.01]}, {"2020-01": [0.1, 0.02]})
    assert abs(s["2020-01"][0] + 3.01) < 0.02


def test_fine_decide_satellite_route():
    from pvmapper.ground import fine
    # built after the newest orthophoto, sure score → confirmed by satellite
    d = fine.decide("2025-06", 0.02, 0.5, "2026-02", "gebaut", "2026-09-01", None, 0.97, sat_confirm=0.95)
    assert d["empfehlung"] == "bestaetigen" and d["grund"].startswith("Satellit")
    assert fine.decide("2025-06", 0.02, 0.5, "2026-02", "gebaut", "2026-09-01", None, 0.97)["empfehlung"] != "bestaetigen"  # off
    # no build month, old photo without PV and S2 'no change', but a sure score → hand check instead of rejection
    assert fine.decide("2025-06", 0.02, 0.5, None, "keine_aenderung", "2026-09-01", None, 0.97)["empfehlung"] == "pruefen"
    assert fine.decide("2025-06", 0.02, 0.5, None, "keine_aenderung", "2026-09-01", None, 0.50)["empfehlung"] == "verwerfen"
    # a photo inside the scan window without PV still rejects
    assert fine.decide("2026-08", 0.02, 0.5, None, None, "2026-09-01", None, 0.97)["empfehlung"] == "verwerfen"


def test_fine_blind_sample(con):
    from pvmapper.ground import fine
    rows = []
    for i in range(6):
        g = "PV auf dem Luftbild 2025-06" if i < 4 else "Satellit: Bau 2026-02 nach dem Luftbild 2025-06, Nachprüf-Modell 0.97"
        rows.append(_row(f"ff-pl-s2-t{i}", herkunft="suche", geom_zaun=sq(17 + i * 0.01, 52, 100),
                         quellen={"feinpruefung": {"empfehlung": "bestaetigen", "grund": g}}))
    store.upsert(con, rows)
    rep = fine.make_sample(con, "t", "TEST-probe", 3, 5, "1")
    assert rep == {"name": "TEST-probe", "luftbild": 3, "satellit": 2}
    nrs = sorted(r[0] for r in con.execute("SELECT (quellen->'stichprobe'->>'nr')::int FROM freiflaeche WHERE quellen ? 'stichprobe'"))
    assert nrs == [1, 2, 3, 4, 5]
    fid = con.execute("SELECT id FROM freiflaeche WHERE quellen->'stichprobe'->>'weg' = 'satellit' LIMIT 1").fetchone()[0]
    con.execute("UPDATE freiflaeche SET pruefstatus = 'verworfen', verwurf_grund = 'manuell:acker' WHERE id = %s", [fid])
    res = fine.sample_result(con, "TEST-probe")
    assert res["satellit"] == {"richtig": 0, "falsch": 1, "offen": 1} and res["luftbild"]["offen"] == 3
    assert fine.make_sample(con, "t", "TEST-probe", 1, 0, "2")["luftbild"] == 1          # a new draw replaces the old one
    assert con.execute("SELECT count(*) FROM freiflaeche WHERE quellen ? 'stichprobe'").fetchone()[0] == 1


def test_web_ground_chip_outline(tmp_path, monkeypatch):
    import numpy as np
    from fastapi.testclient import TestClient
    from pvmapper.ground import fine
    from pvmapper.web import app as webapp
    d = str(tmp_path / "fine")
    monkeypatch.setattr(fine, "chip_dir", lambda cfg: (os.makedirs(d + "/chips", exist_ok=True), d)[1])
    img = np.full((64, 64, 3), 120, np.uint8)
    mask = np.zeros((64, 64), np.uint8); mask[16:48, 16:48] = 255
    os.makedirs(d + "/chips", exist_ok=True)
    fine.save_chip(d, "ff-pl-s2-TEST-1", img, mask)
    monkeypatch.setenv("PVMAPPER_NO_SCHEDULER", "1")
    p = tmp_path / "pvmapper.yml"
    p.write_text(f"jobs_dir: {tmp_path}/jobs\n")
    c = TestClient(webapp.create_app(str(p)))
    r = c.get("/api/ground/chip/ff-pl-s2-TEST-1.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert c.get("/api/ground/chip/ff-pl-s2-TEST-2.jpg").status_code == 404
    assert c.get("/api/ground/chip/..%2Fx.jpg").status_code in (400, 404)



def test_osm_link_and_labels(con, tmp_path):
    """a search find mapped in OSM later: confirmed, counted once (with the find), start_date as build month; OSM plants as PL labels"""
    from pvmapper.ground import fine, history, osm_link, rerank
    rerank.schema(con)
    store.upsert(con, [_row("ff-pl-s2-202609-1", herkunft="suche", region="t", geom_zaun=sq(17.0, 52.0, 200), quellen={},
                            kwp_min=1000, kwp_max=1200, first_seen="2026-09-01"),
                       _row("ff-pl-osm-w9", region="t", geom_zaun=sq(17.0, 52.0, 190),
                            quellen={"osm": ["w9"], "osm_name": "TEST Farma", "osm_start_date": "2025-11"}, kwp_min=900, kwp_max=1100),
                       _row("ff-pl-osm-w10", region="t", geom_zaun=sq(17.2, 52.0, 200), quellen={"osm": ["w10"]})])
    assert osm_link.link(con, "t") == {"suchfunde_in_osm": 1, "osm_mit_suchfund": 1}
    q = con.execute("SELECT quellen FROM freiflaeche WHERE id = 'ff-pl-s2-202609-1'").fetchone()[0]
    assert q["osm_spaeter"] == {"id": "ff-pl-osm-w9", "name": "TEST Farma", "start_date": "2025-11"}
    z = history.zubau(con, region="t")
    assert sum(e["n"] for e in z["reihe"]) == 1 and z["reihe"][0]["quartal"] == "2025-Q4"     # once, OSM start_date
    # the quarterly retrospective wins over OSM and first_seen; "before 2020" goes to its own bucket
    con.execute("INSERT INTO ground_history_q (fid, bau_quartal, vor_2020) VALUES ('ff-pl-s2-202609-1', '2024-04', false)")
    assert history.zubau(con, region="t")["reihe"][0]["quartal"] == "2024-Q2"
    con.execute("UPDATE ground_history_q SET inbetrieb_quartal = '2024-07' WHERE fid = 'ff-pl-s2-202609-1'")
    assert history.zubau(con, region="t")["reihe"][0]["quartal"] == "2024-Q3"       # the curve uses commissioning
    con.execute("UPDATE ground_history_q SET bau_quartal = NULL, inbetrieb_quartal = NULL, vor_2020 = true WHERE fid = 'ff-pl-s2-202609-1'")
    z = history.zubau(con, region="t")
    assert z["reihe"] == [] and z["ohne_quartal"]["vor_2020"] == 1
    con.execute("DELETE FROM ground_history_q WHERE fid = 'ff-pl-s2-202609-1'")
    d = fine.decide("2025-06", 0.02, 0.5, None, None, "2026-09-01", osm=q["osm_spaeter"])
    assert d["empfehlung"] == "bestaetigen" and "OpenStreetMap" in d["grund"]
    assert fine.decide("2026-08", 0.02, 0.5, None, None, "2026-09-01", osm=q["osm_spaeter"])["empfehlung"] == "pruefen"
    # labels for a region without register: OSM plants are positives
    cfg = {"ground_dir": str(tmp_path), "ground_regions": {"t": {"cc": "PL", "name": "T"}}, "ground_scan_months": 3}
    from shapely.geometry import MultiPolygon
    for i, g in enumerate([sq(17.2, 52.0, 200), sq(17.4, 52.0, 200)]):
        con.execute("INSERT INTO ground_scan_poly (region, month, idx, geom, area_m2, split) VALUES ('t', '2026-09', %s, "
                    "ST_Multi(ST_SetSRID(ST_GeomFromWKB(decode(%s,'hex')),4326)), 40000, 'train')", [i, MultiPolygon([g]).wkb_hex])
    assert rerank.labels(con, cfg, "t", "2026-09") == {"osm:1": 1, "ohne:": 1}


def test_openeo_budget(tmp_path):
    from pvmapper.ground import budget
    cfg = {"ground_dir": str(tmp_path), "ground_openeo_budget": 100}
    budget.add(cfg, 60)
    budget.add(cfg, None)
    assert budget.used(cfg) == 60
    budget.guard(None, cfg, 30)
    with pytest.raises(budget.BudgetExceeded):
        budget.guard(None, cfg, 50)

    class BJ:
        def describe(self):
            return {"costs": 25}
    assert budget.book(cfg, BJ()) == 25 and budget.used(cfg) == 85


# -- local coarse search (ground/local_s2.py) --------------------------------------------------------------------------

import numpy as np  # noqa: E402
from pvmapper.ground import local_s2  # noqa: E402


def test_local_helpers():
    a = np.array([np.nan, 1, np.nan, np.nan, 4, np.nan], np.float32)[:, None]
    r = local_s2.interp_nan(a).ravel()
    assert np.isnan(r[0]) and np.isnan(r[-1]) and list(r[1:5]) == [1, 2, 3, 4]
    lab = np.zeros((10, 10), np.uint8)
    lab[2:6, 2:6] = 1
    lab[8, 8] = 1                                                         # single pixel: removed by the opening
    o = local_s2.opening(lab)
    assert o[2:6, 2:6].all() and o.sum() == 16
    it = lambda i, d="2026-08-01T10:00:00Z": {"id": i, "properties": {"datetime": d}}   # noqa: E731
    got = local_s2.dedup([it("S2B_33UXU_20180607_0_L2A"), it("S2B_33UXU_20180607_1_L2A"), it("S2A_33UXT_20180607_0_L2A")])
    assert sorted(x["id"] for x in got) == ["S2A_33UXT_20180607_0_L2A", "S2B_33UXU_20180607_1_L2A"]
    assert local_s2.offset_dn({"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}) == pytest.approx(-1000)
    assert local_s2.offset_dn({"raster:bands": [{"scale": 0.0001, "offset": 0}]}) == 0
    a = {"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
    assert local_s2.shift_of(np.full(500, 534, np.uint16), a) == 0                         # harmonised data
    assert local_s2.shift_of(np.full(500, 1534, np.uint16), a) == pytest.approx(-1000)     # offset still in the data
    g = local_s2.grid([17.64, 52.36, 17.96, 52.56])
    assert g["crs"].to_epsg() == 32633 and g["transform"].a == 10 and 2200 < g["width"] < 2400
    assert local_s2.weeks_of("2026-07-01", "2026-10-01")[0].isoformat() == "2026-06-29"
    bad = local_s2.scl_bad(np.full((200, 200), 4, np.uint8))
    assert not bad.any()
    s = np.full((200, 200), 4, np.uint8)
    s[100, 100] = 9                                                       # one cloud pixel masks a 77-px disc
    assert local_s2.scl_bad(s)[100, 130] and not local_s2.scl_bad(s)[100, 150]


def test_local_scan_tile(tmp_path, monkeypatch):
    """the whole tile pipeline with fake imagery: a PV-like block is found, the GeoTIFF reads like an openEO tile"""
    bbox = [17.70, 52.40, 17.72, 52.41]
    items = [{"id": f"S2A_33UXU_202608{d:02d}_0_L2A", "properties": {"datetime": f"2026-08-{d:02d}T10:00:00Z"},
              "assets": {k: {"href": f"{k}|{d}", "raster:bands": [{"scale": 1e-4, "offset": -0.1}]}
                         for k in local_s2.BANDS + ["scl"]}} for d in (3, 10, 17)]
    monkeypatch.setattr(local_s2, "search", lambda *a, **k: items)

    def fake_read(href, g, tries=4, **kw):
        name, day = href.split("|")
        h, w = g["height"], g["width"]
        if name == "scl":
            return np.full((h, w), 4, np.uint8)
        v = np.full((h, w), 500, np.uint16)
        v[20:60, 30:90] = 3000 if name == "nir" else 2500                  # the "plant"
        return v
    monkeypatch.setattr(local_s2, "read_retry", fake_read)
    seen = {}

    def fake_predict(med, path, threads=0):
        seen["med"] = med
        return (med[6] > 2500).astype(np.uint8)                            # nir 3000
    monkeypatch.setattr(local_s2, "predict", fake_predict)
    monkeypatch.setattr(local_s2, "model_path", lambda cfg: "x.onnx")
    monkeypatch.setattr(local_s2, "worldcover", lambda g, b: np.full((g["height"], g["width"]), 40, np.float32))
    out = str(tmp_path / "t.tif")
    r = local_s2.scan_tile(bbox, "2026-07-01", "2026-10-01", out, {"ground_local_threads": 4})
    assert r["szenen_genutzt"] == 3 and r["pv_px"] == 40 * 60
    assert seen["med"][0, 0, 0] == pytest.approx(500)                     # already harmonised: offset not applied
    arr, aff, crs = coarse.read_geotiff(out)
    assert arr.shape[0] == 2 and crs == "EPSG:32633" and aff[1] == 10
    assert np.nansum(arr[0]) == 2400 and np.nanmax(arr[1]) == 40
    polys = coarse.polygons(np.nan_to_num(arr[0]), aff, crs)
    assert len(polys) == 1


def test_scan_uses_local_engine(tmp_path, monkeypatch):
    from pvmapper.jobs import Job, runner
    calls = []

    def fake_local(job, cfg, todo, start, end, d, state, save_state):
        calls.append((len(todo), d))
    monkeypatch.setattr(local_s2, "run_tiles", fake_local)
    monkeypatch.setattr(coarse, "connect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no openEO")))
    cfg = {**CFG, "ground_scan_engine": "lokal", "jobs_dir": str(tmp_path)}
    base = tmp_path / "_ground" / "pl-wielkopolskie"
    base.mkdir(parents=True)
    (base / "region.poly").write_text("r\n1\n  16.9 52.0\n  16.9 52.1\n  17.1 52.1\n  17.1 52.0\nEND\nEND\n")
    job = Job(str(tmp_path), "ground_scan", {"region": "pl-wielkopolskie", "month": "2026-09", "max_tiles": 1, "compare_engine": True})
    runner("ground_scan")(job, cfg)
    assert calls and calls[0][1].endswith(os.path.join("2026-09", "lokal")) and any("lokal auf dem PC" in ln for ln in job.log_lines)


def test_history_local_group_series(monkeypatch):
    """local history: per month the median of the clearest scenes, averaged over fence and ring, in openEO's JSON format"""
    from pvmapper.ground import history_local as hl
    fence = sq(17.70, 52.40, 200)
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": fence.__geo_interface__},
        {"type": "Feature", "properties": {}, "geometry": fence.buffer(0.002).difference(fence.buffer(0.0005)).__geo_interface__}]}
    items = [{"id": f"S2A_33UXU_2020{m:02d}{d:02d}_0_L2A", "properties": {"datetime": f"2020-{m:02d}-{d:02d}T10:00:00Z", "eo:cloud_cover": c},
              "assets": {k: {"href": f"{k}|{m}|{d}"} for k in hl.BANDS + ["scl"]}}
             for m, d, c in ((5, 1, 10), (5, 11, 50), (5, 21, 5), (6, 3, 20))]
    monkeypatch.setattr(hl.local_s2, "search", lambda *a, **k: items)
    seen = []

    def fake_read(href, g, tries=4, **kw):
        name, m, d = href.split("|")
        seen.append((name, m, d))
        h, w = g["height"], g["width"]
        if name == "scl":
            return np.full((h, w), 4, np.uint8)
        return np.full((h, w), 100 * int(m) + int(d), np.uint16)
    monkeypatch.setattr(hl.local_s2, "read_retry", fake_read)
    js = json.loads(hl.group_series(fc, "2020-01-01", "2021-01-01", {"ground_history_local_per_month": 2, "ground_local_threads": 2}))
    assert sorted(js) == ["2020-05-01T00:00:00Z", "2020-06-01T00:00:00Z"]
    assert ("red", "5", "11") not in seen                               # the cloudiest scene of May is not read
    assert js["2020-05-01T00:00:00Z"][0][0] == pytest.approx((501 + 521) / 2) and len(js["2020-05-01T00:00:00Z"]) == 2
    from pvmapper.ground import history as gh
    data = gh.parse_result(json.dumps(js), 2)
    assert data[0]["2020-06"] == [603.0] * 6


# -- own coarse-search model with Sentinel-1 (ground/coarse_model.py) ---------------------------------------------------

def test_coarse_model_labels_and_sample(con):
    from pvmapper.ground import coarse_model as cm, grw
    store.upsert(con, [_row("ff-pl-osm-w1", geom_zaun=sq(17.700, 52.400, 200)),
                       _row("ff-pl-s-1", geom_zaun=sq(17.710, 52.400, 100), herkunft="suche", pruefstatus="verworfen",
                            verwurf_grund="manuell:gewaechshaus", quellen={})])
    grw.schema(con)
    con.execute("INSERT INTO ground_grw (region, fid, version, geom, jahr, quartal) VALUES ('t', 1, 'v', ST_Multi(ST_GeomFromText(%s, 4326)), 2027, 1)",
                [sq(17.705, 52.405, 100).wkt])                               # built after the window: not a label
    bbox = [17.69, 52.39, 17.72, 52.41]
    pos, neg = cm.label_geoms(con, bbox, "2026-07-01")
    assert len(pos) == 1 and len(neg) == 1
    g = local_s2.grid(bbox)
    lab = cm.label_raster(con, g, bbox, "2026-07-01")
    assert 300 < (lab == 1).sum() < 500 and (lab == 2).sum() > 50 and (lab == 3).sum() > (lab == 1).sum()
    feat = np.random.default_rng(1).random((len(cm.FEATURES),) + lab.shape).astype(np.float32)
    X, y, kind = cm.sample(feat, lab, np.random.default_rng(0), n_rand=500)
    assert X.shape[1] == len(cm.FEATURES) and y.sum() == (lab == 1).sum() and (kind == 0).sum() == 500



def test_coarse_model_v3_labels_gate_and_active(con, tmp_path):
    """v3 labels: MaStR plant by the window's end = PV, recent ones kind 7, Polish register only = kind 6; the gate adopts only
    a measurably better model and the chain then uses it"""
    from pvmapper.ground import coarse_model as cm, history_q, grw
    grw.schema(con)
    store.upsert(con, [_row("ff-de-TEST-v1", geom_zaun=sq(13.700, 52.400, 200), herkunft="suche"),
                       _row("ff-de-TEST-v2", geom_zaun=sq(13.710, 52.400, 200), herkunft="suche"),
                       _row("ff-pl-TEST-v3", geom_zaun=sq(13.700, 52.405, 200), herkunft="suche", land="PL")])
    history_q.schema(con)
    con.execute("INSERT INTO ground_history_q (fid, bau_quartal, vor_2020, vorlaeufig) VALUES ('ff-de-TEST-v2', '2026-01', false, false)")
    greg.save(con, "mastr", "de-a", [{"unit_id": "M1", "name": "TEST", "brutto_kw": 5000, "lonlat": (13.701, 52.401), "geom_kind": "einheit",
                                       "start_date": "2021-03-01"},
                                      {"unit_id": "M2", "name": "TEST", "brutto_kw": 5000, "lonlat": (13.711, 52.401), "geom_kind": "einheit",
                                       "start_date": "2026-02-01"}])
    greg.save(con, "mioze", "pl-a", [{"unit_id": "P1", "name": "TEST", "netto_kw": 4000, "lonlat": (13.701, 52.406), "geom_kind": "ort"}])
    for src, u, fid in (("mastr", "M1", "ff-de-TEST-v1"), ("mastr", "M2", "ff-de-TEST-v2"), ("mioze", "P1", "ff-pl-TEST-v3")):
        con.execute("INSERT INTO ground_register_match (source, unit_id, fid, dist_m) VALUES (%s, %s, %s, 0)", [src, u, fid])
    bbox = [13.69, 52.39, 13.72, 52.41]
    pos, neg, soft, recent = cm.label_geoms_v3(con, bbox, "2026-07-01", "2026-09-30")
    assert len(pos) == 1 and len(recent) == 1 and len(soft) == 1 and not neg
    g = local_s2.grid(bbox)
    lab = cm.label_raster(con, g, bbox, "2026-07-01", end="2026-09-30", version="v3")
    assert (lab == 1).sum() > 300 and (lab == 7).sum() > 300 and (lab == 6).sum() > 300
    assert cm.label_raster(con, g, bbox, "2026-07-01")[lab == 6].max() != 1                   # v2 unchanged: register-only no label
    feat = np.random.default_rng(1).random((len(cm.FEATURES),) + lab.shape).astype(np.float32)
    X, y, kind = cm.sample(feat, lab, np.random.default_rng(0), n_rand=200)
    assert y[kind == 6].all() and y[kind == 7].all()
    old = {"anlagen": 100, "gefunden": 90, "fehlfunde": 20}
    assert cm.gate_decision({"anlagen": 100, "gefunden": 93, "fehlfunde": 20}, old)
    assert cm.gate_decision({"anlagen": 100, "gefunden": 90, "fehlfunde": 17}, old)
    assert not cm.gate_decision({"anlagen": 100, "gefunden": 93, "fehlfunde": 30}, old)
    assert not cm.gate_decision({"anlagen": 100, "gefunden": 90, "fehlfunde": 19}, old)
    cfg = {"jobs_dir": str(tmp_path), "ground_kette_model": "x.joblib"}
    assert cm.active_kette(cfg) == "x.joblib"
    d = cm.model_dir(cfg)
    open(os.path.join(d, "neu.joblib"), "w").close()
    json.dump({"kette": "neu.joblib"}, open(os.path.join(d, cm.KETTE_ACTIVE), "w"))
    assert cm.active_kette(cfg) == "neu.joblib"


def test_coarse_model_train_compare_and_scan(tmp_path, monkeypatch):
    from pvmapper.ground import coarse_model as cm
    rng = np.random.default_rng(0)
    n = 4000
    X = rng.normal(size=(n, len(cm.FEATURES))).astype(np.float32)
    y = (X[:, 6] + X[:, len(cm.S2_FEATURES)] > 1).astype(np.uint8)        # PV: NIR and VV together
    m = cm.train(X, y, np.where(y == 1, 1, 0).astype(np.uint8), np.arange(n) % 40)
    assert m["report"]["auc_val"] > 0.9 and m["report"]["auc_val_radar_only"] > 0.7 and 0.3 <= m["threshold"] <= 0.95
    pv = np.zeros((50, 50), bool)
    pv[5:15, 5:15] = True                                                 # finds the plant
    pv[30:40, 30:40] = True                                               # and a false alarm
    lab = np.zeros((50, 50), np.uint8)
    lab[6:14, 6:14] = 1
    lab[20:25, 20:35] = 1                                                 # a plant that is missed
    r = cm.compare(pv, lab, np.ones_like(pv), min_px=20)
    assert r["anlagen"] == 2 and r["gefunden"] == 1 and r["fehlfunde"] == 1 and r["fehlfunde_ha"] == 1.0
    # scan: own model replaces Eurac inside local_s2.scan_tile
    import joblib
    monkeypatch.setattr(cm, "model_dir", lambda cfg: str(tmp_path))
    joblib.dump(m, tmp_path / "grob-test.joblib")
    g = local_s2.grid([17.70, 52.40, 17.72, 52.41])
    f = np.zeros((len(cm.FEATURES), g["height"], g["width"]), np.float32)
    f[6, 20:60, 30:90] = 3
    f[len(cm.S2_FEATURES), 20:60, 30:90] = 3
    monkeypatch.setattr(cm, "stack", lambda *a, **k: (f, f[:10], {"s1_szenen": 5}))
    pv, info = cm.scan(g, None, "2026-07-01", "2026-10-01", f[:10], "grob-test.joblib", {})
    assert info["s1_szenen"] == 5 and np.nansum(pv) > 1500 and np.nansum(pv[:15]) == 0


def test_coarse_model_kinds_sweep_and_threshold(con, tmp_path):
    from pvmapper.ground import coarse_model as cm, grw
    grw.schema(con)
    store.upsert(con, [_row("ff-pl-osm-w1", geom_zaun=sq(17.700, 52.400, 200))])
    bbox = [17.69, 52.39, 17.72, 52.41]
    g = local_s2.grid(bbox)
    eu = np.zeros((g["height"], g["width"]), bool)
    eu[5:15, 5:15] = True                                                 # Eurac false alarm far from the plant
    wc = np.full(eu.shape, 10, np.float32)
    wc[100:110, 5:15] = 50                                                # built-up
    lab = cm.label_raster(con, g, bbox, "2026-07-01", eu, wc)
    assert (lab == 4).sum() == 100 and (lab == 5).sum() == 100 and (lab == 1).sum() > 300
    # sweep: a tile where p = 0.9 on the plant and 0.6 on the false alarm
    prob = np.zeros(eu.shape, np.float32)
    prob[lab == 1] = 0.9
    prob[eu] = 0.6
    cm.save_tile(str(tmp_path / "t.npz"), prob, eu, lab, np.ones_like(eu))
    tot = cm.sweep([str(tmp_path / "t.npz")], [0.5, 0.7, 0.95])
    assert tot["eurac"]["gefunden"] == 0 and tot["eurac"]["fehlfunde"] == 1
    assert tot["0.500"]["gefunden"] == 1 and tot["0.500"]["fehlfunde"] == 1
    assert tot["0.700"]["gefunden"] == 1 and tot["0.700"]["fehlfunde"] == 0 and tot["0.950"]["gefunden"] == 0
    assert cm.choose_threshold(tot) == 0.5                                 # lowest threshold at Eurac's false-alarm level


def test_earthpv_composite_scale(monkeypatch):
    """EarthPV composite: least-cloudy scenes, SCL 4–7, +1000 where Earth Search removed the offset, median"""
    from pvmapper.ground import earthpv as ep
    items = [{"id": f"S2A_33UXU_202608{d:02d}_1_L2A", "properties": {"datetime": f"2026-08-{d:02d}T10:00:00Z", "eo:cloud_cover": c,
                                                                     "earthsearch:boa_offset_applied": off},
              "assets": {k: {"href": f"{k}|{d}"} for k in local_s2.BANDS + ["scl"]}}
             for d, c, off in ((3, 5, True), (10, 50, True), (17, 1, False), (24, 59, True))]
    monkeypatch.setattr(ep.local_s2, "search", lambda *a, **k: items)

    def fake_read(href, g, tries=4, **kw):
        name, d = href.split("|")
        h, w = g["height"], g["width"]
        if name == "scl":
            return np.full((h, w), 9 if d == "10" else 4, np.uint8)        # 10 Aug cloudy
        return np.full((h, w), 500 if d != "17" else 1600, np.uint16)       # 17 Aug: offset still in the data
    monkeypatch.setattr(ep.local_s2, "read_retry", fake_read)
    g = local_s2.grid([17.70, 52.40, 17.72, 52.41])
    comp = ep.composite(g, None, "2026-07-01", "2026-10-01", {"ground_earthpv_items": 3})
    assert comp.dtype == np.uint16 and comp.shape[0] == 10
    assert int(comp[0, 0, 0]) == 1550                                     # median of 1500 (3 Aug) and 1600 (17 Aug)


def test_coarse_model_combos(tmp_path):
    from pvmapper.ground import coarse_model as cm
    lab = np.zeros((60, 60), np.uint8)
    lab[5:15, 5:15] = 1                                                   # plant A: only Eurac finds it
    lab[30:40, 30:40] = 1                                                 # plant B: only EarthPV finds it
    eu = np.zeros_like(lab, bool)
    eu[5:15, 5:15] = True
    eu[45:55, 5:15] = True                                                # Eurac false alarm
    pe = np.zeros(lab.shape, np.float32)
    pe[30:40, 30:40] = 0.9
    po = np.zeros(lab.shape, np.float32)
    po[5:15, 5:15] = 0.9
    ones = np.ones_like(eu)
    cm.save_tile(str(tmp_path / "own.npz"), po, eu, lab, ones)
    cm.save_tile(str(tmp_path / "epv.npz"), pe, eu, lab, ones)
    t = cm.combos({"k": str(tmp_path / "own.npz")}, {"k": str(tmp_path / "epv.npz")}, 0.5)
    assert t["eurac_oder_earthpv"]["gefunden"] == 2 and t["eurac_oder_earthpv"]["fehlfunde"] == 1
    assert t["eurac_und_earthpv"]["gefunden"] == 0 and t["eurac_und_earthpv"]["fehlfunde"] == 0
    assert t["zwei_von_drei"]["gefunden"] == 1 and t["zwei_von_drei"]["fehlfunde"] == 0     # A: Eurac + own


def test_chain_eval_vote_rows_and_summary(tmp_path):
    from pvmapper.ground import chain_eval as ce, coarse_model as cm
    g = local_s2.grid([17.70, 52.40, 17.72, 52.41])
    shp = (g["height"], g["width"])
    lab = np.zeros(shp, np.uint8)
    lab[10:30, 10:30] = 1                                                 # known plant, found by all three
    eu = np.zeros(shp, bool)
    eu[10:30, 10:30] = eu[60:75, 40:60] = True                            # plus a find away from any plant
    po = np.zeros(shp, np.float32)
    po[10:30, 10:30] = po[60:75, 40:60] = 0.95
    pe = np.zeros(shp, np.float32)
    pe[10:30, 10:30] = 0.9
    pe[90:100, 90:110] = 0.9                                              # EarthPV alone: no majority
    ones = np.ones(shp, bool)
    cm.save_tile(str(tmp_path / "o.npz"), po, eu, lab, ones)
    cm.save_tile(str(tmp_path / "e.npz"), pe, eu, lab, ones)
    v, lab2, valid, probs = ce.vote(str(tmp_path / "o.npz"), str(tmp_path / "e.npz"), 0.7)
    rows = ce.find_rows(v, lab2, valid, probs, g)
    assert sorted(r["bekannt"] for r in rows) == [False, True]
    fp = [r for r in rows if not r["bekannt"]][0]
    assert fp["px"] == 300 and fp["p_earthpv"] == 0 and fp["eurac_anteil"] == 1 and fp["geom"].geom_type == "Polygon"
    for r in rows:                                                        # the plant recurs, the false find does not
        r.update(register=False, gebaeude=False, zweitlauf=r["bekannt"])
    s = ce.summarize(rows)
    assert s["fehlfunde"] == {"funde": 1, "davon_register": 0, "ohne_register": 1, "davon_gebaeude": 0,
                              "davon_nur_einmal": 1, "bleiben": 0, "bleiben_ha": 0}
    assert s["bekannte_anlagen"]["bleiben"] == 1


def test_chain_eval_review_rows(con):
    from pvmapper.ground import chain_eval as ce
    rows = [{"geom": sq(13.40 + i * 0.01, 52.40, 120), "bekannt": i == 0, "register": i == 1, "gebaeude": False, "zweitlauf": True,
             "px": 144, "p_eigen": 0.8, "p_earthpv": 0.97, "eurac_anteil": 0.7, "kompakt": 0.8} for i in range(4)]
    rr = ce.review_rows(rows, "de-brandenburg", "2026-09", "TEST-kette")
    assert len(rr) == 2 and {r["quellen"]["stichprobe"]["nr"] for r in rr} == {1, 2}
    store.upsert(con, rr)
    n = con.execute("SELECT count(*) FROM freiflaeche WHERE quellen->'stichprobe'->>'name' = 'TEST-kette' AND pruefstatus = 'kandidat'").fetchone()[0]
    assert n == 2


def test_chain_eval_phenology(monkeypatch):
    """NDVI amplitude: a field swings, a PV plant stays flat; fence and ring separately"""
    from pvmapper.ground import chain_eval as ce, history_local as hl
    rows = [{"geom": sq(13.40, 52.40, 150)}, {"geom": sq(13.42, 52.40, 150)}]

    def fake(fc, start, end, cfg, cancel=None):
        out = {}
        for m in range(1, 13):
            field = [500, 600, 400, 400 + 300 * (m in (5, 6, 7)) * 8, 1500, 900]     # nir high in summer only
            pv = [600, 600, 600, 900, 1500, 1000]
            row = []
            for f in fc["features"][::2]:                                  # fence, ring alternate; the field lies west
                from shapely.geometry import shape
                row += [field if shape(f["geometry"]).centroid.x < 13.41 else pv, pv]
            out[f"2026-{m:02d}-01T00:00:00Z"] = row
        return json.dumps(out)
    monkeypatch.setattr(hl, "group_series", fake)
    ce.phenology(rows, "2025-10-01", "2026-10-01", {})
    assert rows[0]["ndvi_amp_zaun"] > 0.4 and rows[1]["ndvi_amp_zaun"] < 0.05 and rows[0]["ndvi_monate"] == 12


def test_chain_eval_reopen_and_s2chip(con, monkeypatch):
    from pvmapper.ground import chain_eval as ce, s2chip
    import datetime as dt
    rows = [_row(f"ff-de-kette-t{i}", geom_zaun=sq(13.40 + i * 0.01, 52.40, 120), herkunft="suche", pruefstatus="verworfen",
                 verwurf_grund=g, quellen={"stichprobe": {"name": "TEST-alt", "nr": i, "weg": "kette"}})
            for i, g in enumerate(("manuell:acker", "manuell:dach", "manuell:brache"))]
    store.upsert(con, rows)
    ids = ce.reopen(con, "TEST-alt", "TEST-neu")
    assert sorted(ids) == ["ff-de-kette-t0", "ff-de-kette-t2"]
    st = con.execute("SELECT pruefstatus, quellen->'erstpruefung'->>'grund', quellen->'stichprobe'->>'name' FROM freiflaeche "
                     "WHERE id = 'ff-de-kette-t0'").fetchone()
    assert st == ("kandidat", "manuell:acker", "TEST-neu")
    assert s2chip.window("alt", dt.date(2026, 12, 18))[:2] == ("2023-06-01", "2023-10-01")
    items = [{"id": "S2A_33UUU_20261001_0_L2A", "properties": {"datetime": "2026-10-01T10:00:00Z", "eo:cloud_cover": 2},
              "assets": {k: {"href": k} for k in ("red", "green", "blue", "scl")}}]
    monkeypatch.setattr(s2chip.local_s2, "search", lambda *a, **k: items)
    monkeypatch.setattr(s2chip.local_s2, "read_retry",
                        lambda h, g, **k: np.full((g["height"], g["width"]), 4 if h == "scl" else 800, np.uint16))
    data, date = s2chip.render(sq(13.40, 52.40, 120), "neu", today=dt.date(2026, 12, 18))
    assert data[:2] == bytes([0xFF, 0xD8]) and date == "2026-10-01"


def test_two_of_three(monkeypatch):
    from pvmapper.ground import coarse_model, earthpv
    g = local_s2.grid([17.70, 52.40, 17.72, 52.41])
    shp = (g["height"], g["width"])
    blk = lambda r, c: np.pad(np.ones((20, 20)), ((r, shp[0] - r - 20), (c, shp[1] - c - 20)))   # noqa: E731
    monkeypatch.setattr(local_s2, "eurac", lambda med, cfg: blk(10, 10) + blk(60, 10))           # A and B
    monkeypatch.setattr(coarse_model, "load", lambda n, cfg: {"threshold": 0.7})
    monkeypatch.setattr(coarse_model, "stack", lambda *a, **k: (None, None, {"s1_szenen": 3}))
    monkeypatch.setattr(coarse_model, "predict_proba", lambda m, f: blk(10, 10) * 0.9)          # A
    monkeypatch.setattr(earthpv, "composite", lambda *a, **k: None)
    monkeypatch.setattr(earthpv, "predict", lambda c, cfg: blk(60, 10) * 0.9 + blk(10, 60) * 0.9)  # B and C
    pv, info = local_s2.two_of_three(g, None, "2026-07-01", "2026-10-01", None, {})
    assert pv[15, 15] == 1 and pv[65, 15] == 1 and pv[15, 65] == 0                             # C: EarthPV alone
    assert info["s1_szenen"] == 3 and info["eurac_px"] == 800


def test_history_q_features_dating_and_training():
    from pvmapper.ground import history_q as hq
    import datetime as dt
    qs = hq.quarters(2020, dt.date(2022, 1, 15))
    assert qs[0] == "2020-01" and qs[-1] == "2021-10" and hq.qlabel("2021-10") == "2021-Q4"
    field, pv, ring = [500, 600, 400, 2500, 1800, 1000], [700, 650, 600, 1200, 1500, 1300], [500, 600, 400, 2500, 1800, 1000]
    z = {q: (field if q < "2021-01" else pv) for q in qs}
    r = {q: ring for q in qs}
    F = hq.series_features(z, r, qs)
    assert F.shape == (8, len(hq.FEATURES)) and F[0, 2] == 0 and F[5, 2] < -0.2 and F[5, 9] < -0.3
    p = np.array([0.1, 0.2, 0.1, 0.3, 0.9, 0.8, 0.95, 0.9])
    assert hq.date_from_probs(p, qs) == ("2021-01", False)
    assert hq.date_from_probs(np.full(8, 0.9), qs) == (None, True)
    series = {f"a{i}": (z, r) for i in range(20)}
    series.update({f"b{i}": ({q: field for q in qs}, r) for i in range(20)})
    lab = {f"a{i}": "2021-01" for i in range(20)}
    X, y, g = hq.training_rows(series, lab, qs)
    assert len(X) == 20 * 7 and y.sum() == 20 * 4                       # the quarter before the build quarter left out
    res = hq.crossval(series, lab, qs)
    s = hq.error_summary(res, qs)
    assert s["anlagen"] == 20 and s["exakt"] == 20
    # end of the series: a high run shorter than `hold` dates provisionally; the lead-in year 2019 counts as before 2020
    q19 = hq.quarters(2019, dt.date(2022, 1, 15))
    pe = np.array([0.1] * 11 + [0.9])
    assert hq.date_from_probs(pe, q19) == ("2021-10", False) and hq.provisional(pe, "2021-10", q19)
    assert hq.date_from_probs(pe, q19, tail=False) == (None, False)
    assert not hq.provisional(np.array([0.1] * 10 + [0.9, 0.9]), "2021-07", q19)
    assert hq.before_report("2019-07", False) == (None, True) and hq.before_report("2020-04", False) == ("2020-04", False)
    old = {"o": ({q: pv for q in q19}, {q: ring for q in q19})}
    X, y, _ = hq.training_rows(old, {"o": "2015-01"}, q19)              # built before the series: positive throughout
    assert len(X) == 12 and y.all()


def test_pc_items_and_shared_earthpv_composite(monkeypatch):
    raw = {"id": "S2A_MSIL2A_20260814T100041_R122_T33UXU_20260814T151116",
           "properties": {"datetime": "2026-08-14T10:00:41Z", "eo:cloud_cover": 1, "s2:processing_baseline": "05.12"},
           "assets": {v: {"href": f"https://sentinel2l2a01.blob.core.windows.net/x/{v}.tif"} for v in local_s2.PC_BANDS.values()}}
    older = dict(raw, id="S2A_MSIL2A_20260814T100041_R122_T33UXU_20260814T120000")
    it = local_s2.pc_item(raw)
    assert it["assets"]["nir08"]["href"].endswith("B8A.tif") and local_s2.offset_dn(it["assets"]["blue"]) == pytest.approx(-1000)
    assert [i["id"] for i in local_s2.dedup([local_s2.pc_item(older), it])] == [raw["id"]]
    # s2_median keeps the clearest scenes for EarthPV: +1000 offset back on the harmonised value
    items = [{"id": f"S{d}", "properties": {"datetime": f"2026-08-{d:02d}T10:00:00Z", "eo:cloud_cover": 5},
              "assets": {k: {"href": f"{k}|{d}", "raster:bands": [{"scale": 1e-4, "offset": -0.1}]} for k in local_s2.BANDS + ["scl"]}}
             for d in (3, 10, 17)]
    monkeypatch.setattr(local_s2, "search", lambda *a, **k: items)
    monkeypatch.setattr(local_s2, "read_retry", lambda h, g, **k: np.full((g["height"], g["width"]), 4 if h.startswith("scl") else 1500, np.uint16))
    g = local_s2.grid([17.70, 52.40, 17.72, 52.41])
    med, info = local_s2.s2_median(g, None, "2026-07-01", "2026-10-01", {"ground_local_threads": 4}, keep_epv=12)
    assert med[0, 0, 0] == pytest.approx(500) and int(info["earthpv_komposit"][0, 0, 0]) == 1500


def test_local_run_tiles_prefetches_next_tile(tmp_path, monkeypatch):
    import threading
    events, lock = [], threading.Lock()

    def prep(bbox, start, end, cfg, cancel=None):
        with lock:
            events.append(("lesen", bbox[0]))
        if bbox[0] == 2:
            raise OSError("TEST read failed")
        return ("g", bbox[0], {"sekunden": {"lesen": 1, "median": 1}})

    def fin(bbox, start, end, out, cfg, p, cancel=None):
        __import__("time").sleep(0.05)                     # the next tile's read starts meanwhile
        with lock:
            events.append(("modell", bbox[0]))
        open(out, "w").close()
        p[2]["sekunden"]["modell"] = 1
        return dict(p[2], szenen=1, szenen_genutzt=1, pv_px=0)

    monkeypatch.setattr(local_s2, "prepare_tile", prep)
    monkeypatch.setattr(local_s2, "finish_tile", fin)
    monkeypatch.setattr(local_s2, "mem_gb", lambda: (5.0, 40.0))

    class J:
        _cancel = threading.Event()
        def check_cancel(self): pass
        def log(self, m): pass
        def step(self, **k): pass
    todo = [{"id": f"T{i}", "bbox": [i, 0, 1, 1]} for i in range(4)]
    state = {}
    local_s2.run_tiles(J(), {}, todo, "a", "b", str(tmp_path), state, lambda: None)
    assert state["done"] == ["T0", "T1", "T3"] and state["failed"] == ["T2"]
    assert events.index(("lesen", 1)) < events.index(("modell", 0))   # tile 1 read while tile 0 computes


def test_local_run_tiles_no_prefetch_when_memory_short(tmp_path, monkeypatch):
    """too little free memory: the next tile is read after the current one (OOM loops, 21.12.2026)"""
    import threading
    events = []
    monkeypatch.setattr(local_s2, "prepare_tile", lambda bbox, *a, **k: events.append(("lesen", bbox[0])) or
                        ("g", bbox[0], {"sekunden": {"lesen": 1, "median": 1}}))

    def fin(bbox, start, end, out, cfg, p, cancel=None):
        events.append(("modell", bbox[0]))
        open(out, "w").close()
        p[2]["sekunden"]["modell"] = 1
        return dict(p[2], szenen=1, szenen_genutzt=1, pv_px=0)
    monkeypatch.setattr(local_s2, "finish_tile", fin)
    monkeypatch.setattr(local_s2, "mem_gb", lambda: (25.0, 4.0))
    logs = []

    class J:
        _cancel = threading.Event()
        def check_cancel(self): pass
        def log(self, m): logs.append(m)
        def step(self, **k): pass
    state = {}
    local_s2.run_tiles(J(), {}, [{"id": f"T{i}", "bbox": [i, 0, 1, 1]} for i in range(3)], "a", "b", str(tmp_path), state, lambda: None)
    assert state["done"] == ["T0", "T1", "T2"]
    assert events == [("lesen", 0), ("modell", 0), ("lesen", 1), ("modell", 1), ("lesen", 2), ("modell", 2)]
    assert any("nur 4 GB frei" in m for m in logs) and state["lokal"]["T0"]["speicher_gb"] == 25.0


def test_lane_survives_deleted_cancelled_job(tmp_path):
    import shutil
    import time as _t
    pytest.importorskip("torch")
    from pvmapper.web import app as webapp
    from pvmapper.jobs import Job
    mgr = webapp.JobManager(lambda: {"jobs_dir": str(tmp_path)})
    gone = Job(str(tmp_path), "ground_grw", {})
    gone.cancel()
    gone.status = "cancelled"
    shutil.rmtree(gone.dir)
    mgr.q_cpu.put(gone)
    ran = []
    nxt = Job(str(tmp_path), "ground_grw", {})
    webapp.runner_orig = webapp.runner
    try:
        webapp.runner = lambda kind: (lambda j, c: ran.append(j.id))
        mgr.submit(nxt)
        for _ in range(50):
            if ran:
                break
            _t.sleep(0.05)
    finally:
        webapp.runner = webapp.runner_orig
    assert ran == [nxt.id]


def test_history_q_lag_to_commissioning():
    from pvmapper.ground import history_q as hq
    import datetime as dt
    qs = hq.quarters(2019, dt.date(2024, 1, 15))
    assert hq.qshift("2025-10", 1) == "2026-01" and hq.qshift("2026-01", -1) == "2025-10"
    res = {"a": {"wahr": "2022-01", "geschaetzt": "2021-10", "vor_2020": False},
           "b": {"wahr": "2023-04", "geschaetzt": "2023-01", "vor_2020": False},
           "c": {"wahr": "2021-07", "geschaetzt": "2021-07", "vor_2020": False}}
    assert hq.lag(res, qs) == 1
    assert hq.error_summary(res, qs)["exakt"] == 1 and hq.error_summary(res, qs, 1)["exakt"] == 2


def test_run_groups_keeps_unchanged_groups(tmp_path, monkeypatch):
    from pvmapper.ground import history_local as hl
    calls = []
    monkeypatch.setattr(hl, "group_series", lambda fc, *a, **k: (calls.append(fc), "{}")[1])
    import pvmapper.ground.rerank as rr
    monkeypatch.setattr(rr, "geometries", lambda grp: [f for f, _ in grp])

    class J:
        def check_cancel(self): pass
        def log(self, m): pass
        def step(self, **k): pass
    g1, g2, g3 = [("a", None)], [("b", None)], [("c", None)]
    hl.run_groups(J(), {}, [g1, g2], str(tmp_path), "2019-01-01", "2026-10-01", "quartal", 4)
    assert len(calls) == 2
    hl.run_groups(J(), {}, [g3, g2, g1], str(tmp_path), "2019-01-01", "2026-10-01", "quartal", 4)
    assert calls[2:] == [["c"]]                                   # a and b kept, only c read
    hl.run_groups(J(), {}, [g1], str(tmp_path), "2018-01-01", "2026-10-01", "quartal", 4)
    assert calls[3:] == [["a"]]                                   # another start: afresh


def test_dedupe_overlapping_areas(con):
    g = sq(13.0, 52.3, 200)
    store.upsert(con, [_row("ff-de-osm-w9", land="DE", region="bb", herkunft="bestand_osm", geom_zaun=sq(13.0, 52.3, 300)),
                       _row("ff-de-kette-1", land="DE", region="bb", herkunft="suche", geom_zaun=g),
                       _row("ff-de-s2-1", land="DE", region="bb", herkunft="suche", geom_zaun=sq(13.0003, 52.3, 200)),
                       _row("ff-de-s2-2", land="DE", region="bb", herkunft="suche", geom_zaun=sq(13.2, 52.3, 200))])
    store.review(con, "ff-de-kette-1", "confirm")
    assert store.dedupe(con, "bb") == 2
    st = dict(con.execute("SELECT id, pruefstatus || coalesce(':' || verwurf_grund, '') FROM freiflaeche").fetchall())
    assert st["ff-de-osm-w9"] == "manuell_geprueft"                 # the fence stays and takes the hand confirmation
    assert st["ff-de-kette-1"] == "verworfen:doppelt:ff-de-osm-w9" and st["ff-de-s2-1"].startswith("verworfen:doppelt:")
    assert st["ff-de-s2-2"] == "kandidat"
    assert store.dedupe(con, "bb") == 0


def test_mastr_match_nearest_with_gap(con):
    a, b = sq(13.0, 52.3, 200), sq(13.0, 52.31, 200)        # two fences ~1.1 km apart
    store.upsert(con, [_row("ff-de-osm-wa", land="DE", region="bb", geom_zaun=a),
                       _row("ff-de-osm-wb", land="DE", region="bb", geom_zaun=b),
                       _row("ff-de-osm-wc", land="DE", region="bb", geom_zaun=sq(13.0045, 52.31, 200))])
    ca, cb = a.centroid, b.centroid
    units = [{"unit_id": "SEEnear", "brutto_kw": 1000, "lonlat": (ca.x + 0.0035, ca.y), "geom_kind": "einheit"},   # ~170 m east of a
             {"unit_id": "SEEmid", "brutto_kw": 1000, "lonlat": (cb.x + 0.00225, cb.y), "geom_kind": "einheit"}]   # between b and c
    greg.save(con, "mastr", "bb", units)
    greg.match_mastr(con, "bb")
    m = dict(con.execute("SELECT unit_id, fid FROM ground_register_match").fetchall())
    assert m == {"SEEnear": "ff-de-osm-wa"}                   # the unit between two fences stays unmatched


def test_history_q_radar_features_and_series(tmp_path, monkeypatch):
    from pvmapper.ground import history_q as hq, history_local as hl, local_s1
    import datetime as dt
    import json as _j
    qs = hq.quarters(2020, dt.date(2022, 1, 15))
    z = {q: [500, 600, 400, 2500, 1800, 1000] for q in qs[:2]}              # optical only in the first two quarters
    zs = {q: ([-12.0, -18.0] if q < "2021-01" else [-15.0, -21.0]) for q in qs}
    rs = {q: [-12.0, -18.0] for q in qs}
    F = hq.feats((z, z, zs, rs), qs)
    assert hq.has_data(F).all() and np.isnan(F[3, 0])                       # radar keeps the cloudy quarters
    assert F[0, hq.S1 + 1] == 0 and F[5, hq.S1 + 1] == pytest.approx(-3) and F[5, hq.S1 + 4] == pytest.approx(-3)
    assert hq.feats((z, z), qs).shape == F.shape                             # without radar: NaN columns
    # radar series of a group: median of the scenes per quarter, mean per mask
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": sq(13.0, 52.3, 200).__geo_interface__}]}
    items = [{"properties": {"datetime": f"2020-0{m}-15T05:00:00Z"}, "assets": {"vv": {"href": "vv"}, "vh": {"href": "vh"}}}
             for m in (1, 2, 4)]
    monkeypatch.setattr(local_s1, "search", lambda bbox, a, b: items)
    monkeypatch.setattr(local_s1, "read_db", lambda href, g: np.full((g["height"], g["width"]), -12.0 if href == "vv" else -18.0,
                                                                     np.float32))
    js = _j.loads(hl.group_series_s1(fc, "2020-01-01", "2020-07-01", {}, None, "quartal", 6))
    assert sorted(js) == ["2020-01-01T00:00:00Z", "2020-04-01T00:00:00Z"] and js["2020-01-01T00:00:00Z"][0] == [-12.0, -18.0]
    assert len(hl.pick_spread(items * 4, 2, "quartal")) == 4


def test_ortho_rows_windows_photo_and_calibration():
    from pvmapper.ground import ortho
    ew = np.zeros((200, 200), bool)
    for y in range(10, 190, 12):
        ew[y:y + 6, 10:190] = True                                   # rows running east–west
    assert ortho.row_direction(ew) < 10 and ortho.type_from(ortho.row_direction(ew), 0.4) == "fest_sued"
    ns = ew.T.copy()
    assert ortho.row_direction(ns) > 80
    assert ortho.type_from(80, 0.6) == "fest_ost_west" and ortho.type_from(80, 0.35) == "tracker" and ortho.type_from(45, 0.5) is None
    poly = sq(17.0, 52.0, 500)
    w = ortho.windows(poly, "ff-pl-s2-x", 6, 60)
    assert 1 <= len(w) <= 6 and all(poly.intersection(x).area / x.area > 0.98 for x in w)
    assert w == ortho.windows(poly, "ff-pl-s2-x", 6, 60)               # seeded by the id
    assert len(ortho.windows(sq(17.0, 52.0, 30), "s", 6, 60)) == 1     # small area: one window
    assert ortho.photo_ok("2025-06", "2025-01", False) and not ortho.photo_ok("2025-03", "2025-01", False)
    assert ortho.photo_ok(None, "2025-01", False) is None and ortho.photo_ok("2021-05", None, True)
    rows = [{"land": "PL", "region": "pl-a", "year": 2023, "s2_ha": 10, "mwp": 10 + i % 3} for i in range(12)]
    rows += [{"land": "PL", "region": "pl-a", "year": 2023, "s2_ha": 10, "mwp": 100}]              # broken pair out
    cal = ortho.calibrate(rows, {"PL": [0.8, 0.85, 0.9, 0.8, 0.82]})
    g = cal["dichte_mwp_je_s2_ha"]["PL"]["*"]["2022–23"]
    assert g["n"] == 12 and g["median"] == pytest.approx(1.1) and "pl-a" not in cal["dichte_mwp_je_s2_ha"]["PL"]
    assert ortho.lookup(cal, "PL", "pl-a", 2022) == tuple(g["spanne"]) and ortho.lookup(cal, "PL", "pl-a", 2025) is None
    assert cal["s2_zu_zaun"]["PL"]["median"] == pytest.approx(0.82)
    from pvmapper import typology
    c, t = capacity.conf(), typology.settings({})
    e = capacity.estimate({"typ": "unbekannt", "bau_quartal": "2023-04", "flaeche_zaun_m2": 100000, "herkunft": "suche",
                           "land": "PL", "region": "pl-b"}, c, t, None, cal)
    assert e["methode"] == "s2_kalibriert" and e["kwp_min"] == pytest.approx(g["spanne"][0] * 10 * 1000)
    e2 = capacity.estimate({"typ": "unbekannt", "bau_quartal": "2025-04", "flaeche_zaun_m2": 100000, "herkunft": "suche",
                            "land": "PL", "region": "pl-b"}, c, t, None, cal)
    assert e2["methode"] == "s2_polygon" and e2["kwp_min"] == pytest.approx(1.3 / 0.82 * 10 * 1000, abs=0.1)   # fence density over the area ratio


def test_ortho_measure_with_fake_detector():
    from types import SimpleNamespace
    from pvmapper.ground import ortho

    class Src:
        crs, id = "EPSG:3035", "TEST"
        def fetch(self, win):
            img = np.full((win.height, win.width, 3), 90, np.uint8)
            img[: win.height // 2] = 30                                # upper half: "modules"
            return img

    class Det:
        def run(self, items):
            return {k: SimpleNamespace(mask=(img[..., 0] < 50).astype(np.uint8)) for k, img in items}
    poly = sq(17.0, 52.0, 400)
    m = ortho.measure(Det(), Src(), poly, ortho.windows(poly, "f", 4, 60), 0.5)
    assert m["fenster"] >= 1 and m["anteil"] == pytest.approx(0.5, abs=0.05)


def test_ortho_photo_sources_neighbour_fallback():
    """a Brandenburg find across the Oder: LGB first, then GUGiK (looked up only when asked for) – 20.12.2026"""
    from types import SimpleNamespace
    from pvmapper.ground import ortho
    calls = []
    bb = SimpleNamespace(id="de-bb", country="DE", alt=[])
    pl = SimpleNamespace(id="pl-gugik", country="PL", alt=[])
    cat = SimpleNamespace(sources={"de-bb": bb, "pl-gugik": pl}, candidates=lambda x, y: [bb, pl])
    fine = SimpleNamespace(newest_photo=lambda poly: calls.append(1) or ("2024-06", "std"),
                           time_source=lambda kind: SimpleNamespace(id="pl-gugik-" + kind))
    gen = ortho.photo_sources(sq(14.69, 52.5, 300), "DE", {}, cat, fine)
    src, month = next(gen)
    assert src.id == "de-bb" and month is None and not calls       # GUGiK not asked while LGB may have a picture
    src, month = next(gen)
    assert src.id == "pl-gugik-std" and month == "2024-06" and calls == [1]
    assert list(gen) == []
    # a Polish area: GUGiK first, the German service only after it
    gen = ortho.photo_sources(sq(14.69, 52.5, 300), "PL", {"luftbild_monat": "2025-05", "luftbild_quelle": "std"}, cat, fine)
    assert [s.id for s, _ in gen] == ["pl-gugik-std", "de-bb"]


def test_extend_proposal_rule_and_polygon():
    import rasterio
    from pvmapper.ground import extend
    h = w = 60
    inside = np.zeros((h, w), bool); inside[25:35, 25:35] = True
    F = np.zeros((7, h, w), np.float32)
    F[1, 20:40, 22:45] = 0.4; F[0, 20:40, 22:45] = 1                 # EarthPV and Eurac see the whole field
    F[1, 2:6, 2:6] = 0.9; F[0, 2:6, 2:6] = 1                         # an unconnected field elsewhere
    F[-1] = extend.signed_distance(inside)
    mk = extend.propose_mask(F, inside)
    assert mk[20:40, 22:45].all() and not mk[2:6, 2:6].any()
    g = dict(crs=rasterio.crs.CRS.from_epsg(32633), transform=rasterio.Affine(10, 0, 400000, 0, -10, 5800000), width=w, height=h)
    poly = extend.mask_to_poly(mk, g)
    assert poly is not None and 300 * 10 * 10 * 0.9 < extend._area(poly) < 600 * 100


def test_extend_apply_geometry_cuts_and_phases(con, tmp_path):
    from pvmapper.ground import extend
    from shapely.geometry import box
    store.upsert(con, [_row("ff-de-s2-e1", land="DE", region="bb", herkunft="suche", geom_zaun=box(13.0, 52.3, 13.003, 52.302)),
                       _row("ff-de-osm-wn", land="DE", region="bb", herkunft="bestand_osm", geom_zaun=box(13.005, 52.3, 13.008, 52.302))])
    new = box(12.999, 52.3, 13.0055, 52.302)                         # grows west and east, a little into the neighbour
    r = extend.apply_geometry(con, "ff-de-s2-e1", new, None, "hand")
    assert r["added_m2"] > 0 and r["cut_m2"] > 0 and r["phase_id"] is None
    ov = con.execute("""SELECT count(*) FROM freiflaeche a JOIN freiflaeche b ON a.id < b.id
                        AND ST_Area(ST_Intersection(a.geom_zaun, b.geom_zaun)::geography) > 1""").fetchone()[0]
    assert ov == 0                                                    # nothing counted twice
    q = con.execute("SELECT quellen FROM freiflaeche WHERE id = 'ff-de-s2-e1'").fetchone()[0]
    assert q["teile"][0]["status"] == "offen" and q["teile"][0]["m2"] == r["added_m2"]
    assert con.execute("SELECT count(*) FROM ground_extend_label").fetchone()[0] == 1
    # the retrospective dates the part: built 3 quarters later → own construction phase cut out of the area
    from pvmapper.ground import history_q as hq
    hq.schema(con)
    fs = dict(hq.fences(con, "bb"))
    assert "ff-de-s2-e1#t0" in fs
    n = hq.split_parts(con, {"ff-de-s2-e1": (("2023-01", False),), "ff-de-s2-e1#t0": (("2023-10", False),)}, print)
    assert n == 1
    ph = con.execute("SELECT id, quellen->>'bauabschnitt_von' FROM freiflaeche WHERE id LIKE 'ff-de-s2-e1-a%'").fetchone()
    assert ph == ("ff-de-s2-e1-a1", "ff-de-s2-e1")
    assert con.execute("SELECT quellen->'teile'->0->>'status' FROM freiflaeche WHERE id = 'ff-de-s2-e1'").fetchone()[0] == "bauabschnitt:ff-de-s2-e1-a1"
    ov = con.execute("""SELECT count(*) FROM freiflaeche a JOIN freiflaeche b ON a.id < b.id
                        AND ST_Area(ST_Intersection(a.geom_zaun, b.geom_zaun)::geography) > 1""").fetchone()[0]
    assert ov == 0
    r = extend.apply_geometry(con, "ff-de-s2-e1", box(14.0, 52.0, 14.001, 52.001))
    assert r["phase_id"] is None and r["kept_m2"] > 0                  # drawn elsewhere: the outline moves


def test_extend_train_from_labels(con, tmp_path):
    import rasterio
    from pvmapper.ground import extend
    cfg = {"ground_dir": str(tmp_path)}
    extend.schema(con)
    rng = np.random.default_rng(0)
    for k in range(12):
        fid = f"ff-de-s2-t{k}"
        h = w = 40
        g = dict(crs=rasterio.crs.CRS.from_epsg(32633), transform=rasterio.Affine(10, 0, 400000 + k * 1000, 0, -10, 5800000), width=w, height=h)
        final = np.zeros((h, w), bool); final[10:30, 10:30] = True
        inside = np.zeros((h, w), bool); inside[15:25, 15:25] = True
        F = np.zeros((7, h, w), np.float32)
        F[1] = np.where(final, 0.35, 0.05) + rng.normal(0, 0.02, (h, w))
        F[-1] = extend.signed_distance(inside)
        extend.save_features(cfg, fid, g, F, inside)
        poly = extend.mask_to_poly(final, g)
        con.execute("INSERT INTO ground_extend_label (fid, geom_neu) VALUES (%s, ST_Multi(ST_GeomFromWKB(%s, 4326)))", [fid, poly.wkb])
    m = extend.train(cfg, con, print)
    assert m and m["f1_test"] > 0.9 and extend.load_model(cfg)["flaechen"] == 12


def test_ground_editor_pixel_roundtrip():
    from pvmapper import geo
    from pvmapper.ground import editor
    poly = sq(13.0, 52.3, 300)
    win = geo.window_around(poly.buffer(0.002), "EPSG:25833", 0.5, 0, 64)
    meta = {"crs": win.crs, "geotransform": list(win.geotransform)}
    px = editor._poly_px(poly, win)
    back = editor.px_to_geom(px, meta)
    assert len(px) == 1 and back.symmetric_difference(poly).area / poly.area < 0.01
    with pytest.raises(ValueError):
        editor.px_to_geom([[[0, 0], [1, 1]]], meta)


def test_extend_apply_geometry_merges_duplicates_and_adopts(con):
    from pvmapper.ground import extend
    from shapely.geometry import box
    g = box(13.0, 52.3, 13.003, 52.302)
    store.upsert(con, [_row("ff-de-s2-d1", land="DE", region="bb", herkunft="suche", geom_zaun=g),
                       _row("ff-de-kette-d1", land="DE", region="bb", herkunft="suche", geom_zaun=box(13.0, 52.3, 13.0031, 52.3021)),
                       _row("ff-de-osm-wx", land="DE", region="bb", herkunft="bestand_osm", geom_zaun=box(13.0032, 52.3, 13.006, 52.302))])
    store.review(con, "ff-de-kette-d1", "confirm")
    r = extend.apply_geometry(con, "ff-de-s2-d1", box(12.9995, 52.3, 13.0035, 52.302), None, "editor")
    assert r["id"] == "ff-de-s2-d1" and r["kept_m2"] > 0 and r["merged"] == 1   # the duplicate goes into the edited area
    assert con.execute("SELECT pruefstatus FROM freiflaeche WHERE id = 'ff-de-s2-d1'").fetchone()[0] == "manuell_geprueft"
    r2 = extend.apply_geometry(con, "ff-de-s2-d1", box(12.9995, 52.3, 13.006, 52.302), None, "editor", ["ff-de-osm-wx"])
    assert r2["merged"] == 1                                          # (the first save's phase west/east is cut, not doubled)
    st = dict(con.execute("SELECT id, pruefstatus || coalesce(':' || verwurf_grund, '') FROM freiflaeche").fetchall())
    assert st["ff-de-osm-wx"] == "verworfen:doppelt:ff-de-s2-d1" and st["ff-de-kette-d1"] == "verworfen:doppelt:ff-de-s2-d1"


def test_extend_apply_geometry_cross_region_duplicate_and_guard(con):
    from pvmapper.ground import extend
    from shapely.geometry import box
    store.upsert(con, [_row("ff-pl-s2-x1", land="PL", region="pl-a", herkunft="suche", geom_zaun=box(17.001, 52.001, 17.002, 52.002)),
                       _row("ff-pl-osm-wbig", land="PL", region="pl-b", herkunft="bestand_osm", geom_zaun=box(17.0, 52.0, 17.004, 52.003)),
                       _row("ff-pl-osm-wn2", land="PL", region="pl-a", herkunft="bestand_osm", geom_zaun=box(17.005, 52.0, 17.009, 52.003))])
    r = extend.apply_geometry(con, "ff-pl-s2-x1", box(17.001, 52.001, 17.0025, 52.002))
    area = con.execute("SELECT flaeche_zaun_m2 FROM freiflaeche WHERE id = 'ff-pl-s2-x1'").fetchone()[0]
    assert r["merged"] == 1 and area > 50000                         # the other region's fence went in, nothing emptied
    # three large neighbours, each over a fifth of the new outline (no duplicate), together most of it: refused, nothing changed
    k = 0.001
    store.upsert(con, [_row("ff-pl-osm-n1", land="PL", region="pl-a", herkunft="bestand_osm", geom_zaun=box(17.02 - 5 * k, 52.02, 17.02 + 0.6 * k, 52.02 + k)),
                       _row("ff-pl-osm-n2", land="PL", region="pl-a", herkunft="bestand_osm", geom_zaun=box(17.02 + 1.2 * k, 52.02, 17.02 + 1.8 * k, 52.02 + 6 * k)),
                       _row("ff-pl-osm-n3", land="PL", region="pl-a", herkunft="bestand_osm", geom_zaun=box(17.02 + 2.4 * k, 52.02, 17.02 + 8 * k, 52.02 + k))])
    before = con.execute("SELECT count(*) FROM ground_extend_label").fetchone()[0]
    with pytest.raises(ValueError):
        extend.apply_geometry(con, "ff-pl-s2-x1", box(17.02, 52.02, 17.02 + 3 * k, 52.02 + k))
    assert con.execute("SELECT count(*) FROM ground_extend_label").fetchone()[0] == before
    assert con.execute("SELECT pruefstatus FROM freiflaeche WHERE id = 'ff-pl-osm-wn2'").fetchone()[0] == "kandidat"


def test_capacity_uses_orthophoto_module_area_only_when_seen(con, monkeypatch):
    from pvmapper.ground import ortho
    monkeypatch.setattr(capacity, "pvgis_yield", lambda *a, **k: None)
    lm = lambda share: {"luftbild_modul": {"genutzt": True, "anteil": share, "modul_m2": share * 100000,   # noqa: E731
                                           **({"nachtrainieren": True} if share < 0.2 else {})}}
    store.upsert(con, [_row("ff-pl-osm-wd", flaeche_zaun_m2=100000, quellen=lm(0.45)),
                       _row("ff-pl-osm-wl", flaeche_zaun_m2=100000, geom_zaun=sq(17.1, 52.0, 316), quellen=lm(0.08))])
    capacity.apply(con, "t", {}, log=lambda m: None)
    m = dict(con.execute("SELECT id, methode FROM freiflaeche").fetchall())
    assert m == {"ff-pl-osm-wd": "modulflaeche", "ff-pl-osm-wl": "zaunflaeche"}   # light/thin-film modules: fence method
    assert [c["id"] for c in ortho.training_candidates(con, "t")] == ["ff-pl-osm-wl"]
    capacity.apply(con, "t", {"ground_ortho_use": False}, log=lambda m: None)
    assert con.execute("SELECT methode FROM freiflaeche WHERE id = 'ff-pl-osm-wd'").fetchone()[0] == "zaunflaeche"


def test_postfilter_shape_series_and_gate(con, tmp_path):
    """Nachfilter (26.12.2026): regular outlines and a break followed by a flat series look like a park; the gate adopts only a
    filter that removes false finds without losing real plants, and applying it rejects open finds reversibly"""
    from shapely.geometry import Polygon
    import datetime as dt
    from pvmapper.ground import postfilter as pf, history_q
    rect = sq(13.7, 52.4, 300)
    blob = Polygon([(13.70, 52.40), (13.703, 52.4012), (13.7041, 52.4003), (13.7062, 52.4031), (13.7019, 52.4044),
                    (13.7031, 52.4021), (13.7002, 52.4029), (13.6991, 52.4011)])
    a, b = pf.shape_features(rect), pf.shape_features(blob)
    assert a[2] > 0.95 > b[2] and a[5] > b[5] and a[1] > b[1]                 # rectangularity, edge axes, compactness
    qs = pf.window(12, dt.date(2026, 12, 26))
    assert len(qs) == 12 and qs[-1] == "2026-07"
    F = np.full((12, len(history_q.FEATURES)), np.nan)
    col = history_q.FEATURES.index("ndvi_z")
    F[:, col] = [0.2, 0.7, 0.5, 0.2] * 3                                        # a field: yearly cycle
    field = pf.ts_features(F)
    F[:, col] = [0.6, 0.6, 0.2, 0.25, 0.2, 0.22, 0.21, 0.2, 0.22, 0.2, 0.21, 0.2]  # a park: break, then flat
    park = pf.ts_features(F)
    j = pf.TS.index("jahresgang_ndvi"); s = pf.TS.index("ndvi_std")
    assert field[j] > park[j] and field[s] > 0.15
    # gate on synthetic data: one informative feature
    rng = np.random.default_rng(0)
    y = np.array([1] * 200 + [0] * 200)
    X = rng.normal(size=(400, len(pf.FEATURES))); X[:, 0] += y * 3
    rep = pf.evaluate(X, y, ["a"] * 200 + ["b"] * 200 if False else ["a", "b"] * 200)
    assert rep["besser"] and rep["anteil_verloren"] <= pf.MAX_LOST and rep["anteil_entfernt"] > 0.5
    X2 = rng.normal(size=(400, len(pf.FEATURES)))                              # noise: not adopted
    assert not pf.evaluate(X2, y, ["a", "b"] * 200)["besser"]
    assert pf.threshold_for(np.linspace(0, 1, 101), np.ones(101, int), 0.02) < 0.03
    # labels from the review and applying the filter
    store.upsert(con, [_row(f"ff-de-TEST-pf{i}", region="de-a", land="DE", herkunft="suche", geom_zaun=sq(13.7 + i * 0.01, 52.4, 100))
                       for i in range(1, 6)])
    for i, st, g in ((1, "manuell_geprueft", None), (2, "verworfen", "manuell:acker"), (5, "verworfen", "manuell:baustelle")):
        con.execute("UPDATE freiflaeche SET pruefstatus = %s, verwurf_grund = %s WHERE id = %s", [st, g, f"ff-de-TEST-pf{i}"])
    con.execute("UPDATE freiflaeche SET pruefstatus = 'verworfen', verwurf_grund = 'nachfilter' WHERE id = 'ff-de-TEST-pf4'")
    fs = [f for f in pf.finds(con, "de-a") if f[0].startswith("ff-de-TEST-pf")]
    assert {f: l for f, _, l in fs} == {"ff-de-TEST-pf1": 1, "ff-de-TEST-pf2": 0, "ff-de-TEST-pf3": None, "ff-de-TEST-pf4": None,
                                        "ff-de-TEST-pf5": None}

    class M:
        def predict_proba(self, X):
            return np.array([[1 - v, v] for v in X[:, 0]])
    ids = [f for f, _, _ in fs]
    Xa = np.zeros((5, len(pf.FEATURES))); Xa[:, 0] = [0.1, 0.1, 0.1, 0.9, 0.9]
    n = pf.apply(con, {"model": M(), "report": {"schwelle": 0.5}, "name": "TEST"}, fs, Xa, ids)
    st = dict(con.execute("SELECT id, pruefstatus FROM freiflaeche WHERE id LIKE 'ff-de-TEST-pf%%'").fetchall())
    assert st["ff-de-TEST-pf1"] == "manuell_geprueft" and st["ff-de-TEST-pf3"] == "verworfen" and st["ff-de-TEST-pf4"] == "kandidat"
    assert n == {"abgelehnt": 1, "wiederhergestellt": 1}
    assert con.execute("SELECT quellen->'nachfilter'->>'p' FROM freiflaeche WHERE id = 'ff-de-TEST-pf3'").fetchone()[0] == "0.1"
    # blind check: rejected finds open again, mixed with kept ones, the filter's decision kept
    # the edge: built in the last quarter → never rejected, an earlier rejection restored
    Xe = Xa.copy(); Xe[:, pf.FEATURES.index("p_gebaut_letzt")] = 0.9
    con.execute("UPDATE freiflaeche SET pruefstatus = 'verworfen', verwurf_grund = 'nachfilter' WHERE id = 'ff-de-TEST-pf3'")
    assert pf.apply(con, {"model": M(), "report": {"schwelle": 0.5}, "name": "TEST"}, fs, Xe, ids)["wiederhergestellt"] == 1
    pf.apply(con, {"model": M(), "report": {"schwelle": 0.5}, "name": "TEST"}, fs, Xa, ids)
    assert pf.make_sample(con, "TEST-nf", ["de-a"], 5, 5) == {"abgelehnt": 1, "behalten": 1}
    r = con.execute("SELECT pruefstatus, quellen->'erstpruefung'->>'grund', quellen->'stichprobe'->>'weg' FROM freiflaeche "
                    "WHERE id = 'ff-de-TEST-pf3'").fetchone()
    assert r == ("kandidat", "nachfilter", "abgelehnt")
    assert pf.dissolve_sample(con, "TEST-nf") == 1
    assert con.execute("SELECT pruefstatus, verwurf_grund, quellen ? 'stichprobe' FROM freiflaeche WHERE id = 'ff-de-TEST-pf3'"
                       ).fetchone() == ("verworfen", "nachfilter", False)


def test_postfilter_regions_and_training_step(con):
    from pvmapper.ground import postfilter as pf
    store.upsert(con, [_row(f"ff-de-TEST-lr{i}", region="de-lr", land="DE", herkunft="suche", geom_zaun=sq(14 + i * 0.01, 52.4, 100))
                       for i in range(21)])
    con.execute("UPDATE freiflaeche SET pruefstatus = 'manuell_geprueft' WHERE id LIKE 'ff-de-TEST-lr%%'")
    assert "de-lr" in pf.labelled_regions(con)
    assert "nachfilter" in open(os.path.join(os.path.dirname(pf.__file__), "training.py")).read()


def test_history_q_series_follow_saved_groups(tmp_path):
    """the cached group files belong to the groups saved by the series step, not to groups recomputed from today's areas"""
    from pvmapper.ground import history_q
    d = tmp_path / "r"; d.mkdir()
    json.dump({"groups": [["a", "b"]], "start": "2019-01-01"}, open(d / "state.json", "w"))
    json.dump({"2024-01-01T00:00:00Z": [[1, 2], [3, 4], [5, 6], [7, 8]]}, open(d / "teil0.json", "w"))
    s = history_q.load_series(str(d), [[("x", None)], [("a", None), ("b", None)]])
    assert set(s) == {"a", "b"} and s["b"][0]["2024-01"] == [5, 6]


def test_history_series_extended_by_new_quarter(tmp_path):
    """a cached group that ends with Q3 gets Q4 added once the quarter is complete, without reading the whole series again"""
    from pvmapper.ground import history_local as hl
    calls = []

    def fn(geoms, start, end, cfg, cancel, period, per):
        calls.append((start, end))
        return json.dumps({f"{start}T00:00:00Z": [[1, 2], [3, 4]]})

    class J:
        def log(self, *a): pass
        def check_cancel(self): pass
        def step(self, **k): pass
    import pvmapper.ground.rerank as rr
    orig = rr.geometries
    rr.geometries = lambda g: []
    try:
        grp = [("a", None)]
        hl.run_groups(J(), {}, [grp], str(tmp_path), "2019-01-01", "2026-10-01", "quartal", 4, fn=fn)
        assert calls == [("2019-01-01", "2026-10-01")]
        p = tmp_path / "teil0.json"
        js = json.load(open(p)); js["2026-07-01T00:00:00Z"] = [[5, 6], [7, 8]]; json.dump(js, open(p, "w"))
        hl.run_groups(J(), {}, [grp], str(tmp_path), "2019-01-01", "2027-01-01", "quartal", 4, fn=fn)
        assert calls[-1] == ("2026-10-01", "2027-01-01")
        assert "2026-10-01T00:00:00Z" in json.load(open(p)) and "2026-07-01T00:00:00Z" in json.load(open(p))
        hl.run_groups(J(), {}, [grp], str(tmp_path), "2019-01-01", "2027-01-01", "quartal", 4, fn=fn)
        assert len(calls) == 2                                                 # nothing left to add
    finally:
        rr.geometries = orig
