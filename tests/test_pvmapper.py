"""Offline tests for pvmapper (no model weights, no network).

Run:  python -m pytest tests/test_pvmapper.py -q
"""

import dataclasses
import json
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
from shapely.geometry import Point, box

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pvmapper import building_mode, buildings, config, geo, inference, models, runtime, sources  # noqa: E402
from pvmapper.jobs import Job  # noqa: E402


# --------------------------------------------------------------- helpers

class BrightCls(nn.Module):
    """'PV' = patch contains bright-blue pixels."""
    def forward(self, x):
        blue = (x[:, 2] > 0.8).float().mean(dim=(1, 2)) * 50
        return torch.stack([-blue, blue], 1)


class BrightSeg(nn.Module):
    def forward(self, x):
        return {"out": ((x[:, 2:3] > 0.8).float() * 20 - 10)}


def fake_profile():
    p = models.PROFILES["nrw"]
    return dataclasses.replace(p, patch_px=64, cls_input_px=64, norm_mean=(0, 0, 0), norm_std=(1, 1, 1),
                               cls_threshold=0.5, seg_threshold=0.5)


def fake_detector(*_a, **_k):
    return inference.Detector(fake_profile(), BrightCls(), BrightSeg(), "cpu", batch_size=8, overlap=0.25)


# --------------------------------------------------------------- unit tests

def test_patch_grid_covers_image():
    for w, h, s, ov in [(100, 64, 64, 0), (300, 200, 64, 0.25), (64, 64, 64, 0.5), (65, 130, 64, 0)]:
        cov = np.zeros((h, w), bool)
        for x, y in inference.patch_grid(w, h, s, ov):
            cov[y:y + s, x:x + s] = True
        assert cov.all()


def test_window_resolution_utm_and_mercator():
    g = Point(13.4, 52.5).buffer(0.0003)
    w1 = geo.window_around(g, "EPSG:25833", 0.1, 5)
    assert abs((w1.maxx - w1.minx) / w1.width - 0.1) < 1e-9
    w2 = geo.window_around(g, "EPSG:3857", 0.1, 5)
    # same number of pixels in both CRS → same ground resolution
    assert abs(w1.width - w2.width) <= 2


def test_size_classes_and_range():
    cls = config.DEFAULTS["size_classes"]
    assert config.size_class(5, cls) == "S"
    assert config.size_class(30, cls) == "M"
    assert config.size_class(5000, cls) == "XL"
    cfg = dict(config.DEFAULTS, kwp_min=100, kwp_max=None)
    assert not config.in_kwp_range(50, cfg) and config.in_kwp_range(150, cfg)


def test_blank_fraction():
    assert sources.blank_fraction(np.full((10, 10, 3), 255, np.uint8)) == 1.0
    assert sources.blank_fraction(np.full((10, 10, 3), 120, np.uint8)) == 0.0


def test_catalog_routing():
    cat = sources.Catalog()
    ids = [s.id for s in cat.candidates(13.40, 52.52)]       # Berlin
    assert ids[0] == "de-be" and "de-bb" in ids
    assert cat.candidates(5.12, 52.09)[0].id == "nl-pdok-hr"   # Utrecht
    assert [s.id for s in cat.candidates(16.37, 48.21, ["AT"])] == ["at-basemap"]


def test_readers(tmp_path):
    gj = tmp_path / "b.geojson"
    gj.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[13, 52], [13.001, 52], [13.001, 52.001], [13, 52]]]},
         "properties": {"osm_id": 7, "name": "Schule"}}]}))
    b = list(buildings.read_buildings(str(gj)))
    assert b[0].id == "7" and b[0].geometry.geom_type == "Polygon"
    csvp = tmp_path / "b.csv"
    csvp.write_text("id;lat;lon;name\nA;52,5;13,4;Rathaus\nB;52.6;13.5;Schule\n")
    b = list(buildings.read_buildings(str(csvp)))
    assert [x.id for x in b] == ["A", "B"] and b[0].geometry.x == pytest.approx(13.4)


def test_mask_to_polygons_area():
    win = geo.Window("EPSG:25833", 390000, 5800000, 390010, 5800010, 100, 100)   # 0.1 m/px
    m = np.zeros((100, 100), np.uint8)
    m[20:60, 30:80] = 1                                    # 4 m × 5 m = 20 m²
    polys = inference.mask_to_polygons(m, win)
    assert len(polys) == 1
    assert geo.ground_area_m2(polys[0]) == pytest.approx(20, rel=0.08)


def test_building_job_end_to_end(tmp_path, monkeypatch):
    # two buildings; synthetic imagery has a bright-blue 'panel' only on the first
    cx, cy = 13.40, 52.52
    b1 = box(cx, cy, cx + 0.0003, cy + 0.0002)
    b2 = box(cx + 0.001, cy, cx + 0.0013, cy + 0.0002)
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": b.__geo_interface__, "properties": {"id": i}}
        for i, b in (("hasPV", b1), ("noPV", b2))]}
    inp = tmp_path / "in.geojson"
    inp.write_text(json.dumps(fc))

    class FakeSrc:
        id = "fake"

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = np.full((win.height, win.width, 3), 90, np.uint8)
        if geom.intersects(b1):
            h, w = img.shape[:2]
            img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (40, 120, 250)
        return img, win, FakeSrc()

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), fetch_workers=2)
    job = Job(cfg["jobs_dir"], "buildings", {"input": str(inp), "save_chips": "positive"})
    job.run(lambda j: building_mode.run(j, cfg))
    assert job.status == "done", job.error
    assert job.counters["pv"] == 1 and job.counters["kein_pv"] == 1
    rows = open(os.path.join(job.dir, "buildings.csv"), encoding="utf-8").read()
    assert "hasPV,pv" in rows and "noPV,kein_pv" in rows
    assert os.path.isfile(os.path.join(job.dir, "chips", "hasPV.jpg"))
    # resume: nothing left to do, same result
    job2 = Job.load(cfg["jobs_dir"], job.id)
    job2.run(lambda j: building_mode.run(j, cfg))
    assert job2.status == "done" and job2.done == 2


# --------------------------------------------------------------- PV-Map connector + training

def test_pvmap_input_parsing_and_paging(monkeypatch):
    from pvmapper import pvmap
    assert pvmap.parse_input("pvmap:cc=DE&sub=Education&x=1") == {"cc": "DE", "sub": "Education"}
    with pytest.raises(pvmap.PVMapError):
        pvmap.parse_input("pvmap:sub=Education")
    pages = {"": (["a", "b"], "b"), "b": (["c"], None)}
    calls = []

    def fake_get(self, path, params):
        calls.append((path, dict(params)))
        if path == "/detect/count":
            return {"total": 3, "rows": []}
        ids, nxt = pages[params.get("after", "")]
        feats = [{"type": "Feature", "id": i, "geometry": box(13, 52, 13.0002, 52.0002).__geo_interface__,
                  "properties": {"id": i, "sub": "Education", "pv_conf": None}} for i in ids]
        return {"features": feats, "next": nxt}

    monkeypatch.setattr(pvmap.Client, "_get", fake_get)
    cfg = {"pvmap_url": "http://x", "pvmap_token": "pvm_t"}
    got = list(buildings.read_buildings("pvmap:cc=DE&sub=Education", cfg=cfg))
    assert [b.id for b in got] == ["a", "b", "c"] and got[0].props["sub"] == "Education"
    assert buildings.count_buildings("pvmap:cc=DE", cfg=cfg) == 3
    assert all(c[1].get("cc") == "DE" for c in calls)


class TinyCls(nn.Module):
    """trainable stand-in for InceptionV3 (parameter names match the fine-tuned blocks)"""
    def __init__(self):
        super().__init__()
        self.Mixed_7a = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(torch.relu(self.Mixed_7a(x)).mean(dim=(2, 3)))


class TinySeg(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Conv2d(3, 1, 1)

    def forward(self, x):                      # rule-based mask (+ a trainable term so the optimizer has work)
        return {"out": (x[:, 2:3] > 0.8).float() * 20 - 10 + 0.01 * self.classifier(x)}


def test_training_job_end_to_end(tmp_path, monkeypatch):
    from pvmapper import training
    rng = np.random.default_rng(0)
    feats = []
    for i in range(48):
        lab = i % 2
        x0, y0 = 13.0 + i * 0.002, 52.0
        g = box(x0, y0, x0 + 0.0002, y0 + 0.00015)
        pv = box(x0 + 0.00005, y0 + 0.00004, x0 + 0.00012, y0 + 0.0001) if lab else None
        feats.append({"type": "Feature", "id": f"b{i}", "geometry": g.__geo_interface__,
                      "properties": {"label": lab, "label_kind": ("pos_high" if lab else ("neg_weak" if i % 4 else "neg_high")),
                                     "sub": "Education" if i % 3 else "Offices", "size_bin": "10-30" if lab else "none",
                                     "pv_kwp": 20 if lab else None,
                                     "pv_geometry": pv.__geo_interface__ if pv is not None else None}})
    lf = tmp_path / "labels.geojson"
    lf.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))

    class FakeSrc:
        id = "fake"

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = rng.integers(70, 110, (win.height, win.width, 3)).astype(np.uint8)
        idx = int(round((geom.centroid.x - 13.0) / 0.002))
        if idx % 2:
            h, w = img.shape[:2]
            img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (40, 120, 250)
        return img, win, FakeSrc()

    def fake_det(cfg, profile_id=None):
        return inference.Detector(fake_profile(), TinyCls(), TinySeg(), "cpu", batch_size=8, overlap=0.0)

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", fake_det)
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "models"), fetch_workers=2)
    job = Job(cfg["jobs_dir"], "train", {"labels_file": str(lf), "epochs": 4, "seg_epochs": 1, "min_seg_samples": 5,
                                          "name": "TEST tiny", "val_share": 0.3, "save_anyway": True, "lr": 2e-2})
    job.run(lambda j: training.run(j, cfg))
    assert job.status == "done", job.error
    rep = json.load(open(os.path.join(job.dir, "report.json"), encoding="utf-8"))
    assert rep["n_val"] >= 10 and rep["segmentation_trained"] and "nach_art" in rep["nachher"]
    assert set(rep["nachher"]["nach_label"]) <= {"pos_high", "neg_high", "neg_weak"}
    assert rep["nachher"]["nur_sichere_labels"]["f1"] >= 0.8, rep["nachher"]["nur_sichere_labels"]
    profs = models.custom_profiles(cfg["model_dir"])
    assert "custom:test_tiny" in profs and profs["custom:test_tiny"].cls_threshold == rep["cls_threshold"]
    assert os.path.isfile(os.path.join(cfg["model_dir"], profs["custom:test_tiny"].cls_file))


def test_annotation_ai_and_training_with_user_masks(tmp_path, monkeypatch):
    """prepare-only dataset → masks drawn by a user and suggested by AI (mocked HTTP) → training reuses the dataset"""
    from pvmapper import annotate, ai_label, training
    torch.manual_seed(0)
    feats = []
    for i in range(40):
        lab = i % 2
        x0 = 13.0 + i * 0.002
        feats.append({"type": "Feature", "id": f"b{i}", "geometry": box(x0, 52.0, x0 + 0.0002, 52.00015).__geo_interface__,
                      "properties": {"label": lab, "label_kind": "pos_high" if lab else "neg_high", "sub": "Education",
                                     "size_bin": "10-30" if lab else "none", "pv_kwp": 20 if lab else None}})
    lf = tmp_path / "l.geojson"
    lf.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    rng = np.random.default_rng(1)

    class FakeSrc:
        id = "fake"

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = rng.integers(70, 110, (win.height, win.width, 3)).astype(np.uint8)
        if int(round((geom.centroid.x - 13.0) / 0.002)) % 2:
            h, w = img.shape[:2]
            img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (40, 120, 250)
        return img, win, FakeSrc()

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector",
                        lambda cfg, pid=None: inference.Detector(fake_profile(), TinyCls(), TinySeg(), "cpu", batch_size=8, overlap=0.0))
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "models"), fetch_workers=2,
               anthropic_api_key="k", openai_api_key="k")
    prep = Job(cfg["jobs_dir"], "train", {"labels_file": str(lf), "prepare_only": True})
    prep.run(lambda j: training.run(j, cfg))
    assert prep.status == "done" and prep.counters["datensatz"] == 40
    d = annotate.ds_dir(prep.dir)
    items = annotate.list_items(d)
    pos = [m for m in items if m["label"] == 1]
    assert annotate.stats(items)["positive_without_mask"] == len(pos)

    # user draws on half of the positives (the blue square), corrects one label, skips one image
    for m in pos[:10]:
        w, h = annotate.image_size(d, m["name"])
        annotate.save_annotation(d, m["name"], [[[w / 3, h / 3], [2 * w / 3, h / 3], [2 * w / 3, 2 * h / 3], [w / 3, 2 * h / 3]]])
    neg = [m for m in items if m["label"] == 0]
    annotate.save_annotation(d, neg[0]["name"], [], label=1, status="done")
    annotate.save_annotation(d, neg[1]["name"], None, status="skip")
    meta = annotate.read_meta(d, pos[0]["name"])
    assert meta["has_mask"] and meta["mask_source"] == "user" and annotate.usable_mask(meta)
    assert annotate.effective_label(annotate.read_meta(d, neg[0]["name"])) == 1
    assert len(annotate.current_polygons(d, pos[0]["name"])) == 1
    # "no PV" marks (a dormer-like square in a corner) on a positive and on a negative image
    for m in (pos[1], neg[2]):
        annotate.save_annotation(d, m["name"], None, negatives=[[[2, 2], [30, 2], [30, 30], [2, 30]]])
    assert annotate.read_meta(d, neg[2]["name"])["has_neg"] and len(annotate.current_polygons(d, neg[2]["name"], "neg")) == 1
    assert annotate.stats(annotate.list_items(d))["neg_marked"] == 2

    # AI suggestion (mocked Anthropic and OpenAI answers): candidates mode picks candidate 1
    class Resp:
        def __init__(self, j): self.status_code, self._j, self.text = 200, j, json.dumps(j)
        def json(self): return self._j
    answer = json.dumps({"pv_visible": True, "confidence": 0.9, "candidates": {"1": "pv", "2": "dormer"},
                         "extra_polygons": [], "note": "panels"})
    def fake_post(url, json=None, headers=None, timeout=None):
        if "anthropic" in url:
            assert json["messages"][0]["content"][0]["type"] == "image"
            return Resp({"content": [{"type": "text", "text": answer}], "usage": {"input_tokens": 900, "output_tokens": 40}})
        return Resp({"choices": [{"message": {"content": answer}}], "usage": {"prompt_tokens": 800, "completion_tokens": 30}})
    monkeypatch.setattr(ai_label.requests, "post", fake_post)
    det = runtime.detector(cfg)
    r = ai_label.label_item(cfg, d, pos[11]["name"], "openai", "candidates", det, 0.1)
    assert r["pv_visible"] and len(r["polygons"]) == 1 and r["mode"] == "candidates"
    aij = Job(cfg["jobs_dir"], "ai_masks", {"dataset": prep.id, "provider": "anthropic", "mode": "candidates", "limit": 5})
    aij.run(lambda j: ai_label.run(j, cfg))
    assert aij.status == "done", aij.error
    # the relabelled negative has no candidates → polygons mode; the mocked answer has none → "no PV per AI"
    assert aij.counters["maske"] + aij.counters["keine_pv_laut_ki"] == 5 and aij.counters["tokens_in"] == 4500
    ai_meta = [m for m in annotate.list_items(d) if m.get("mask_source") == "ai"]
    assert len(ai_meta) == aij.counters["maske"] >= 1 and not annotate.usable_mask(ai_meta[0], "reviewed") and annotate.usable_mask(ai_meta[0], "all")

    # training with the dataset: user masks (10) count, unreviewed AI masks do not; the skipped image is left out
    tj = Job(cfg["jobs_dir"], "train", {"dataset_from": prep.id, "epochs": 2, "seg_epochs": 1, "min_seg_samples": 3,
                                         "save_anyway": True, "name": "TEST ds", "lr": 2e-2})
    tj.run(lambda j: training.run(j, cfg))
    assert tj.status == "done", tj.error
    rep = json.load(open(os.path.join(tj.dir, "report.json"), encoding="utf-8"))
    assert rep["segmentation_trained"] and rep["n_masks_train"] <= 10
    assert rep["n_train"] + rep["n_val"] <= 39
    for a in rep["abweichungen"]:
        assert os.path.isfile(os.path.join(tj.dir, "chips", a["chip"])) and {"vorher", "nachher", "label"} <= set(a)
    assert any("„Kein PV“-Markierungen" in line for line in tj.log_lines)



def test_web_password_gate(tmp_path):
    import base64 as b64
    from fastapi.testclient import TestClient
    from pvmapper.web.app import create_app
    cfgp = tmp_path / "pvmapper.yml"
    config.save(dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m"), web_password="geheim"), str(cfgp))
    c = TestClient(create_app(str(cfgp)))
    assert c.get("/api/sources").status_code == 401
    bad = {"Authorization": "Basic " + b64.b64encode(b"x:falsch").decode()}
    good = {"Authorization": "Basic " + b64.b64encode(b"egal:geheim").decode()}
    assert c.get("/api/sources", headers=bad).status_code == 401
    r = c.get("/api/sources", headers=good)
    assert r.status_code == 200 and len(r.json()) >= 20
    assert c.get("/api/info", headers=good).json()["config"]["web_password"] == config.MASK


def test_positives_only_dataset_gets_negatives_at_training(tmp_path, monkeypatch):
    from pvmapper import pvmap, training
    torch.manual_seed(0)
    rng = np.random.default_rng(2)

    def feat(i, lab):
        x0 = 13.0 + i * 0.002
        return {"type": "Feature", "id": f"{'p' if lab else 'n'}{i}",
                "geometry": box(x0, 52.0, x0 + 0.0002, 52.00015).__geo_interface__,
                "properties": {"label": lab, "label_kind": "pos_high" if lab else "neg_weak", "sub": "Education",
                               "size_bin": "10-30" if lab else "none", "pv_kwp": 20 if lab else None}}
    lf = tmp_path / "pos.geojson"
    lf.write_text(json.dumps({"type": "FeatureCollection", "features": [feat(i, 1) for i in range(0, 60, 2)]}))

    class FakeSrc:
        id = "fake"

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = rng.integers(70, 110, (win.height, win.width, 3)).astype(np.uint8)
        if int(round((geom.centroid.x - 13.0) / 0.002)) % 2 == 0:
            h, w = img.shape[:2]
            img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (40, 120, 250)
        return img, win, FakeSrc()

    calls = []
    def fake_training(self, bins=None, per_stratum=100, negatives=100, seed="1", **flt):
        calls.append((per_stratum, negatives, flt))
        return {"features": [feat(i, 0) for i in range(1, 61, 2)]}

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(pvmap.Client, "training", fake_training)
    monkeypatch.setattr(runtime, "detector",
                        lambda cfg, pid=None: inference.Detector(fake_profile(), TinyCls(), TinySeg(), "cpu", batch_size=8, overlap=0.0))
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "models"), fetch_workers=2)
    prep = Job(cfg["jobs_dir"], "train", {"labels_file": str(lf), "prepare_only": True, "cc": "DE", "sub": "Education"})
    prep.run(lambda j: training.run(j, cfg))
    assert prep.status == "done" and prep.counters["datensatz"] == 30
    tj = Job(cfg["jobs_dir"], "train", {"dataset_from": prep.id, "epochs": 2, "save_anyway": True, "name": "TEST pos", "lr": 2e-2})
    tj.run(lambda j: training.run(j, cfg))
    assert tj.status == "done", tj.error
    assert calls and calls[0][0] == 0 and calls[0][2] == {"cc": "DE", "sub": "Education"}
    rep = json.load(open(os.path.join(tj.dir, "report.json"), encoding="utf-8"))
    assert rep["n_train"] + rep["n_val"] == 60 and "neg_weak" in rep["sample"]


# --------------------------------------------------------------- post-processing and cross-check

def _roof(h=200, w=300, v=150):
    img = np.full((h, w, 3), v, np.uint8)
    clip = np.zeros((h, w), bool)
    clip[10:190, 10:290] = True
    return img, clip


def test_postproc_removes_dormer_row_and_bright_blobs():
    from pvmapper import postproc
    img, clip = _roof()
    mask = np.zeros(img.shape[:2], np.uint8)
    for i in range(6):                                           # six small, darker, aligned blobs: dormers
        x = 30 + i * 35
        img[120:135, x:x + 12] = (110, 115, 125)
        mask[120:135, x:x + 12] = 1
    img[30:60, 30:70] = (160, 160, 160)                          # as bright as the roof, not bluer
    mask[30:60, 30:70] = 1
    out, info = postproc.clean(img, mask, 0.1, clip)
    assert out.sum() == 0
    reasons = {r for r, _ in info["removed"]}
    assert "Reihe gleichartiger Dachaufbauten" in reasons and "kein Kontrast zum Dach" in reasons


def test_postproc_completes_module_row_and_finds_lookalike():
    from pvmapper import postproc
    img, clip = _roof()
    img[40:70, 30:200] = (40, 55, 90)                            # long module row
    img[120:150, 60:130] = (40, 55, 90)                          # second field, missed by the model
    img[50:60, 120:140] = (200, 205, 210)                        # glare inside the row
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[40:70, 30:90] = 1                                       # model found only the left part
    out, info = postproc.clean(img, mask, 0.1, clip)
    assert out[40:70, 30:200].mean() > 0.95                      # row completed, glare hole filled
    assert out[120:150, 60:130].mean() > 0.9                     # look-alike field added
    assert out[:, 220:].sum() == 0 and info["added_m2"] > 30


def test_postproc_keeps_field_on_roof_of_same_colour():
    from pvmapper import postproc
    img, clip = _roof(v=60)                                      # dark roof: no colour completion
    img[40:70, 30:90] = (45, 50, 80)
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[40:70, 30:90] = 1
    out, _ = postproc.clean(img, mask, 0.1, clip)
    assert abs(int(out.sum()) - 1800) < 300


def test_fuse_with_second_image():
    from pvmapper import postproc
    a = np.zeros((100, 100), np.uint8)
    a[10:30, 10:40] = 1                                          # field seen in both images
    a[60:80, 60:80] = 1                                          # only in the first (shadow artefact)
    b = np.zeros_like(a)
    b[10:30, 10:70] = 1                                          # second image sees the whole row
    out, st = postproc.fuse(a, b, 0.1, drop_unconfirmed=True)
    assert st == "teilweise" and out[10:30, 10:70].all() and not out[60:80, 60:80].any()
    out, st = postproc.fuse(a, b, 0.1)                           # default: unconfirmed field kept, status lowered
    assert st == "teilweise" and out[10:30, 10:70].all() and out[60:80, 60:80].all()
    c = np.zeros_like(a)
    c[85:95, 0:10] = 1                                           # second image: PV elsewhere only (newer installation)
    out, st = postproc.fuse(a, c, 0.1)
    assert st == "nicht_bestaetigt" and out.sum() >= a.sum()
    out, st = postproc.fuse(a, np.zeros_like(a), 0.1)
    assert st == "nur_aktuell" and out.sum() == a.sum()
    assert postproc.fuse(a, None, 0.1)[1] == "ohne"


def test_fetch_second_skips_identical_and_blank(monkeypatch):
    cat = sources.Catalog()
    src = cat.get("de-nw")
    assert src.alt and all(cat.get(a).crs == src.crs for a in src.alt)
    win = geo.window_around(box(7.1, 50.73, 7.1005, 50.7303), src.crs, 0.1, 3, 64)
    prim = np.full((win.height, win.width, 3), 100, np.uint8)
    answers = {src.alt[0]: prim.copy(), src.alt[1]: np.full_like(prim, 255), src.alt[2]: np.full_like(prim, 130)}
    monkeypatch.setattr(sources.Source, "fetch", lambda self, w: answers[self.id])
    img, s2 = sources.fetch_second(cat, src, win, prim)
    assert s2.id == src.alt[2] and img.mean() == 130


def test_building_job_with_cross_check(tmp_path, monkeypatch):
    cx, cy = 13.40, 52.52
    b1 = box(cx, cy, cx + 0.0003, cy + 0.0002)
    inp = tmp_path / "in.geojson"
    inp.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": b1.__geo_interface__, "properties": {"id": "x"}}]}))

    class FakeSrc:
        id = "fake"
        alt = ["fake-old"]

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = np.full((win.height, win.width, 3), 90, np.uint8)
        h, w = img.shape[:2]
        img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (40, 120, 250)
        return img, win, FakeSrc()

    class Old:
        id = "fake-old"

    def fake_second(cat, src, win, prim):
        img = prim.copy()
        img[:, : img.shape[1] // 2] = 90                         # older image: left half of the field not built yet
        return img, Old()

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(sources, "fetch_second", fake_second)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), fetch_workers=1)
    job = Job(cfg["jobs_dir"], "buildings", {"input": str(inp), "save_chips": "positive"})
    job.run(lambda j: building_mode.run(j, cfg))
    assert job.status == "done", job.error
    assert job.counters["pv"] == 1 and job.counters["pruefung_bestaetigt"] == 1
    import sqlite3
    row = sqlite3.connect(os.path.join(job.dir, "results.sqlite")).execute('SELECT "check", source2 FROM results').fetchone()
    assert row == ("bestaetigt", "fake-old")


def test_delete_old_training_data(tmp_path):
    from fastapi.testclient import TestClient
    from pvmapper import annotate
    from pvmapper.web.app import create_app
    jobs = tmp_path / "jobs"
    cfgp = tmp_path / "pvmapper.yml"
    config.save(dict(config.DEFAULTS, jobs_dir=str(jobs), model_dir=str(tmp_path / "m")), str(cfgp))
    made = []
    for i, hand in enumerate((False, True)):
        j = Job(str(jobs), "train", {"prepare_only": True, "name": f"TEST{i}"})
        j.status = "done"
        j.save()
        d = annotate.ds_dir(j.dir)
        os.makedirs(d)
        meta = {"name": "b", "id": "b", "label": 1, "mask_source": "user" if hand else None, "has_mask": hand}
        json.dump(meta, open(os.path.join(d, "b.json"), "w"))
        made.append(j.id)
    keep = Job(str(jobs), "buildings", {"input": "x"})
    keep.status = "done"
    keep.save()
    c = TestClient(create_app(str(cfgp)))
    prev = c.get("/api/cleanup").json()
    hm = {p["id"]: p["hand_masks"] for p in prev}
    assert hm == {made[0]: 0, made[1]: 1}
    r = c.post("/api/cleanup", json={"ids": made}).json()
    assert len(r["deleted"]) == 2 and not any(os.path.isdir(os.path.join(jobs, i)) for i in made)
    assert [j["id"] for j in c.get("/api/jobs").json()] == [keep.id]
    assert c.delete(f"/api/jobs/{keep.id}").status_code == 200 and not os.path.isdir(keep.dir)


def test_check_results_to_dataset_review_and_train(tmp_path, monkeypatch):
    """'check buildings' results → selected buildings become a dataset (detector masks as suggestions) →
    only reviewed items count in training"""
    from pvmapper import annotate, training
    torch.manual_seed(0)
    feats = []
    for i in range(12):
        x0 = 13.0 + i * 0.002
        feats.append({"type": "Feature", "geometry": box(x0, 52.0, x0 + 0.0003, 52.0002).__geo_interface__,
                      "properties": {"id": f"TEST{i}", "sub": "Education"}})
    inp = tmp_path / "in.geojson"
    inp.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    rng = np.random.default_rng(2)

    class FakeSrc:
        id = "fake"

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = rng.integers(80, 100, (win.height, win.width, 3)).astype(np.uint8)
        if int(round((geom.centroid.x - 13.0) / 0.002)) % 2 == 0:
            h, w = img.shape[:2]
            img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (40, 120, 250)
        return img, win, FakeSrc()

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "models"), fetch_workers=2)
    chk = Job(cfg["jobs_dir"], "buildings", {"input": str(inp), "save_chips": "none"})
    chk.run(lambda j: building_mode.run(j, cfg))
    assert chk.status == "done" and chk.counters["pv"] == 6

    pick = ["TEST0", "TEST2", "TEST4", "TEST1"]                   # three detections with PV, one without
    prep = Job(cfg["jobs_dir"], "train", {"from_job": chk.id, "ids": pick, "prepare_only": True})
    prep.run(lambda j: training.run(j, cfg))
    assert prep.status == "done", prep.error
    d = annotate.ds_dir(prep.dir)
    items = {m["id"]: m for m in annotate.list_items(d)}
    assert set(items) == set(pick)
    m0 = items["TEST0"]
    assert m0["label_kind"] == "det_pv" and m0["has_mask"] and m0["mask_source"] == "model"
    assert not annotate.usable_mask(m0) and items["TEST1"]["label"] == 0

    # review: TEST0 accepted (saved), TEST2 was a false positive (label flipped), TEST4 left open
    annotate.save_annotation(d, "TEST0", annotate.current_polygons(d, "TEST0"))
    annotate.save_annotation(d, "TEST2", [], label=0, negatives=[[[5, 5], [40, 5], [40, 40], [5, 40]]])
    m0 = annotate.read_meta(d, "TEST0")
    assert m0["mask_source"] == "user" and annotate.usable_mask(m0)

    monkeypatch.setattr(runtime, "detector",
                        lambda cfg, pid=None: inference.Detector(fake_profile(), TinyCls(), TinySeg(), "cpu", batch_size=8, overlap=0.0))
    monkeypatch.setattr(training, "load_sample", lambda job, cfg: [])
    tj = Job(cfg["jobs_dir"], "train", {"dataset_from": prep.id, "epochs": 1, "auto_negatives": False,
                                         "save_anyway": True, "name": "TEST det", "val_share": 0.0})
    tj.run(lambda j: training.run(j, cfg))
    # only the two reviewed images count (TEST1 and TEST4 are still open) – too few to train, which is the point
    assert any("2 übernommene Erkennungen noch nicht geprüft" in line for line in tj.log_lines)
    assert tj.status == "failed" and "Training 2" in tj.error


def test_negative_filter_for_detection_datasets(tmp_path):
    from pvmapper import training
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"))
    chk = Job(cfg["jobs_dir"], "buildings", {"input": "pvmap:cc=DE&nuts3=DEA22&sub=Education&pv=none"})
    chk.save()
    f = training._negative_filter(cfg, {"from_job": chk.id}, [])
    assert f == {"cc": "DE", "nuts3": "DEA22", "sub": "Education"}
    f = training._negative_filter(cfg, {"from_job": "gone"}, [{"source": "nl-pdok-hr"}, {"source": "de-nw"}, {"source": "nl-pdok-hr"}])
    assert f == {"cc": "NL"}
    with pytest.raises(RuntimeError):
        training._negative_filter(cfg, {}, [])


def test_review_chips_for_disagreements(tmp_path):
    from PIL import Image as PImage
    from pvmapper import training
    d = tmp_path / "ds"
    d.mkdir()
    val = []
    for i, lab in enumerate((1, 0, 0)):
        name = f"TEST{i}"
        PImage.fromarray(np.full((40, 50, 3), 120, np.uint8)).save(d / f"{name}.jpg")
        PImage.fromarray(np.full((40, 50), 255, np.uint8)).save(d / f"{name}.fp.png")
        val.append({"id": name, "name": name, "label": lab, "label_kind": "det_pv" if lab else "neg_weak", "sub": "Education"})
    pix = [np.arange(0, 400)]
    scores_old = {"TEST0": (np.array([0.9]), pix), "TEST1": (np.array([0.1]), pix), "TEST2": (np.array([0.1]), pix)}
    scores_new = {"TEST0": (np.array([0.9]), pix), "TEST1": (np.array([0.8]), pix), "TEST2": (np.array([0.1]), pix)}
    po, pn = training.predict(scores_old, 0.5, 10), training.predict(scores_new, 0.5, 10)
    job = Job(str(tmp_path / "jobs"), "train", {})
    out = training.review_chips(job, str(d), val, scores_old, 0.5, scores_new, 0.5, po, pn)
    assert [a["id"] for a in out] == ["TEST1"] and out[0]["nachher"] and not out[0]["vorher"]
    assert os.path.isfile(os.path.join(job.dir, "chips", out[0]["chip"]))


def test_corner_points_for_snapping(tmp_path):
    from PIL import Image as PImage
    from pvmapper import annotate
    img = np.full((120, 160, 3), 150, np.uint8)
    img[30:70, 40:110] = (40, 55, 90)
    PImage.fromarray(img).save(tmp_path / "x.jpg")
    pts = annotate.corner_points(str(tmp_path), "x")
    for cx_, cy in ((40, 30), (109, 30), (109, 69), (40, 69)):
        assert min(abs(x - cx_) + abs(y - cy) for x, y in pts) < 3


# --------------------------------------------------------------- sync with PV-Map (work list, results)

def test_sync_job_sends_results_and_skips_unchanged_images(tmp_path, monkeypatch):
    from pvmapper import pvmap, sync
    cx, cy = 13.40, 52.52
    blds = {"TESTpv": box(cx, cy, cx + 0.0003, cy + 0.0002), "TESTnone": box(cx + 0.001, cy, cx + 0.0013, cy + 0.0002),
            "TESTsame": box(cx + 0.002, cy, cx + 0.0023, cy + 0.0002)}

    class FakeSrc:
        id = "fake"
        alt = []

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = np.full((win.height, win.width, 3), 90, np.uint8)
        if geom.intersects(blds["TESTpv"]):
            h, w = img.shape[:2]
            img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (40, 120, 250)
        return img, win, FakeSrc()

    # the fingerprint of TESTsame's image is known from an earlier check with the same model
    win = geo.window_around(blds["TESTsame"], "EPSG:25833", 0.1, 3.0, 64)
    same_hash = sources.image_hash(np.full((win.height, win.width, 3), 90, np.uint8))
    calls = {"queue": 0, "sent": [], "finish": 0, "q": None}

    def queue(self, limit=1000, **q):
        calls["queue"] += 1
        calls["q"] = q
        if calls["queue"] > 1:
            return {"features": []}
        feats = []
        for bid, g in blds.items():
            scan = {"img_hash": same_hash, "model": "nrw", "result": "none"} if bid == "TESTsame" else None
            feats.append({"type": "Feature", "id": bid, "geometry": g.__geo_interface__,
                          "properties": {"id": bid, "sub": "Education", "prio": 4 if scan else 1, "scan": scan}})
        return {"features": feats}

    monkeypatch.setattr(pvmap.Client, "queue", queue)
    monkeypatch.setattr(pvmap.Client, "queue_count", lambda self, **q: {"open": {"1": 2, "4": 1}})
    monkeypatch.setattr(pvmap.Client, "send_results", lambda self, items, run=None, model=None: calls["sent"].extend(items) or {"unknown": 0})
    monkeypatch.setattr(pvmap.Client, "finish", lambda self: calls.__setitem__("finish", calls["finish"] + 1) or {})
    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), fetch_workers=1, pvmap_token="pvm_x", sync_filter="cc=DE&nuts3=DEA2",
               typology_push=True)
    job = Job(cfg["jobs_dir"], "sync", {})
    job.run(lambda j: sync.run(j, cfg))
    assert job.status == "done", job.error
    sent = {x["id"]: x for x in calls["sent"]}
    assert sent["TESTsame"]["result"] == "unchanged" and sent["TESTnone"]["result"] == "none"
    assert sent["TESTpv"]["result"] == "pv" and sent["TESTpv"]["tier"] == 2 and sent["TESTpv"]["polygons"]["type"] in ("Polygon", "MultiPolygon")
    assert sent["TESTpv"]["img_hash"] and calls["finish"] == 1
    inst = sent["TESTpv"]["installations"]          # typology for PV-Map (migration 137): installations with geometry
    assert inst and inst[0]["geometry"]["type"] == "Polygon" and inst[0]["installation_id"] == "TESTpv#i0"
    assert sent["TESTpv"]["kwp_low"] <= sent["TESTpv"]["kwp"] <= sent["TESTpv"]["kwp_high"]
    assert "installations" not in sent["TESTnone"]
    json.dumps(calls["sent"])                        # the payload must be plain JSON
    assert calls["q"]["nuts3"] == "DEA2" and calls["q"]["model"] == "nrw"
    assert job.counters["unveraendert"] == 1 and job.counters["gesendet"] == 3


def test_sync_window_and_scheduler(tmp_path, monkeypatch):
    import datetime as dt
    from pvmapper import sync
    tz = dt.timezone(dt.timedelta(hours=1))
    cfg = {"sync_start": "22:00", "sync_end": "06:00"}
    assert sync.window(cfg, dt.datetime(2026, 11, 16, 23, 30, tzinfo=tz))[1].hour == 6
    assert sync.window(cfg, dt.datetime(2026, 11, 17, 5, 59, tzinfo=tz))[0].day == 16
    assert sync.window(cfg, dt.datetime(2026, 11, 17, 12, 0, tzinfo=tz)) is None
    monkeypatch.setenv("PVMAPPER_NO_SCHEDULER", "1")
    from pvmapper.web.app import create_app
    cfgp = tmp_path / "pvmapper.yml"
    config.save(dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m"),
                     sync_enabled=True, pvmap_token="pvm_x"), str(cfgp))
    app = create_app(str(cfgp))
    started = []
    import pvmapper.web.app as webapp
    monkeypatch.setattr(webapp.JobManager, "submit", lambda self, job: started.append(job))
    night = dt.datetime(2026, 11, 16, 23, 0, tzinfo=tz)
    assert app.state.sync_tick(night) is not None and app.state.sync_tick(night + dt.timedelta(minutes=5)) is None
    assert app.state.sync_tick(dt.datetime(2026, 11, 17, 14, 0, tzinfo=tz)) is None
    assert app.state.sync_tick(dt.datetime(2026, 11, 17, 22, 30, tzinfo=tz)) is not None, "next night: again"
    assert started[0].kind == "sync" and started[0].params["until"].startswith("2026-11-17T06:00")


def test_review_result_to_wgs84(tmp_path):
    from PIL import Image as PImage
    from pvmapper import annotate
    d = tmp_path
    win = geo.window_around(box(13.4, 52.52, 13.4003, 52.5202), "EPSG:25833", 0.1, 3, 64)
    PImage.fromarray(np.full((win.height, win.width, 3), 100, np.uint8)).save(d / "b.jpg")
    PImage.fromarray(np.zeros((win.height, win.width), np.uint8)).save(d / "b.fp.png")
    meta = {"id": "B1", "name": "b", "label": 1, "status": "open",
            "window": [win.crs, win.minx, win.miny, win.maxx, win.maxy, win.width, win.height]}
    json.dump(meta, open(d / "b.json", "w"))
    m = annotate.save_annotation(str(d), "b", [[[10, 10], [110, 10], [110, 60], [10, 60]]])     # 100×50 px at 10 cm = 50 m²
    r = annotate.review_result(str(d), "b", m)
    assert r["result"] == "pv" and r["reviewed"] and r["tier"] == 1 and abs(r["area_m2"] - 50) < 3
    lon, lat = r["polygons"]["coordinates"][0][0]
    assert 13.39 < lon < 13.41 and 52.51 < lat < 52.53
    m = annotate.save_annotation(str(d), "b", [], label=0)
    assert annotate.review_result(str(d), "b", m) == {"id": "B1", "result": "none", "reviewed": True}


def test_confident_fields_survive_colour_rules_and_gate_below_threshold():
    """bright, silvery modules (as light as the roof) are kept when the model is sure; a roof whose best patch scores just
    below the classification threshold is still segmented (lower bound = threshold × neighbor_factor)"""
    from pvmapper import postproc
    img, clip = _roof(v=150)
    img[40:90, 30:150] = (154, 156, 158)                         # silvery modules, no contrast to the roof
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[40:90, 30:150] = 1
    out, info = postproc.clean(img, mask, 0.1, clip)
    assert out.sum() == 0 and info["removed"][0][0] == "kein Kontrast zum Dach"
    prob = (mask * 0.93).astype(np.float16)
    out, _ = postproc.clean(img, mask, 0.1, clip, prob=prob)
    assert out[40:90, 30:150].mean() > 0.95

    class HalfCls(nn.Module):                                    # every patch scores 0.45, threshold 0.5
        def forward(self, x):
            return torch.stack([torch.zeros(x.shape[0]), torch.full((x.shape[0],), -0.2)], 1)
    prof = fake_profile()
    imgb = np.full((128, 128, 3), 90, np.uint8)
    imgb[40:90, 40:90] = (40, 120, 250)
    for nf, expect in ((0.0, 0), (0.5, 1)):
        det = inference.Detector(prof, HalfCls(), BrightSeg(), "cpu", batch_size=8, overlap=0.0, neighbor_factor=nf, tta=False)
        r = det.run([("x", imgb)])["x"]
        assert (r.mask.sum() > 0) == bool(expect) and abs(r.max_prob - 0.45) < 0.01
        assert r.prob.dtype == np.float16 and (r.prob > 0.5).sum() == r.mask.sum()


def test_nacharbeit_and_append_to_dataset(tmp_path, monkeypatch):
    """incomplete/missed detections are listed for rework and can be added to an existing dataset (iterative training);
    items remember the model that produced them"""
    from pvmapper import annotate, training
    assert training._nacharbeit("kein_pv", 0, {"pv_kwp": 30}, 0.2) == "verpasst"
    assert training._nacharbeit("pv", 8, {"pv_kwp": 30}, 0.9) == "unvollständig"
    assert training._nacharbeit("pv", 25, {"pv_kwp": 30}, 0.9) is None
    assert training._nacharbeit("kein_pv", 0, {}, 0.6) == "verdacht"
    assert training._nacharbeit("kein_pv", 0, {}, 0.1) is None
    cx, cy = 13.40, 52.52
    feats = [{"type": "Feature", "geometry": box(cx + i * 0.001, cy, cx + i * 0.001 + 0.0003, cy + 0.0002).__geo_interface__,
              "properties": {"id": f"TEST{i}", "sub": "Education", "pv_kwp": 20 if i < 2 else None}} for i in range(4)]
    inp = tmp_path / "in.geojson"
    inp.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))

    class FakeSrc:
        id = "fake"
        alt = []

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        return np.full((win.height, win.width, 3), 90, np.uint8), win, FakeSrc()

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), fetch_workers=1, profile="nrw")
    chk = Job(cfg["jobs_dir"], "buildings", {"input": str(inp), "save_chips": "none"})
    chk.run(lambda j: building_mode.run(j, cfg))
    first = Job(cfg["jobs_dir"], "train", {"from_job": chk.id, "ids": ["TEST0"], "prepare_only": True, "name": "TEST it"})
    first.run(lambda j: training.run(j, cfg))
    more = Job(cfg["jobs_dir"], "train", {"from_job": chk.id, "ids": ["TEST1", "TEST2"], "prepare_only": True, "append_to": first.id})
    more.run(lambda j: training.run(j, cfg))
    assert more.status == "done", more.error
    items = {m["id"]: m for m in annotate.list_items(annotate.ds_dir(first.dir))}
    assert set(items) == {"TEST0", "TEST1", "TEST2"}
    assert items["TEST1"]["source_model"] == "nrw" and items["TEST1"]["nacharbeit"] == "verpasst" and items["TEST2"]["nacharbeit"] is None


# --------------------------------------------------------------- installation typology

def test_typology_formulas_and_exports():
    from pvmapper import typology as T
    # prompt example: 100 m² outline, real fill factor 0.52, 22 % modules → 11.44 kWp
    assert T.capacity_kwp(100, 0.52, 0.22) == pytest.approx(11.44)
    # rows: 1.72 m modules at 15°, pitch 3.0 m; 1.13 m wide with 2 cm gaps
    f = T.fill_factor_pitch(1.72, 15, 3.0, 1.13, 0.02)
    assert f == pytest.approx(1.72 * np.cos(np.radians(15)) / 3.0 * 1.13 / 1.15)
    assert T.real_from_plan(0.5, 60) == pytest.approx(1.0)
    assert T.tilt_class(12) == "5-20" and T.tilt_class(90) == "90" and T.tilt_class_legacy("5-20") == "<20"
    ew = {"layout": "east_west", "azimuth_deg": 272, "azimuth2_deg": 92, "tilt_class": "5-20", "module_count": 120}
    assert T.osm_tags(ew)["generator:orientation"] == "W;E"
    m = T.mastr_fields(ew)
    assert m["Hauptausrichtung"] == "Ost" and m["Nebenausrichtung"] == "West"
    assert m["Neigungswinkel der Nebenausrichtung"] == "5-20" and m["Anzahl der Module"] == 120
    assert T.validate({**ew, "layout": "zigzag"})


def _rows_image(period_px, two_level, n_rows=10, row_px=None, angle=0):
    """synthetic flat roof (gray 150) with module rows along x; east-west: two brightness levels per period"""
    H, W = 260, 300
    img = np.full((H, W, 3), 150, np.uint8)
    mask = np.zeros((H, W), bool)
    row_px = row_px or period_px
    y0 = 20
    for r in range(n_rows):
        y = y0 + r * period_px
        if two_level:
            img[y:y + row_px // 2, 30:270] = (50, 60, 110)
            img[y + row_px // 2:y + row_px, 30:270] = (90, 100, 150)
        else:
            img[y:y + row_px, 30:270] = (50, 60, 110)
        mask[y:y + row_px, 30:270] = True
    clip = np.zeros((H, W), bool)
    clip[5:H - 5, 5:W - 5] = True
    return img, mask, clip


def test_typology_classifies_east_west_mono_and_flush():
    from pvmapper import typology as T
    res = 0.1
    # east-west: rows along x → faces point north/south… turn the picture: rows along y (faces east and west)
    img, mask, clip = _rows_image(22, True)
    img, mask, clip = np.ascontiguousarray(img.transpose(1, 0, 2)), mask.T.copy(), clip.T.copy()
    ew = T.analyse(img, mask, res, clip, {"roof:shape": "flat"})
    assert ew and ew[0]["layout"] == "east_west", ew[0]
    assert {round(ew[0]["azimuth_deg"] / 90) % 4, round(ew[0]["azimuth2_deg"] / 90) % 4} == {1, 3}
    assert ew[0]["fill_factor_source"] == "derived_pitch"
    # mono rows: 1 m of modules every 3 m → tilted towards the sun, fill factor from the row geometry
    img, mask, clip = _rows_image(30, False, n_rows=7, row_px=10)
    mono = T.analyse(img, mask, res, clip, {"roof:shape": "flat"})
    assert mono and mono[0]["layout"] == "tilted_mono", mono[0]
    assert 0.25 <= mono[0]["fill_factor"] <= 0.45
    # one dense field without rows: flush
    img, mask, clip = _rows_image(200, False, n_rows=1, row_px=200)
    fl = T.analyse(img, mask, res, clip, {"roof:shape": "gabled"})
    assert fl[0]["layout"] == "flush" and fl[0]["fill_factor_source"] == "type_default"
    assert fl[0]["kwp_low"] <= fl[0]["kwp_est"] <= fl[0]["kwp_high"]
    assert not T.validate(fl[0]) and not T.validate(ew[0]) and not T.validate(mono[0])


def test_typology_in_building_job_and_calibration(tmp_path, monkeypatch):
    from pvmapper import typology as T
    from pvmapper.jobs import open_db
    cx, cy = 13.40, 52.52
    b1 = box(cx, cy, cx + 0.0003, cy + 0.0002)
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": b1.__geo_interface__, "properties": {"id": "TEST1", "pv_kwp": 30}}]}
    inp = tmp_path / "in.geojson"
    inp.write_text(json.dumps(fc))

    class FakeSrc:
        id = "fake-2024"

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = np.full((win.height, win.width, 3), 90, np.uint8)
        h, w = img.shape[:2]
        img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (40, 120, 250)
        return img, win, FakeSrc()

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), fetch_workers=2, cross_check=False)
    job = Job(cfg["jobs_dir"], "buildings", {"input": str(inp)})
    job.run(lambda j: building_mode.run(j, cfg))
    assert job.status == "done", job.error
    db = open_db(os.path.join(job.dir, "results.sqlite"))
    kwp, lo, hi, lay, meth, inst = db.execute(
        "SELECT kwp_est, kwp_low, kwp_high, layout, kwp_method, installations FROM results").fetchone()
    assert meth == "typology" and lo <= kwp <= hi and lay
    feats = json.loads(inst)
    assert feats[0]["properties"]["installation_id"] == "TEST1#i0"
    assert feats[0]["properties"]["imagery_year"] == 2024
    assert feats[0]["geometry"]["type"] == "Polygon"
    gj = json.load(open(os.path.join(job.dir, "installations.geojson"), encoding="utf-8"))
    assert gj["features"][0]["properties"]["osm"]["generator:source"] == "solar"
    # web: installation outlines as their own layer in the results
    from fastapi.testclient import TestClient
    from pvmapper.web.app import create_app
    cfgp = tmp_path / "pvmapper.yml"
    config.save(dict(cfg, model_dir=str(tmp_path / "m")), str(cfgp))
    res = TestClient(create_app(str(cfgp))).get(f"/api/jobs/{job.id}/results?status=&limit=50").json()
    inst = res["installations"]["features"]
    assert inst and inst[0]["properties"]["kind"] == "inst" and inst[0]["properties"]["id"] == "TEST1"
    assert inst[0]["properties"]["layout"] and inst[0]["geometry"]["type"] == "Polygon"
    assert res["rows"][0]["kwp_low"] <= res["rows"][0]["kwp_est"] <= res["rows"][0]["kwp_high"]
    cal = T.calibrate_job(db)
    assert cal["typology"]["n"] == 1 and sum(v["n"] for v in cal["layouts"].values()) <= 1
    # switched off: the old area factor
    cfg2 = dict(cfg, typology=False)
    job2 = Job(cfg["jobs_dir"], "buildings", {"input": str(inp)})
    job2.run(lambda j: building_mode.run(j, cfg2))
    db2 = open_db(os.path.join(job2.dir, "results.sqlite"))
    assert db2.execute("SELECT kwp_method FROM results").fetchone()[0] == "area_factor"


def test_calibrate_fits_fill_factor():
    from pvmapper import typology as T
    rows = []
    for k in range(5):
        # flat-roof flush field 100 m², register 19.32 kWp at 21 % → f_plan 0.92
        rows.append({"kwp_register": 19.32, "kwp_est": 19.0 + k * 0.2, "kwp_area": 20.0,
                     "installations": [{"layout": "flush", "roof_shape": "flat", "outline_area_m2": 100, "tilt_deg": 0,
                                        "module_efficiency": 0.21, "kwp_low": 17, "kwp_high": 21}]})
    out = T.calibrate(rows)
    assert out["layouts"]["flush_flat"]["f_median"] == pytest.approx(0.92, abs=0.01)
    assert out["layouts"]["flush_flat"]["current"] == 0.92
    assert out["register_inside_range"] == 1.0 and out["typology"]["n"] == 5


def test_typology_in_area_probe_and_editor(tmp_path, monkeypatch):
    """the typology wherever installations are found: area jobs, probe, mask editor (and hand-checked results for PV-Map)"""
    from PIL import Image as PImage
    from fastapi.testclient import TestClient
    from pvmapper import annotate, area_mode
    from pvmapper.web.app import create_app

    class FakeSrc:
        id = "fake-2023"
        name = "Fake"
        attribution = ""

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = np.full((win.height, win.width, 3), 90, np.uint8)
        h, w = img.shape[:2]
        img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (40, 120, 250)
        return img, win, FakeSrc()

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    monkeypatch.setattr(models, "get_profile", lambda *_a, **_k: fake_profile())
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m"), fetch_workers=1,
               area_cell_px=256)
    # area job: installations get layout, kWp range, outlines
    job = Job(cfg["jobs_dir"], "area", {"bbox": [13.4000, 52.5200, 13.4004, 52.5203]})
    job.run(lambda j: area_mode.run(j, cfg))
    assert job.status == "done", job.error
    fc = json.load(open(os.path.join(job.dir, "installations.geojson"), encoding="utf-8"))
    pr = fc["features"][0]["properties"]
    assert pr["kwp_method"] == "typology" and pr["layout"] and pr["kwp_low"] <= pr["kwp_est"] <= pr["kwp_high"]
    cfgp = tmp_path / "pvmapper.yml"
    config.save(cfg, str(cfgp))
    c = TestClient(create_app(str(cfgp)))
    res = c.get(f"/api/jobs/{job.id}/results").json()
    assert res["installations"]["features"] and res["installations"]["features"][0]["properties"]["kind"] == "inst"
    # probe
    p = c.post("/api/probe", json={"lat": 52.52, "lon": 13.40, "radius_m": 15}).json()
    assert p["kwp_method"] == "typology" and p["installations"]["features"] and p["kwp_low"] <= p["kwp_est"] <= p["kwp_high"]
    # mask editor: typology of the drawn (unsaved) mask, pixel outlines
    d = tmp_path / "ds"
    d.mkdir()
    win = geo.window_around(box(13.4, 52.52, 13.4003, 52.5202), "EPSG:25833", 0.1, 3, 64)
    img = np.full((win.height, win.width, 3), 150, np.uint8)
    PImage.fromarray(img).save(d / "b.jpg")
    fp = np.zeros((win.height, win.width), np.uint8)
    fp[5:-5, 5:-5] = 255
    PImage.fromarray(fp).save(d / "b.fp.png")
    meta = {"id": "TESTB1", "name": "b", "label": 1, "status": "open", "source": "de-nw-2024",
            "window": [win.crs, win.minx, win.miny, win.maxx, win.maxy, win.width, win.height]}
    json.dump(meta, open(d / "b.json", "w"))
    poly = [[[20, 20], [180, 20], [180, 120], [20, 120]]]                                   # 160 × 100 px = 160 m²
    t = annotate.typology_of(str(d), "b", meta, poly, cfg)
    assert t["summary"]["kwp_est"] > 0 and t["installations"][0]["outline_px"]
    json.dumps(t["installations"])                                     # plain JSON for the editor
    assert abs(t["installations"][0]["outline_area_m2"] - 160) < 10
    m = annotate.save_annotation(str(d), "b", poly)
    r = annotate.review_result(str(d), "b", m, 0.2, dict(cfg, typology_push=True))
    assert r["kwp"] == t["summary"]["kwp_est"] and r["installations"][0]["review_status"] == "confirmed_manual"
    assert r["installations"][0]["geometry"]["type"] == "Polygon" and r["installations"][0]["imagery_year"] == 2024


# --------------------------------------------------------------- installation age from older flights

NRW_INFO = """GetFeatureInfo results:

Layer 'nw_hist_dop_info'
  Feature 1: 
    Bildflugdatum = '2023-05-04'
    Bodenauflösung Originalbild [m/Pixel] = '0.1'
  Feature 2: 
    Bildflugdatum = '2016-08-23'
    Bodenauflösung Originalbild [m/Pixel] = '0.1'
  Feature 3: 
    Bildflugdatum = '2003-07-14'
    Bodenauflösung Originalbild [m/Pixel] = '0.312500000000000'
  Feature 4: 
    Bildflugdatum = '1998-06-01'
    Bodenauflösung Originalbild [m/Pixel] = '0.4'
  Feature 5: 
    Bildflugdatum = '2009-00-00'
    Bodenauflösung Originalbild [m/Pixel] = '0.2'
"""


def test_age_nrw_metadata_and_year_math():
    from pvmapper import age, typology as T
    assert age.parse_nrw_info(NRW_INFO) == [(1998, "1998-06-01", 0.4), (2003, "2003-07-14", 0.3125),
                                            (2009, None, 0.2), (2016, "2016-08-23", 0.1), (2023, "2023-05-04", 0.1)]
    assert str(age.parse_flight_date("Kachelname = '32375_5628'\n    Bildflugdatum = '01.07.2025'")) == "2025-07-01"
    conf = T.settings()
    p = {"kwp_est": 21.5, "kwp_low": 19.0, "kwp_high": 23.0, "module_efficiency": 0.215}
    age._apply_year(p, 2012, 2010, 2013, conf)               # built 2010–2013 → 16 % instead of 21.5 %
    assert p["module_efficiency"] == 0.16 and p["kwp_est"] == 16.0
    assert p["kwp_low"] <= p["kwp_est"] <= p["kwp_high"] < 21.5
    assert p["install_year_low"] == 2010 and p["install_year_high"] == 2013


def test_age_bisection_finds_build_year(monkeypatch):
    """fake flights 2010–2022: modules from 2017 on → built between 2016 and 2017; kWp follows the efficiency"""
    from pvmapper import age, typology as T
    win = geo.window_around(box(13.4, 52.52, 13.4003, 52.5202), "EPSG:25833", 0.1, 3, 64)
    H, W = win.height, win.width

    def picture(with_pv):
        img = np.full((H, W, 3), 150, np.uint8)
        if with_pv:
            img[H // 3: 2 * H // 3, W // 3: 2 * W // 3] = (40, 120, 250)
        return img

    fetched = []

    class Flight:
        def __init__(self, y):
            self.y = y

        def fetch(self, w):
            fetched.append(self.y)
            return picture(self.y >= 2017)

    years = [2010, 2012, 2014, 2016, 2017, 2019, 2021, 2022]
    monkeypatch.setattr(age, "timeline", lambda src, w, cfg=None: [(y, f"{y}-05-01", 0.1, Flight(y)) for y in years])

    class Src:
        id = "fake-2024"
        history = {"kind": "fake"}

    img = picture(True)
    mask = (img[:, :, 2] > 200)
    cfg = dict(config.DEFAULTS)
    feats = T.for_window(img, mask, win, 0.1, Src(), "TESTA", None, {}, cfg)
    k0 = feats[0]["properties"]["kwp_est"]
    det = fake_detector()
    n = age.estimate([{"img": img, "win": win, "src": Src(), "mask": mask, "feats": feats, "res_m": 0.1}], det, cfg)
    p = feats[0]["properties"]
    assert n == 1 and (p["install_year_low"], p["install_year_high"]) == (2016, 2017), p.get("age_flights")
    assert p["install_year"] in (2016, 2017) and p["module_efficiency"] == 0.18
    assert p["kwp_est"] == pytest.approx(k0 * 0.18 / 0.215, abs=0.2)
    assert len(set(fetched)) <= 4                            # bisection, not every flight
    assert all(f["verdict"] in ("present", "absent") for f in p["age_flights"])
    # a dark patch looks like modules in 2012, but 2014 and 2016 are clearly empty: the later empty flights win
    years[:] = [2010, 2012, 2014, 2016, 2017, 2019, 2021, 2022]

    class Patchy(Flight):
        def fetch(self, w):
            return picture(self.y >= 2017 or self.y == 2012)
    monkeypatch.setattr(age, "timeline", lambda src, w, cfg=None: [(y, None, 0.1, Patchy(y)) for y in years])
    feats = T.for_window(img, mask, win, 0.1, Src(), "TESTC", None, {}, cfg)
    age.estimate([{"img": img, "win": win, "src": Src(), "mask": mask, "feats": feats, "res_m": 0.1}], det, cfg)
    p = feats[0]["properties"]
    assert (p["install_year_low"], p["install_year_high"]) == (2016, 2017), p["age_flights"]
    # only unclear flights below the first one with modules: an upper bound, no build year, kWp unchanged
    feats = T.for_window(img, mask, win, 0.1, Src(), "TESTD", None, {}, cfg)
    orig_verdict = age.verdict
    k0 = feats[0]["properties"]["kwp_est"]
    monkeypatch.setattr(age, "verdict", lambda ev, cfg=None: "present" if ev.get("coverage", 0) > 0.5 else "unclear")
    age.estimate([{"img": img, "win": win, "src": Src(), "mask": mask, "feats": feats, "res_m": 0.1}], det, cfg)
    p = feats[0]["properties"]
    assert p["install_year"] is None and p["install_year_high"] == 2012 and p["kwp_est"] == k0
    monkeypatch.setattr(age, "verdict", orig_verdict)
    # already on the oldest flight: "before 2010"
    years[:] = [2018, 2020]
    feats = T.for_window(img, mask, win, 0.1, Src(), "TESTB", None, {}, cfg)
    monkeypatch.setattr(age, "timeline", lambda src, w, cfg=None: [(y, None, 0.25, Flight(2030)) for y in years])
    age.estimate([{"img": img, "win": win, "src": Src(), "mask": mask, "feats": feats, "res_m": 0.1}], det, cfg)
    p = feats[0]["properties"]
    assert p["install_year_low"] is None and p["install_year_high"] == 2018 and p["install_year"] == 2017


def test_age_evidence_verdicts():
    from pvmapper import age
    H, W = 120, 160
    roof = np.full((H, W, 3), 150, np.uint8)
    cur = roof.copy()
    cur[40:80, 50:110] = (40, 60, 120)
    mods = np.zeros((H, W), bool)
    mods[40:80, 50:110] = True
    # old flight without modules, model finds nothing
    ev = age.evidence(cur, roof, mods, np.zeros_like(mods), 0.1, 0.1)
    assert age.verdict(ev) == "absent", ev
    # coarse old flight (31 cm) with modules: model misses them, contrast and pattern still there
    import cv2
    old = cv2.GaussianBlur(cur, (0, 0), 1.5)
    ev = age.evidence(cur, old, mods, np.zeros_like(mods), 0.1, 0.3125)
    assert age.verdict(ev) == "present", ev


def test_parts_on_same_flights_are_one_installation():
    from pvmapper import typology as T
    P = lambda a, lo, hi, kwp, basis="imagery": {"outline_area_m2": a, "install_year_low": lo, "install_year_high": hi,
                                                  "install_year": hi, "install_year_basis": basis, "layout": "flush",
                                                  "kwp_est": kwp, "kwp_low": kwp - 1, "kwp_high": kwp + 1}
    parts = [P(300, 2016, 2019, 50), P(200, 2016, 2019, 30), P(100, 2019, 2021, 15),     # 2019 → 2021 is a later extension
             P(50, None, 2019, 8), P(20, None, None, 3, basis=None)]                       # upper bound only; no age at all
    sy = T.group_systems(parts)
    assert [p["system"] for p in parts] == [1, 1, 2, 1, 1]
    assert sy[0]["parts"] == 4 and sy[0]["kwp_est"] == 91 and (sy[0]["install_year_low"], sy[0]["install_year_high"]) == (2016, 2019)
    assert sy[1]["parts"] == 1 and sy[1]["install_year_low"] == 2019
    # without any age information all parts on the building are one installation
    parts = [P(30, None, None, 5, basis=None), P(20, None, None, 3, basis=None)]
    assert len(T.group_systems(parts)) == 1


def test_area_fields_on_one_building_are_one_installation(tmp_path, monkeypatch):
    from pvmapper import area_mode

    class FakeSrc:
        id = "fake-2023"
        name = "Fake"
        attribution = ""

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = np.full((win.height, win.width, 3), 90, np.uint8)
        h, w = img.shape[:2]
        img[h - 250: h - 100, w // 16: 3 * w // 16] = (40, 120, 250)          # two fields, ~6 m apart, inside the region
        img[h - 250: h - 100, 5 * w // 16: 7 * w // 16] = (40, 120, 250)
        return img, win, FakeSrc()

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    bb = [13.4000, 52.5200, 13.4004, 52.5203]
    bl = tmp_path / "b.geojson"
    bl.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": box(*bb).__geo_interface__, "properties": {"id": "TESTH"}}]}))
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m"), fetch_workers=1,
               area_cell_px=512)
    job = Job(cfg["jobs_dir"], "area", {"bbox": bb, "buildings": str(bl)})
    job.run(lambda j: area_mode.run(j, cfg))
    assert job.status == "done", job.error
    fc = json.load(open(os.path.join(job.dir, "installations.geojson"), encoding="utf-8"))
    assert len(fc["features"]) == 1, [f["properties"] for f in fc["features"]]
    assert fc["features"][0]["properties"]["fields"] == 2 and fc["features"][0]["properties"]["building_ids"] == "TESTH"


def test_area_and_probe_to_dataset_and_register_lookup(tmp_path, monkeypatch):
    """installations from 'Fläche auswerten' and the probe become training images; the register (MaStR via PV-Map) is asked per image"""
    from fastapi.testclient import TestClient
    from pvmapper import annotate, area_mode, pvmap
    from pvmapper.web.app import create_app

    class FakeSrc:
        id = "fake-2023"
        name = "Fake"
        attribution = ""

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = np.full((win.height, win.width, 3), 90, np.uint8)
        h, w = img.shape[:2]
        img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (40, 120, 250)
        return img, win, FakeSrc()

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    monkeypatch.setattr(models, "get_profile", lambda *_a, **_k: fake_profile())
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m"), fetch_workers=1,
               area_cell_px=256, pvmap_token="pvm_x")
    area = Job(cfg["jobs_dir"], "area", {"bbox": [13.4000, 52.5200, 13.4004, 52.5203]})
    area.run(lambda j: area_mode.run(j, cfg))
    assert area.status == "done", area.error
    cfgp = tmp_path / "pvmapper.yml"
    config.save(cfg, str(cfgp))
    app = create_app(str(cfgp))
    c = TestClient(app)

    def wait(jid):
        for _ in range(300):
            j = c.get(f"/api/jobs/{jid}").json()
            if j["status"] not in ("queued", "running"):
                return j
            import time as _t
            _t.sleep(0.1)
        raise AssertionError("job did not finish")
    first = json.load(open(os.path.join(area.dir, "installations.geojson")))["features"][0]["properties"]["installation_id"]
    j = c.post("/api/jobs", json={"kind": "train", "params": {"from_job": area.id, "ids": [str(first)], "name": "TEST area"}}).json()
    j = wait(j["id"])
    assert j["status"] == "done", j.get("error")
    d = annotate.ds_dir(os.path.join(cfg["jobs_dir"], j["id"]))
    items = annotate.list_items(d)
    assert len(items) == 1 and items[0]["id"] == f"AREA-{area.id}-{first}" and items[0]["has_mask"] and items[0]["label"] == 1
    assert items[0]["lat"] and items[0]["kwp_detected"]
    # probe cut-out appended to the same dataset
    p = c.post("/api/probe", json={"lat": 52.52, "lon": 13.40, "radius_m": 15, "age": False}).json()
    j2 = c.post("/api/probe/dataset", json={"lat": 52.52, "lon": 13.40, "radius_m": 15, "polygons": p["polygons"],
                                           "kwp_est": p["kwp_est"], "append_to": j["id"]}).json()
    assert wait(j2["id"])["status"] == "done"
    items = annotate.list_items(d)
    assert len(items) == 2 and any(m["id"].startswith("PROBE-") and m["has_mask"] for m in items)
    # register: synthetic ids are asked around the image centre, PV-Map ids by id
    asked = []

    def register(self, ids=None, lat=None, lon=None, radius_m=30):
        asked.append(("ids", tuple(ids)) if ids else ("point", round(lat, 3), round(lon, 3), radius_m))
        return [] if ids else [{"id": "DE_TEST1", "name": "TEST Schule", "distance_m": 4.2,
                                "register": {"kwp": 24.6, "n": 2, "by_year": {"2014": 9.9, "2019": 14.7}, "grade": "A"}}]
    monkeypatch.setattr(pvmap.Client, "register", register)
    r = c.post(f"/api/datasets/{j['id']}/register", json={"radius_m": 40}).json()
    assert r == {"images": 2, "with_register": 2, "errors": 0}
    assert all(a[0] == "point" and a[3] == 40 for a in asked)
    m = annotate.read_meta(d, items[0]["name"])
    assert m["register"]["buildings"][0]["register"]["by_year"]["2019"] == 14.7


# --------------------------------------------------------------- free roof area, OSM buildings, capacity calibration

def test_roof_flat_obstacles_pv_and_setback():
    from pvmapper import roofs
    H, W = 260, 360                                       # 0.1 m: roof 30 × 20 m
    img = np.full((H, W, 3), 60, np.uint8)
    fp = np.zeros((H, W), bool)
    fp[30:230, 30:330] = True
    img[fp] = (150, 150, 150)
    img[100:120, 100:120] = (40, 40, 45)                  # 2 × 2 m technical unit
    pv = np.zeros((H, W), bool)
    pv[150:210, 220:310] = True                           # 9 × 6 m existing PV
    img[pv] = (40, 60, 120)
    r = roofs.analyse(img, fp, pv, 0.1, {"roof:shape": "flat"}, dict(config.DEFAULTS))
    assert r["roof_type"] == "flat" and r["roof_type_basis"] == "OSM" and r["roof_area_m2"] == 600
    assert 3 <= r["obstacles_area_m2"] <= 8, r["obstacles_area_m2"]
    # 28 × 18 m inside the setback = 504 m², minus the unit with clearance (≈ 9 m²) and the PV with 0.3 m (≈ 64 m²)
    assert 400 <= r["usable_area_m2"] <= 445, r["usable_area_m2"]
    assert not r["_free"][100:120, 100:120].any() and not r["_free"][150:210, 220:310].any()
    assert r["kwp_pot_low"] <= r["kwp_potential"] <= r["kwp_pot_high"] and r["kwp_potential"] > 50


def test_roof_pitched_north_face_excluded():
    from pvmapper import roofs
    H, W = 200, 400
    img = np.full((H, W, 3), 60, np.uint8)
    fp = np.zeros((H, W), bool)
    fp[40:160, 40:360] = True                             # 32 × 12 m, ridge west–east
    img[40:100, 40:360] = (90, 70, 60)                    # north face in shade
    img[100:160, 40:360] = (170, 120, 100)                # south face lit
    r = roofs.analyse(img, fp, None, 0.1, {}, dict(config.DEFAULTS))
    assert r["roof_type"] == "pitched" and r["roof_type_basis"] == "Bild", r
    faces = {f["azimuth_deg"]: f for f in r["faces"]}
    assert faces[0]["excluded_north"] and faces[0]["usable_area_m2"] == 0
    assert faces[180]["usable_area_m2"] > 100 and not r["_free"][40:100].any()


def test_building_job_with_roof_potential(tmp_path, monkeypatch):
    cx, cy = 13.40, 52.52
    b1 = box(cx, cy, cx + 0.0004, cy + 0.0003)
    inp = tmp_path / "in.geojson"
    inp.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": b1.__geo_interface__, "properties": {"id": "TESTR", "roof:shape": "flat"}}]}))

    class FakeSrc:
        id = "fake-2024"

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = np.full((win.height, win.width, 3), 150, np.uint8)
        return img, win, FakeSrc()

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), fetch_workers=1, cross_check=False)
    job = Job(cfg["jobs_dir"], "buildings", {"input": str(inp), "roof_potential": True})
    job.run(lambda j: building_mode.run(j, cfg))
    assert job.status == "done", job.error
    from pvmapper.jobs import open_db
    db = open_db(os.path.join(job.dir, "results.sqlite"))
    rt, area, free, kwp = db.execute("SELECT roof_type, roof_area_m2, usable_area_m2, kwp_potential FROM results").fetchone()
    assert rt == "flat" and area > 500 and 0 < free < area and kwp > 0
    fc = json.load(open(os.path.join(job.dir, "roof_potential.geojson"), encoding="utf-8"))
    assert fc["features"][0]["properties"]["kind"] == "free" and fc["features"][0]["geometry"]["type"] in ("Polygon", "MultiPolygon")
    assert job.counters["dach_bewertet"] == 1


def test_area_job_on_osm_buildings_only(tmp_path, monkeypatch):
    """OSM footprints: cells without a building are skipped, PV outside the footprints is dropped"""
    from pvmapper import area_mode, osm
    bb = [13.4000, 52.5200, 13.4010, 52.5203]             # ≈ 68 × 33 m → two 51 m cells
    bld_w, bld_s, bld_e, bld_n = 13.4001, 52.52005, 13.40045, 52.52025          # one building in the western cell
    calls = []

    def fake_fetch(q, **kw):
        calls.append(q)
        ring = [(bld_w, bld_s), (bld_e, bld_s), (bld_e, bld_n), (bld_w, bld_n), (bld_w, bld_s)]
        return {"elements": [{"type": "way", "id": 1, "tags": {"building": "school", "roof:shape": "flat"},
                              "geometry": [{"lon": x, "lat": y} for x, y in ring]}]}
    monkeypatch.setattr(osm, "_fetch", fake_fetch)

    class FakeSrc:
        id = "fake-2023"
        name = "Fake"
        attribution = ""

    def fake_img(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = np.full((win.height, win.width, 3), 90, np.uint8)
        h = img.shape[0]
        img[h // 3: 2 * h // 3, :] = (40, 120, 250)       # a PV band across the whole cell, on and beside the building
        return img, win, FakeSrc()
    monkeypatch.setattr(sources, "fetch_for_geometry", fake_img)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m"), fetch_workers=1,
               area_cell_px=512, age_check=False)
    job = Job(cfg["jobs_dir"], "area", {"bbox": bb, "osm_buildings": True})
    job.run(lambda j: area_mode.run(j, cfg))
    assert job.status == "done", job.error
    assert len(calls) == 1 and job.total == 1                              # the eastern cell has no building
    fc = json.load(open(os.path.join(job.dir, "installations.geojson"), encoding="utf-8"))
    assert len(fc["features"]) == 1 and fc["features"][0]["properties"]["building_ids"] == "osm:way/1"
    from shapely.geometry import shape
    g = shape(fc["features"][0]["geometry"])
    assert g.within(box(bld_w, bld_s, bld_e, bld_n).buffer(0.00004))      # nothing beyond the footprint + ~2 m


def test_capacity_calibration_from_register(tmp_path):
    from PIL import Image as PImage
    from pvmapper import annotate, calibration, typology as T
    d = tmp_path / "ds"
    d.mkdir()
    win = geo.window_around(box(13.4, 52.52, 13.4004, 52.5203), "EPSG:25833", 0.1, 3, 64)
    for k in range(4):
        img = np.full((win.height, win.width, 3), 150, np.uint8)
        PImage.fromarray(img).save(d / f"b{k}.jpg")
        fp = np.zeros((win.height, win.width), np.uint8)
        fp[5:-5, 5:-5] = 255
        PImage.fromarray(fp).save(d / f"b{k}.fp.png")
        meta = {"id": f"TESTK{k}", "name": f"b{k}", "label": 1, "status": "open", "source": "de-nw-2024",
                "window": [win.crs, win.minx, win.miny, win.maxx, win.maxy, win.width, win.height],
                "use_register": k < 3, "install_year": 2018,
                "register": {"buildings": [{"id": f"TESTK{k}", "distance_m": None,
                                            "register": {"kwp": 22.0 + k, "n": 1, "by_year": {"2018": 22.0 + k}}}]}}
        json.dump(meta, open(d / f"b{k}.json", "w"))
        annotate.save_annotation(str(d), f"b{k}", [[[30, 30], [230, 30], [230, 130], [30, 130]]])   # 20 × 10 m flush field
    cfg = dict(config.DEFAULTS, model_dir=str(tmp_path / "m"), profile="nrw")
    cal = calibration.compute(str(d), cfg, "marked")
    assert cal["n_images"] == 3 and list(cal["fill_factor"]) == ["flush_pitched"] or list(cal["fill_factor"]) == ["flush_flat"], cal
    key = list(cal["fill_factor"])[0]
    # 200 m² outline at 18 % (built 2018) and 23 kWp in the middle → f = 23 / (200 × 0.18) ≈ 0.64
    assert abs(cal["fill_factor"][key] - 23 / (200 * 0.18)) < 0.05, cal
    assert calibration.compute(str(d), cfg, "all")["n_images"] == 4
    calibration.save(cfg["model_dir"], "nrw", cal)
    assert T.settings(cfg)["fill_factor"][key]["f"] == cal["fill_factor"][key]
    assert T.settings({**cfg, "profile": "ign"})["fill_factor"][key]["f"] != cal["fill_factor"][key]   # only for that model
    assert T.settings({**cfg, "kwp_calibration": False})["fill_factor"][key]["f"] != cal["fill_factor"][key]


def test_pick_osm_buildings_and_start_roof_potential(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from pvmapper import osm
    from pvmapper.web.app import create_app

    def ring(w, s, e, n):
        return [{"lon": x, "lat": y} for x, y in [(w, s), (e, s), (e, n), (w, n), (w, s)]]
    monkeypatch.setattr(osm, "_fetch", lambda q, **kw: {"elements": [
        {"type": "way", "id": 1, "tags": {"building": "school", "roof:shape": "flat", "name": "TEST Schule"},
         "geometry": ring(13.4001, 52.52005, 13.40045, 52.52025)},
        {"type": "way", "id": 2, "tags": {"building": "yes"}, "geometry": ring(13.4006, 52.52005, 13.4008, 52.5202)}]})

    class FakeSrc:
        id = "fake-2024"

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        return np.full((win.height, win.width, 3), 150, np.uint8), win, FakeSrc()
    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m"), fetch_workers=1,
               cross_check=False, age_check=False)
    cfgp = tmp_path / "pvmapper.yml"
    config.save(cfg, str(cfgp))
    c = TestClient(create_app(str(cfgp)))
    fc = c.post("/api/osm/buildings", json={"bbox": [13.4000, 52.5200, 13.4010, 52.5203]}).json()
    assert {f["id"] for f in fc["features"]} == {"osm:way/1", "osm:way/2"}
    poly = box(13.40005, 52.5200, 13.4005, 52.5203).__geo_interface__                 # only the first building
    fc2 = c.post("/api/osm/buildings", json={"geometry": poly, "inside": True}).json()
    assert [f["id"] for f in fc2["features"]] == ["osm:way/1"]
    assert c.post("/api/osm/buildings", json={"bbox": [13.0, 52.0, 13.5, 52.5]}).status_code == 400   # too large
    j = c.post("/api/roofs/start", json={"features": fc2["features"]}).json()
    for _ in range(200):
        jj = c.get(f"/api/jobs/{j['id']}").json()
        if jj["status"] not in ("queued", "running"):
            break
        import time as _t
        _t.sleep(0.1)
    assert jj["status"] == "done", jj.get("error")
    assert jj["params"]["roof_potential"] and jj["counters"]["dach_bewertet"] == 1
    res = c.get(f"/api/jobs/{j['id']}/results").json()
    assert res["rows"][0]["id"] == "osm:way/1" and res["rows"][0]["roof_type"] == "flat" and res["rows"][0]["usable_area_m2"] > 0
    assert res["roofs"]["features"]


def test_osm_falls_back_to_the_editing_api(monkeypatch):
    """Overpass down → OSM API /map (XML) in small tiles; split multipolygon rings are assembled"""
    from pvmapper import osm
    xml = b"""<?xml version="1.0"?><osm version="0.6">
      <node id="1" lon="13.4001" lat="52.5201"/><node id="2" lon="13.4004" lat="52.5201"/><node id="3" lon="13.4004" lat="52.5203"/>
      <node id="4" lon="13.4001" lat="52.5203"/>
      <node id="5" lon="13.4006" lat="52.5201"/><node id="6" lon="13.4008" lat="52.5201"/><node id="7" lon="13.4008" lat="52.5203"/>
      <node id="8" lon="13.4006" lat="52.5203"/>
      <way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/><tag k="building" v="school"/><tag k="roof:shape" v="flat"/></way>
      <way id="11"><nd ref="5"/><nd ref="6"/><nd ref="7"/></way><way id="12"><nd ref="7"/><nd ref="8"/><nd ref="5"/></way>
      <way id="13"><nd ref="1"/><nd ref="5"/></way>
      <relation id="20"><member type="way" ref="11" role="outer"/><member type="way" ref="12" role="outer"/>
        <tag k="type" v="multipolygon"/><tag k="building" v="yes"/></relation></osm>"""

    def down(q, **kw):
        raise RuntimeError("Overpass nicht erreichbar (test)")

    class R:
        status_code = 200
        content = xml
        text = ""
    calls = []
    monkeypatch.setattr(osm, "_fetch", down)
    monkeypatch.setattr(osm.requests, "get", lambda *a, **k: calls.append(k["params"]) or R())
    monkeypatch.setattr(osm.time, "sleep", lambda s: None)
    osm._DOWN["until"] = 0
    f = osm.buildings(box(13.4000, 52.5200, 13.4010, 52.5204), quick=True)
    assert {x["id"] for x in f} == {"osm:way/10", "osm:relation/20"} and len(calls) == 1
    assert f[0]["properties"]["roof:shape"] == "flat" or f[1]["properties"].get("roof:shape") == "flat"
    assert osm._DOWN["until"] > 0
    osm._DOWN["until"] = 0


# --------------------------------------------------------------- LoD2 roof faces, roof-shape model

def _gable_gml(x0=373100.0, y0=5628100.0, L=20.0, B=10.0, z=60.0, ridge=2.9):
    """CityGML LoD2 building: gable roof, ridge west–east, faces to north and south (tilt ≈ 30°)"""
    def ring(pts):
        return " ".join(f"{x} {y} {zz}" for x, y, zz in pts + [pts[0]])
    s, n, m = y0, y0 + B, y0 + B / 2
    south = [(x0, s, z), (x0 + L, s, z), (x0 + L, m, z + ridge), (x0, m, z + ridge)]
    north = [(x0, m, z + ridge), (x0 + L, m, z + ridge), (x0 + L, n, z), (x0, n, z)]
    ground = [(x0, s, z - 6), (x0, n, z - 6), (x0 + L, n, z - 6), (x0 + L, s, z - 6)]
    surf = lambda tag, pts: (f'<bldg:boundedBy><bldg:{tag}><bldg:lod2MultiSurface><gml:MultiSurface><gml:surfaceMember><gml:Polygon>'
                             f'<gml:exterior><gml:LinearRing><gml:posList srsDimension="3">{ring(pts)}</gml:posList></gml:LinearRing>'
                             f'</gml:exterior></gml:Polygon></gml:surfaceMember></gml:MultiSurface></bldg:lod2MultiSurface></bldg:{tag}></bldg:boundedBy>')
    return ('<?xml version="1.0" encoding="UTF-8"?><core:CityModel xmlns:bldg="http://www.opengis.net/citygml/building/1.0" '
            'xmlns:gml="http://www.opengis.net/gml" xmlns:core="http://www.opengis.net/citygml/1.0"><core:cityObjectMember>'
            '<bldg:Building gml:id="DENWTEST1"><bldg:roofType>3100</bldg:roofType>'
            + surf("RoofSurface", south) + surf("RoofSurface", north) + surf("GroundSurface", ground)
            + '</bldg:Building></core:cityObjectMember></core:CityModel>')


def test_lod2_faces_roof_potential_and_tilt(tmp_path, monkeypatch):
    from pvmapper import lod2, roofs, typology as T
    from shapely.geometry import box as _box
    gml = tmp_path / "LoD2_32_373_5628_1_NW.gml"
    gml.write_text(_gable_gml(), encoding="utf-8")
    b = lod2.parse_gml(str(gml))
    assert b[0]["roof_type"] == "3100" and len(b[0]["faces"]) == 2
    tilts = sorted((f["azimuth_deg"], f["tilt_deg"]) for f in b[0]["faces"])
    assert tilts[0][0] == 0 and tilts[1][0] == 180 and all(29 <= t <= 31 for _, t in tilts)
    cfg = dict(config.DEFAULTS, lod2_dir=str(tmp_path), lod2_keep_gml=True)
    lod2._MEM.clear()
    fp_utm = _box(373100, 5628100, 373120, 5628110)
    fp = geo.reproject(fp_utm, "EPSG:25832", "EPSG:4326")
    m = lod2.match(fp, cfg)
    assert m and m["class"] == "gabled" and m["roof_shape"] == "gabled" and m["ids"] == ["DENWTEST1"]
    # roof potential with the real faces: the north face is not used, the south face with its 30° tilt
    win = geo.window_around(fp, "EPSG:25832", 0.1, 3, 64)
    img = np.full((win.height, win.width, 3), 140, np.uint8)
    exact = runtime.clip_mask(fp, win, img.shape, buffer_m=0) > 0
    faces = lod2.face_masks(m, win, img.shape)
    assert len(faces) == 2
    r = roofs.analyse(img, exact, None, 0.1, {}, cfg, faces=faces)
    assert r["roof_type"] == "pitched" and r["roof_type_basis"] == "LoD2"
    f = {x["azimuth_deg"]: x for x in r["faces"]}
    assert f[0]["excluded_north"] and f[0]["usable_area_m2"] == 0 and f[180]["usable_area_m2"] > 50
    assert abs(f[180]["tilt_deg"] - 30) < 1.5
    # a flush installation on the south face gets tilt and azimuth from LoD2, its kWp grows by 1/cos(30°)
    inst = geo.reproject(_box(373104, 5628101, 373116, 5628104), "EPSG:25832", "EPSG:4326")
    feat = {"type": "Feature", "geometry": inst.__geo_interface__,
            "properties": {"layout": "flush", "tilt_deg": None, "kwp_est": 10.0, "kwp_low": 9.0, "kwp_high": 11.0}}
    assert lod2.refine_installations([feat], m) == 1
    p = feat["properties"]
    assert p["azimuth_deg"] == 180 and p["tilt_class"] == "21-40" and abs(p["kwp_est"] - 10 / np.cos(np.radians(30))) < 0.3
    assert lod2.match(geo.reproject(_box(373500, 5628500, 373510, 5628510), "EPSG:25832", "EPSG:4326"), cfg) is None


def test_roofshape_training_and_prediction(tmp_path, monkeypatch):
    """LoD2 labels → crops → small classifier; flat (uniform) vs gabled (two-tone halves) must separate"""
    pytest.importorskip("torchvision")
    from pvmapper import lod2, roofshape
    from shapely.geometry import box as _box
    rng = np.random.default_rng(0)
    blds = []
    for k in range(48):
        cls = ["flat", "gabled"][k % 2]
        x, y = 13.40 + (k % 8) * 0.0005, 52.52 + (k // 8) * 0.0004
        g = _box(x, y, x + 0.0003, y + 0.0001)          # 20 × 11 m, long side west–east
        blds.append({"id": f"TESTR{k}", "roof_type": "1000" if cls == "flat" else "3100", "class": cls, "area_m2": 180,
                     "footprint": g.__geo_interface__})
    monkeypatch.setattr(lod2, "buildings_in", lambda region, cfg, log=None: blds)
    kind = {b["id"]: b["class"] for b in blds}

    class FakeSrc:
        id = "fake-2024"

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = np.full((win.height, win.width, 3), 60, np.uint8)
        fpm = runtime.clip_mask(geom, win, img.shape, buffer_m=0) > 0
        ys, xs = np.nonzero(fpm)
        mid = (ys.min() + ys.max()) / 2
        b = next(b for b in blds if _box(*geom.bounds).equals(_box(*shape_(b).bounds)))
        if b["class"] == "flat":
            img[fpm] = 150 + rng.integers(-5, 5)
        else:
            yy = np.arange(img.shape[0])[:, None] * np.ones((1, img.shape[1]))
            img[fpm & (yy < mid)] = (90, 70, 60)
            img[fpm & (yy >= mid)] = (180, 130, 110)
        return img, win, FakeSrc()

    from shapely.geometry import shape as shape__
    shape_ = lambda b: shape__(b["footprint"])
    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m"), fetch_workers=2, device="cpu")
    job = Job(cfg["jobs_dir"], "roofshape", {"bbox": [13.39, 52.51, 13.41, 52.53], "per_class": 30, "epochs": 4,
                                             "pretrained": False, "name": "TEST-dach", "batch": 8, "lr": 1e-3})
    from pvmapper import roofshape as RS
    job.run(lambda j: RS.run(j, cfg))
    assert job.status == "done", job.error
    rep = json.load(open(os.path.join(job.dir, "report.json")))
    assert rep["n_val"] >= 5 and rep["flat_vs_pitched"] >= 0.8, rep
    assert [m["name"] for m in roofshape.list_models(cfg)] == ["test-dach"]
    # prediction on a new gabled roof
    img = np.full((200, 300, 3), 60, np.uint8)
    fp = np.zeros((200, 300), bool)
    fp[50:150, 50:250] = True
    img[50:100, 50:250] = (90, 70, 60)
    img[100:150, 50:250] = (180, 130, 110)
    cls, basis = roofshape.predict(img, fp, 0.1, {**cfg, "roof_model": "test-dach"}, min_p=0.0)
    assert cls in ("gabled", "hipped", "mono", "complex") and basis.startswith("Modell")


def test_geocode_place_search(tmp_path, monkeypatch):
    import requests as _rq
    from fastapi.testclient import TestClient
    from pvmapper.web.app import create_app

    class R:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return [{"name": "Siegburg", "display_name": "Siegburg, Rhein-Sieg-Kreis, Nordrhein-Westfalen", "addresstype": "town",
                     "boundingbox": ["50.78", "50.83", "7.17", "7.31"], "lat": "50.79", "lon": "7.21",
                     "geojson": {"type": "Polygon", "coordinates": [[[7.17, 50.78], [7.31, 50.78], [7.31, 50.83], [7.17, 50.78]]]}},
                    {"name": "Siegburger Str.", "display_name": "Siegburger Straße, Köln", "addresstype": "road",
                     "boundingbox": ["50.9", "50.91", "6.98", "6.99"], "lat": "50.9", "lon": "6.98",
                     "geojson": {"type": "LineString", "coordinates": [[6.98, 50.9], [6.99, 50.91]]}}]
    seen = {}
    monkeypatch.setattr(_rq, "get", lambda url, **k: seen.update(k["params"]) or R())
    cfgp = tmp_path / "pvmapper.yml"
    config.save(dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs")), str(cfgp))
    rs = TestClient(create_app(str(cfgp))).get("/api/geocode?q=Siegburg").json()
    assert rs[0]["name"] == "Siegburg" and rs[0]["bbox"] == [7.17, 50.78, 7.31, 50.83] and rs[0]["geometry"]["type"] == "Polygon"
    assert rs[1]["geometry"] is None and seen["q"] == "Siegburg" and seen["polygon_geojson"] == 1


def test_check_requests_poll_and_small_packages(tmp_path, monkeypatch):
    """PV-Map #379: requests are polled while the GPU is free (also outside the night window) and run as a sync job with requested=true;
    results go back in small packages; `force` computes again even with the same aerial image"""
    from pvmapper import pvmap, sync
    assert pvmap.parse_queue("pvmapqueue:requested=true")["requested"] == "true"
    with pytest.raises(pvmap.PVMapError):
        pvmap.parse_queue("pvmapqueue:nuts3=DEA2")
    monkeypatch.setenv("PVMAPPER_NO_SCHEDULER", "1")
    from pvmapper.web.app import create_app
    import pvmapper.web.app as webapp
    cfgp = tmp_path / "pvmapper.yml"
    config.save(dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m"), sync_requests=True, pvmap_token="pvm_x"), str(cfgp))
    app = create_app(str(cfgp))
    started, waiting = [], {"n": 0}
    monkeypatch.setattr(webapp.JobManager, "submit", lambda self, job: started.append(job))
    monkeypatch.setattr(pvmap.Client, "pending", lambda self: waiting["n"])
    assert app.state.request_tick(1000.0) is None and not started, "nothing waiting"
    waiting["n"] = 3
    assert app.state.request_tick(1060.0) is None, "polls only every 2 minutes"
    job = app.state.request_tick(1121.0)
    assert job is not None and job.kind == "sync" and job.params["filter"] == "requested=true" and job.params["requests"]

    # the job itself: three buildings, one with the same image but "compute again"
    cx, cy = 13.40, 52.52
    blds = {f"TESTr{i}": box(cx + i * 0.001, cy, cx + i * 0.001 + 0.0003, cy + 0.0002) for i in range(12)}

    class FakeSrc:
        id = "fake"
        alt = []

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        return np.full((win.height, win.width, 3), 90, np.uint8), win, FakeSrc()

    win = geo.window_around(blds["TESTr0"], "EPSG:25833", 0.1, 3.0, 64)
    same = sources.image_hash(np.full((win.height, win.width, 3), 90, np.uint8))
    calls = {"q": None, "n": 0, "batches": []}

    def queue(self, limit=1000, **q):
        calls["q"] = q; calls["n"] += 1
        if calls["n"] > 1:
            return {"features": []}
        return {"features": [{"type": "Feature", "id": b, "geometry": g.__geo_interface__,
                              "properties": {"id": b, "prio": 0, "requested": True, "force": b == "TESTr0",
                                             "scan": {"img_hash": same, "model": "nrw", "result": "none"} if b in ("TESTr0", "TESTr1") else None}}
                             for b, g in blds.items()]}

    monkeypatch.setattr(pvmap.Client, "queue", queue)
    monkeypatch.setattr(pvmap.Client, "queue_count", lambda self, **q: calls.__setitem__("cq", q) or {"open": {"0": len(blds)}})
    monkeypatch.setattr(pvmap.Client, "send_results", lambda self, items, run=None, model=None: calls["batches"].append([x["id"] for x in items]) or {})
    monkeypatch.setattr(pvmap.Client, "finish", lambda self: {})
    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", fake_detector)
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs2"), fetch_workers=1, pvmap_token="pvm_x")
    j = Job(cfg["jobs_dir"], "sync", {"filter": "requested=true", "requests": True})
    j.run(lambda jj: sync.run(jj, cfg))
    assert j.status == "done", j.error
    assert calls["q"].get("requested") == "true" and "cc" not in calls["q"] and calls["cq"].get("requested") == "true"
    assert len(calls["batches"]) >= 2 and max(len(b) for b in calls["batches"]) <= 10, calls["batches"]
    assert j.counters["unveraendert"] == 1, "TESTr1 unchanged, TESTr0 computed again (force)"


def test_repeat_request_after_retraining(tmp_path, monkeypatch):
    """PV-Map #379: PV-Mapper lists the requests of PV-Map and repeats one with a chosen model, starting the job at once"""
    from pvmapper import pvmap
    monkeypatch.setenv("PVMAPPER_NO_SCHEDULER", "1")
    from fastapi.testclient import TestClient
    from pvmapper.web.app import create_app
    import pvmapper.web.app as webapp
    cfgp = tmp_path / "pvmapper.yml"
    config.save(dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m"), pvmap_token="pvm_x"), str(cfgp))
    app = create_app(str(cfgp))
    started, calls = [], {}
    monkeypatch.setattr(webapp.JobManager, "submit", lambda self, job: started.append(job))
    monkeypatch.setattr(pvmap.Client, "requests", lambda self, limit=20: {"requests": [{"id": "r1", "status": "done", "n": 3, "done": 3}]})
    monkeypatch.setattr(pvmap.Client, "repeat", lambda self, rid, only="all", force=True: calls.update(rid=rid, only=only, force=force) or {"id": "r2", "n": 2})
    c = TestClient(app)
    assert c.get("/api/pvmap/requests").json()["requests"][0]["id"] == "r1"
    r = c.post("/api/pvmap/requests/r1/repeat", json={"only": "pv", "profile": "custom:neu", "start": True}).json()
    assert r["n"] == 2 and calls == {"rid": "r1", "only": "pv", "force": True}
    assert started and started[0].kind == "sync" and started[0].params["filter"] == "requested=true" and started[0].params["profile"] == "custom:neu"


def test_restart_job_with_other_model_and_subset(tmp_path, monkeypatch):
    """"Neu starten…": a new job computes the same buildings again (all / only with PV / only without), with another model;
    "Fortsetzen" stays: it continues the cancelled job and skips what is done"""
    from pvmapper import restart
    gj = tmp_path / "b.geojson"
    cx, cy = 13.40, 52.52
    feats = [{"type": "Feature", "properties": {"id": f"B{i}", "name": f"Schule {i}"},
              "geometry": box(cx + i * 0.001, cy, cx + i * 0.001 + 0.0003, cy + 0.0002).__geo_interface__} for i in range(4)]
    gj.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    jobs = str(tmp_path / "jobs")
    old = Job(jobs, "buildings", {"input": str(gj), "id_field": "id", "profile": "nrw", "cross_check": False})
    import sqlite3
    from pvmapper import building_mode
    db = sqlite3.connect(os.path.join(old.dir, "results.sqlite")); db.execute(building_mode.SCHEMA)
    for i in range(3):   # cancelled after three buildings, one with PV
        db.execute("INSERT INTO results(id,status,has_pv,lon,lat,props,footprint_wkt) VALUES (?,?,?,?,?,?,?)",
                   (f"B{i}", "ok", 1 if i == 1 else 0, cx, cy, json.dumps({"name": f"Schule {i}"}),
                    box(cx + i * 0.001, cy, cx + i * 0.001 + 0.0003, cy + 0.0002).wkt))
    db.commit(); db.close()
    old.status = "cancelled"; old.save()
    j = restart.restart(old, jobs, "custom:neu", "all")
    assert j.kind == "buildings" and j.params["input"] == str(gj) and j.params["profile"] == "custom:neu" and j.params["restart_of"] == old.id
    assert not os.path.exists(os.path.join(j.dir, "results.sqlite")), "a new job: nothing counts as done"
    j2 = restart.restart(old, jobs, None, "pv")
    fc = json.load(open(j2.params["input"])); assert [f["id"] for f in fc["features"]] == ["B1"] and j2.params["profile"] == "nrw"
    assert fc["features"][0]["properties"]["name"] == "Schule 1"
    sync = Job(jobs, "sync", {"input": "pvmapqueue:requested=true", "push": True}); sync.status = "done"
    import shutil; shutil.copy(os.path.join(old.dir, "results.sqlite"), os.path.join(sync.dir, "results.sqlite"))
    j3 = restart.restart(sync, jobs, None, "all")
    assert j3.params["push"] and j3.params["force"] and len(json.load(open(j3.params["input"]))["features"]) == 3
    old.status = "running"
    with pytest.raises(ValueError):
        restart.restart(old, jobs)


def test_recheck_work_list_creates_request(tmp_path, monkeypatch):
    """"Arbeitsliste neu prüfen": a request in PV-Map for the sync filter (only the filter keys), started at once with the chosen model"""
    from pvmapper import pvmap
    monkeypatch.setenv("PVMAPPER_NO_SCHEDULER", "1")
    from fastapi.testclient import TestClient
    from pvmapper.web.app import create_app
    import pvmapper.web.app as webapp
    cfgp = tmp_path / "pvmapper.yml"
    config.save(dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m"), pvmap_token="pvm_x",
                     sync_filter="cc=DE&lau=DE_05314000&recheck_days=30"), str(cfgp))
    app = create_app(str(cfgp))
    started, sent = [], {}
    monkeypatch.setattr(webapp.JobManager, "submit", lambda self, job: started.append(job))
    monkeypatch.setattr(pvmap.Client, "_get", lambda self, path, params, method="GET", body=None: sent.update(path=path, body=body) or {"id": "r9", "n": 1450})
    r = TestClient(app).post("/api/pvmap/requests/from-filter", json={"only": "checked", "profile": "custom:neu"}).json()
    assert r["n"] == 1450 and sent["path"] == "/detect/requests"
    assert sent["body"] == {"filter": {"cc": "DE", "lau": "DE_05314000"}, "only": "checked", "force": True, "label": None}
    assert started[0].params == {"filter": "requested=true", "requests": True, "profile": "custom:neu"}


def test_web_ui_ids_unique_and_assets_versioned(tmp_path, monkeypatch):
    """every id in the page once (a duplicate id left "Arbeitsliste neu prüfen" without function); app.js/style.css carry a version"""
    import re, collections
    monkeypatch.setenv("PVMAPPER_NO_SCHEDULER", "1")
    from fastapi.testclient import TestClient
    from pvmapper.web.app import create_app
    cfgp = tmp_path / "pvmapper.yml"
    config.save(dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m")), str(cfgp))
    html = TestClient(create_app(str(cfgp))).get("/").text
    dupes = [k for k, v in collections.Counter(re.findall(r'\sid="([^"]+)"', html)).items() if v > 1]
    assert not dupes, dupes
    assert re.search(r'/static/app\.js\?v=\d+', html) and re.search(r'/static/style\.css\?v=\d+', html)
    js = open(os.path.join(os.path.dirname(__file__), "..", "pvmapper", "web", "static", "app.js"), encoding="utf-8").read()
    assert '$("#s-sync-redo").onclick' in js


def test_sample_review_marks_false_hits_as_hard_negatives(tmp_path, monkeypatch):
    """"Stichprobe prüfen": random PV hits of a run → dataset; per image a verdict; a false hit becomes a 'no PV' area with label 0;
    the summary gives the share of right hits with a 95 % interval and the causes of the false ones"""
    import sqlite3
    from PIL import Image
    from pvmapper import annotate, building_mode, review
    run = Job(str(tmp_path / "jobs"), "sync", {"input": "pvmapqueue:requested=true", "profile": "nrw"})
    db = sqlite3.connect(os.path.join(run.dir, "results.sqlite")); db.execute(building_mode.SCHEMA)
    for i in range(30):
        db.execute("INSERT INTO results(id,status,has_pv) VALUES (?,?,?)", (f"B{i:02d}", "ok", 1 if i % 3 else 0))
    db.commit(); db.close()
    run.status = "done"; run.counters["pv"] = 20; run.save()
    s1, s2 = review.sample_ids(run.dir, 10, seed=7), review.sample_ids(run.dir, 10, seed=7)
    assert s1 == s2 and len(set(s1)) == 10 and all(int(x[1:]) % 3 for x in s1), "only PV hits, reproducible"
    assert len(review.sample_ids(run.dir, 500, seed=1)) == 20

    d = str(tmp_path / "ds"); os.makedirs(d)
    sq = [[[16, 16], [48, 16], [48, 48], [16, 48]]]
    for i in range(4):
        name = f"b{i}"
        Image.fromarray(np.full((64, 64, 3), 90, np.uint8)).save(os.path.join(d, name + ".jpg"))
        annotate.write_meta(d, {"id": f"B{i}", "name": name, "label": 1, "status": "open"})
        annotate.save_annotation(d, name, sq, None, "open", "model")
    assert review.set_cause(d, "b0", "richtig")["status"] == "done"
    m = review.set_cause(d, "b1", "gaube")
    assert annotate.effective_label(m) == 0 and not m["has_mask"] and m["has_neg"] and m["status"] == "done"
    assert annotate.current_polygons(d, "b1", "neg"), "the detected area is now a hard negative"
    review.set_cause(d, "b2", "schatten"); review.set_cause(d, "b2", "gaube")
    m = review.set_cause(d, "b2", "richtig")   # changed the verdict: the areas are PV again, no hard negative left
    assert m["has_mask"] and not m["has_neg"] and annotate.effective_label(m) == 1
    review.set_cause(d, "b2", "schatten")
    assert annotate.current_polygons(d, "b2", "neg") and not annotate.current_polygons(d, "b2")
    assert review.set_cause(d, "b3", "teilweise")["status"] == "open"
    with pytest.raises(ValueError):
        review.set_cause(d, "b0", "egal")
    s = review.summary(d)
    assert s["reviewed"] == 4 and s["correct"] == 2 and s["precision"] == 0.5 and s["ci95"][0] < 0.5 < s["ci95"][1]
    c = {x["cause"]: x for x in s["by_cause"]}
    assert c["gaube"]["n"] == 1 and c["gaube"]["share_of_wrong"] == 0.5 and c["richtig"]["share_of_wrong"] is None

    # the web route makes a dataset job from the run
    monkeypatch.setenv("PVMAPPER_NO_SCHEDULER", "1")
    from fastapi.testclient import TestClient
    from pvmapper.web.app import create_app
    import pvmapper.web.app as webapp
    cfgp = tmp_path / "pvmapper.yml"
    config.save(dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "m")), str(cfgp))
    app = create_app(str(cfgp)); started = []
    monkeypatch.setattr(webapp.JobManager, "submit", lambda self, job: started.append(job))
    r = TestClient(app).post(f"/api/jobs/{run.id}/sample", json={"n": 5, "seed": 3})
    assert r.status_code == 200, r.text
    p = started[0].params
    assert started[0].kind == "train" and p["sample"] and p["prepare_only"] and p["from_job"] == run.id and len(p["ids"]) == 5 and p["profile"] == "nrw"


def test_cross_check_images_for_berlin_hamburg_saxony():
    """second flights for the cross-check outside NRW (checked live 18.11.2026): every alt exists, same CRS as its primary source"""
    cat = sources.Catalog()
    for sid, n in (("de-nw", 3), ("de-be", 2), ("de-hh", 2), ("de-sn", 1)):
        src = cat.sources[sid]
        assert len(src.alt) == n, sid
        for a in src.alt:
            assert a in cat.sources and cat.sources[a].crs == src.crs and cat.sources[a].native_resolution_m <= 0.2, (sid, a)
    assert cat.sources["de-hh-2022"].extra_params == {"TIME": "2022"}


class _Conv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__(); self.conv = nn.Conv2d(cin, cout, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


class TinyCls4(nn.Module):
    """stand-in with the attribute path of InceptionV3's first convolution (widened for the infrared)"""
    def __init__(self):
        super().__init__()
        self.Conv2d_1a_3x3 = _Conv(3, 4)
        self.Mixed_7a = nn.Conv2d(4, 4, 3, padding=1)
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(torch.relu(self.Mixed_7a(torch.relu(self.Conv2d_1a_3x3(x)))).mean(dim=(2, 3)))


class TinySeg4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module(); self.backbone.conv1 = nn.Conv2d(3, 1, 1)
        self.classifier = nn.Conv2d(1, 1, 1)

    def forward(self, x):
        return {"out": (x[:, 2:3] > 0.8).float() * 20 - 10 + 0.01 * self.classifier(self.backbone.conv1(x))}


def test_training_with_infrared_and_test_part(tmp_path, monkeypatch):
    """dataset with the near infrared and a fixed test part; training with channels=rgbn widens the networks, the test part is
    neither trained on nor used for the threshold, and the saved profile has 4 channels"""
    from pvmapper import training
    rng = np.random.default_rng(1)
    feats = []
    for i in range(80):
        lab = i % 2
        x0, y0 = 13.0 + i * 0.002, 52.0
        g = box(x0, y0, x0 + 0.0002, y0 + 0.00015)
        pv = box(x0 + 0.00005, y0 + 0.00004, x0 + 0.00012, y0 + 0.0001) if lab else None
        feats.append({"type": "Feature", "id": f"b{i}", "geometry": g.__geo_interface__,
                      "properties": {"label": lab, "label_kind": "pos_high" if lab else "neg_high", "sub": "Education",
                                     "size_bin": "10-30" if lab else "none", "pv_geometry": pv.__geo_interface__ if pv is not None else None}})
    lf = tmp_path / "labels.geojson"
    lf.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))

    class FakeSrc:
        id = "fake"; nir_layer = "nir"
        def fetch_nir(self, win):
            return np.full((win.height, win.width), 30, np.uint8)

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = rng.integers(70, 110, (win.height, win.width, 3)).astype(np.uint8)
        if int(round((geom.centroid.x - 13.0) / 0.002)) % 2:
            h, w = img.shape[:2]
            img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (40, 120, 250)
        return img, win, FakeSrc()

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", lambda cfg, profile_id=None: inference.Detector(fake_profile(), TinyCls4(), TinySeg4(), "cpu", batch_size=8, overlap=0.0))
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), model_dir=str(tmp_path / "models"), fetch_workers=2)
    prep = Job(cfg["jobs_dir"], "train", {"labels_file": str(lf), "prepare_only": True, "split3": True, "val_share": 0.25, "test_share": 0.25})
    prep.run(lambda j: training.run(j, cfg))
    assert prep.status == "done", prep.error
    from pvmapper import annotate
    items = annotate.list_items(annotate.ds_dir(prep.dir))
    assert all(m["has_nir"] for m in items) and {m["split"] for m in items} == {"train", "val", "test"}
    assert all(m["val"] == (m["split"] == "val") for m in items)
    tj = Job(cfg["jobs_dir"], "train", {"dataset_from": prep.id, "epochs": 2, "seg_epochs": 1, "min_seg_samples": 3, "channels": "rgbn",
                                         "save_anyway": True, "name": "TEST rgbn", "lr": 2e-2, "auto_negatives": False})
    tj.run(lambda j: training.run(j, cfg))
    assert tj.status == "done", tj.error
    rep = json.load(open(os.path.join(tj.dir, "report.json"), encoding="utf-8"))
    n_test = sum(1 for m in items if m["split"] == "test")
    assert rep["test"]["n"] == n_test and rep["n_val"] == sum(1 for m in items if m["split"] == "val")
    assert rep["n_train"] == len(items) - n_test - rep["n_val"]
    log = "\n".join(tj.log_lines if hasattr(tj, "log_lines") else [str(x) for x in tj.as_dict().get("log", [])])
    assert "Infrarot-Kanal" in log and "Testteil" in log
    p = models.custom_profiles(cfg["model_dir"])["custom:test_rgbn"]
    assert p.channels == 4 and len(p.norm_mean) == 4


def test_register_guided_segments_what_the_classifier_misses(tmp_path, monkeypatch):
    """a building where PV-Map's register knows PV is segmented whole, even if the classifier scores it low (Kepler school
    Ibbenbüren, 02.12.2026: modules on green roofs at 0.04); the find is flagged as a training example. Without the register
    hint the classifier's gate stays."""
    cx, cy = 13.40, 52.52
    b1 = box(cx, cy, cx + 0.0003, cy + 0.0002)
    b2 = box(cx + 0.001, cy, cx + 0.0013, cy + 0.0002)
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": b1.__geo_interface__, "properties": {"id": "reg", "pv_conf": "register"}},
        {"type": "Feature", "geometry": b2.__geo_interface__, "properties": {"id": "plain"}},
        {"type": "Feature", "geometry": box(cx + 0.002, cy, cx + 0.0023, cy + 0.0002).__geo_interface__,
         "properties": {"id": "wing", "pv_near": True}}]}          # the register PV sits on the neighbour (campus)
    inp = tmp_path / "in.geojson"
    inp.write_text(json.dumps(fc))

    class FakeSrc:
        id = "fake"

    def fake_fetch(cat, geom, res, buf, sel, min_px=0, snap_px=1, max_blank=0.5):
        win = geo.window_around(geom, "EPSG:25833", res, buf, min_px)
        img = np.full((win.height, win.width, 3), 90, np.uint8)
        h, w = img.shape[:2]
        img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = (40, 120, 250)     # modules on every roof
        return img, win, FakeSrc()

    class LowCls(nn.Module):                                       # the classifier misses every patch (score ≈ 0.04)
        def forward(self, x):
            return torch.stack([torch.zeros(x.shape[0]), torch.full((x.shape[0],), -3.2)], 1)

    monkeypatch.setattr(sources, "fetch_for_geometry", fake_fetch)
    monkeypatch.setattr(runtime, "detector", lambda *a, **k: inference.Detector(fake_profile(), LowCls(), BrightSeg(), "cpu",
                                                                                batch_size=8, overlap=0.25, neighbor_factor=0.2))
    cfg = dict(config.DEFAULTS, jobs_dir=str(tmp_path / "jobs"), fetch_workers=2, typology=False, cross_check=False)
    job = Job(cfg["jobs_dir"], "buildings", {"input": str(inp)})
    job.run(lambda j: building_mode.run(j, cfg))
    assert job.status == "done", job.error
    import sqlite3
    R = {r[0]: r[1:] for r in sqlite3.connect(os.path.join(job.dir, "results.sqlite")).execute("SELECT id,status,guided,max_prob FROM results")}
    assert R["reg"][0] == "pv" and R["reg"][1] == 1 and R["reg"][2] < 0.1, R
    assert R["plain"][0] == "kein_pv" and not R["plain"][1], "without the register the classifier's gate stays"
    assert R["wing"][0] == "pv" and R["wing"][1] == 1, "a neighbour's register PV leads as well"
    assert job.counters["register_gefuehrt_gefunden"] == 2
    # switched off: the register no longer leads
    job2 = Job(cfg["jobs_dir"], "buildings", {"input": str(inp)})
    job2.run(lambda j: building_mode.run(j, dict(cfg, register_guided=False)))
    R2 = {r[0]: r[1] for r in sqlite3.connect(os.path.join(job2.dir, "results.sqlite")).execute("SELECT id,status FROM results")}
    assert R2 == {"reg": "kein_pv", "plain": "kein_pv", "wing": "kein_pv"}
