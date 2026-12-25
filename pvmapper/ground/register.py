"""Registers for ground-mounted PV (docs/freiflaechen.md, decision 18.11.2026).

- MaStR (DE, Gesamtdatenexport, dl-de/by-2-0): solar units on open land ("Freifläche") with coordinates, gross capacity
  (modules, DC) and net capacity (inverters, AC). Matched to the fences; used to calibrate the density table (MWp/ha) with
  safeguards against wrong entries: unambiguous matches only, plausibility limits, median and quartiles, hold-out test.
- MIOZE (PL, URE register of small installations up to 1 MW, api.ure.gov.pl): place name and AC capacity, no coordinates.
  Place → centre from the OSM extract of the region; used to show where registered capacity has no known fence nearby
  (search priority), never as a capacity of a fence.
"""

from __future__ import annotations

import glob
import io
import json
import os
import re
import statistics
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

import requests

from . import inventory

UA = "pvmapper/1.0 (+https://github.com/chri6o/deeppvmapper)"
MASTR_PAGE = "https://www.marktstammdatenregister.de/MaStR/Datendownload"
MIOZE_URL = "https://api.ure.gov.pl/api/MIOZERegistry/XML"
# generation licences (> 1 MW): list as JSON, the plant (kind, capacity, place) only in each decision's PDF – the URE API is
# free and may be reused (terms on rejestry.ure.gov.pl, 23.12.2026)
KONCESJE_URL = "https://api.ure.gov.pl/api/ConcessionOtherFuel?RodzajKoncesji=WEE"
DENSITY_LIMITS = (0.2, 2.0)        # MWp/ha outside → register entry or fence implausible, not used for calibration
YEAR_BINS = [(None, 2011), (2012, 2018), (2019, 2021), (2022, None)]


_FOLD = str.maketrans({"ł": "l", "Ł": "l", "ø": "o", "Ø": "o", "đ": "d", "Đ": "d", "ß": "ss"})   # no NFKD decomposition


def norm(s: str | None) -> str:
    s = unicodedata.normalize("NFKD", (s or "").translate(_FOLD).lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _num(v):
    try:
        return float(str(v).replace(",", "."))
    except (TypeError, ValueError):
        return None


# -- MIOZE (PL) --------------------------------------------------------------------------------------------------------

def parse_mioze(data: bytes, area: str) -> list[dict]:
    """PV installations (RodzajInstalacji PV*) of one voivodeship"""
    out = []
    want = norm(area)
    for _, el in ET.iterparse(io.BytesIO(data)):
        if el.tag != "MIOZERegistry":
            continue
        r = {c.tag: (c.text or "").strip() for c in el}
        el.clear()
        if not r.get("RodzajInstalacji", "").startswith("PV") or norm(r.get("WojewodztwoInstalacji")) != want:
            continue
        mw = _num(r.get("MocEEInstalacji"))
        out.append({"unit_id": f"{r.get('DKN')}-{r.get('IdInstalacji') or 1}", "name": r.get("Nazwa", "").strip(),
                    "ort": r.get("MiejscowoscInstalacji"), "netto_kw": mw * 1000 if mw is not None else None,
                    "start_date": (r.get("DataRozpoczeciaDzialalnosci") or "")[:10] or None,
                    "attrs": {"nr_wpisu": r.get("NrWpisu"), "rodzaj": r.get("RodzajInstalacji"), "nip": r.get("Nip") or r.get("NIP"),
                              "wpis": (r.get("DataWpisu") or "")[:10] or None}})
    return out


def places(pbf: str, d: str) -> dict[str, list]:
    """normalised place name → [(lon, lat, place type)] from the OSM extract (cities, towns, villages, hamlets)"""
    js = os.path.join(d, "places.geojsonseq")
    pp = os.path.join(d, "places.osm.pbf")
    inventory.osmium("tags-filter", pbf, "n/place=city,town,village,hamlet,suburb,isolated_dwelling", "-o", pp, "--overwrite")
    inventory.osmium("export", pp, "-f", "geojsonseq", "--geometry-types=point", "-o", js, "--overwrite")
    out: dict[str, list] = {}
    with open(js) as f:
        for ln in f:
            ln = ln.strip().lstrip("\x1e")
            if not ln:
                continue
            ft = json.loads(ln)
            p = ft.get("properties") or {}
            if p.get("name"):
                x, y = ft["geometry"]["coordinates"][:2]
                out.setdefault(norm(p["name"]), []).append((x, y, p.get("place")))
    return out


RANK = {"city": 0, "town": 1, "village": 2, "suburb": 3, "hamlet": 4, "isolated_dwelling": 5}


def locate(units: list[dict], pl: dict[str, list]) -> dict:
    """place centre per unit: unique name → 'ort'; several places of that name → the one of the highest rank if unique,
    else 'mehrdeutig' (no point: better no search hint than a wrong one)"""
    n = {"ort": 0, "mehrdeutig": 0, "fehlt": 0}
    for u in units:
        cand = pl.get(norm(u["ort"])) or []
        if not cand:
            u["geom_kind"], u["lonlat"] = "fehlt", None
        elif len(cand) == 1:
            u["geom_kind"], u["lonlat"] = "ort", cand[0][:2]
        else:
            best = min(RANK.get(c[2], 9) for c in cand)
            top = [c for c in cand if RANK.get(c[2], 9) == best]
            u["geom_kind"], u["lonlat"] = ("ort", top[0][:2]) if len(top) == 1 else ("mehrdeutig", None)
        n[u["geom_kind"]] += 1
    return n


# -- MaStR (DE) --------------------------------------------------------------------------------------------------------

def mastr_url(session=None) -> str:
    s = session or requests
    r = s.get(MASTR_PAGE, headers={"User-Agent": UA}, timeout=60)
    r.raise_for_status()
    urls = re.findall(r"https?://[^\"']+/Gesamtdatenexport_\d{8}_[\d.]+\.zip", r.text)
    if not urls:
        raise RuntimeError("MaStR: Link zum Gesamtdatenexport nicht gefunden")
    return max(set(urls), key=lambda u: re.search(r"_(\d{8})_", u).group(1))      # newest date, not the quarterly 'Stichtag' file


def _xml_records(fh, tag: str):
    for _, el in ET.iterparse(fh):
        if el.tag == tag:
            yield {c.tag: (c.text or "").strip() for c in el}
            el.clear()


def catalog(z: zipfile.ZipFile) -> dict[str, str]:
    name = next(n for n in z.namelist() if n.lower().startswith("katalogwerte"))
    with z.open(name) as fh:
        return {r.get("Id"): r.get("Wert", "") for r in _xml_records(fh, "Katalogwert")}


def parse_mastr(zip_path: str, area: str, log=print) -> list[dict]:
    """solar units on open land in one federal state, in operation or temporarily shut down"""
    out = []
    with zipfile.ZipFile(zip_path) as z:
        kat = catalog(z)
        files = sorted(n for n in z.namelist() if re.match(r"EinheitenSolar(_\d+)?\.xml$", n))
        for i, name in enumerate(files):
            with z.open(name) as fh:
                for r in _xml_records(fh, "EinheitSolar"):
                    if kat.get(r.get("Bundesland")) != area:
                        continue
                    lage = kat.get(r.get("ArtDerSolaranlage") or r.get("Lage"), "")      # 852 = Freiflächensolaranlage
                    if "Freifl" not in lage:
                        continue
                    status = kat.get(r.get("EinheitBetriebsstatus"), "")
                    if status not in ("In Betrieb", "Vorübergehend stillgelegt"):
                        continue
                    lon, lat = _num(r.get("Laengengrad")), _num(r.get("Breitengrad"))
                    out.append({"unit_id": r.get("EinheitMastrNummer"), "name": r.get("NameStromerzeugungseinheit"),
                                "ort": r.get("Gemeinde") or r.get("Ort"), "brutto_kw": _num(r.get("Bruttoleistung")),
                                "netto_kw": _num(r.get("Nettonennleistung")),
                                "start_date": (r.get("Inbetriebnahmedatum") or "")[:10] or None,
                                "lonlat": (lon, lat) if lon and lat else None, "geom_kind": "einheit" if lon and lat else "fehlt",
                                "attrs": {k: v for k, v in {"art": lage, "status": status, "module": _num(r.get("AnzahlModule")),
                                                            "wr_kw": _num(r.get("ZugeordneteWirkleistungWechselrichter")),
                                                            "landkreis": r.get("Landkreis"),
                                                            "ausrichtung": kat.get(r.get("Hauptausrichtung")),
                                                            "neigung": kat.get(r.get("HauptausrichtungNeigungswinkel"))}.items() if v}})
            log(f"MaStR: {name} gelesen ({i + 1}/{len(files)}), bisher {len(out)} Freiflächen-Einheiten in {area}")
    return out


# -- store and match ---------------------------------------------------------------------------------------------------

def save(con, source: str, region: str, units: list[dict]) -> int:
    with con.transaction():
        con.execute("DELETE FROM ground_register WHERE source = %s AND region = %s", [source, region])
        for u in units:
            ll = u.get("lonlat")
            con.execute(
                "INSERT INTO ground_register (source, unit_id, region, name, ort, geom, geom_kind, brutto_kw, netto_kw, start_date, attrs) "
                "VALUES (%s,%s,%s,%s,%s, CASE WHEN %s::float8 IS NULL THEN NULL ELSE ST_SetSRID(ST_MakePoint(%s,%s),4326) END, "
                "%s,%s,%s,%s,%s::jsonb) ON CONFLICT (source, unit_id) DO UPDATE SET region = EXCLUDED.region, geom = EXCLUDED.geom, "
                "geom_kind = EXCLUDED.geom_kind, brutto_kw = EXCLUDED.brutto_kw, netto_kw = EXCLUDED.netto_kw, attrs = EXCLUDED.attrs",
                [source, u["unit_id"], region, u.get("name"), u.get("ort"), ll[0] if ll else None, ll[0] if ll else None,
                 ll[1] if ll else None, u.get("geom_kind"), u.get("brutto_kw"), u.get("netto_kw"), u.get("start_date"),
                 json.dumps(u.get("attrs") or {}, ensure_ascii=False)])
    return len(units)


def match_mastr(con, region: str, max_m: float = 300, gap_m: float = 100) -> dict:
    """unit → fence: the point inside exactly one fence; else the nearest fence within `max_m` if the next one is at least
    `gap_m` farther (or there is no other). 20.12.2026: with 'only fence within 100 m' 550 units (1.55 GW) stayed unmatched in
    Brandenburg – 428 MW at 100–300 m from a fence (MaStR coordinates beside the field) and 348 MW beside several fences."""
    con.execute("DELETE FROM ground_register_match WHERE source = 'mastr' AND unit_id IN "
                "(SELECT unit_id FROM ground_register WHERE source = 'mastr' AND region = %s)", [region])
    con.execute("""
      INSERT INTO ground_register_match (source, unit_id, fid, dist_m)
      SELECT 'mastr', unit_id, ids[1], ds[1] FROM (
        SELECT r.unit_id, array_agg(f.id ORDER BY f.d) ids, array_agg(f.d ORDER BY f.d) ds, count(*) FILTER (WHERE f.d = 0) inside
        FROM ground_register r
        JOIN LATERAL (SELECT f.id, ST_Distance(f.geom_zaun::geography, r.geom::geography) d FROM freiflaeche f
                      WHERE f.region = %s AND f.pruefstatus <> 'verworfen' AND f.geom_zaun && ST_Expand(r.geom, 0.006)
                        AND ST_DWithin(f.geom_zaun::geography, r.geom::geography, %s)) f ON TRUE
        WHERE r.source = 'mastr' AND r.region = %s AND r.geom IS NOT NULL
        GROUP BY r.unit_id) c
      WHERE inside = 1 OR (inside = 0 AND (cardinality(ds) = 1 OR ds[2] - ds[1] >= %s))""", [region, max_m, region, gap_m])
    n = con.execute("SELECT count(*), count(DISTINCT fid) FROM ground_register_match m JOIN ground_register r USING (source, unit_id) "
                    "WHERE r.region = %s AND m.source = 'mastr'", [region]).fetchone()
    tot = con.execute("SELECT count(*) FROM ground_register WHERE source = 'mastr' AND region = %s AND geom IS NOT NULL", [region]).fetchone()[0]
    return {"einheiten": tot, "zugeordnet": n[0], "flaechen": n[1]}


NEAR_SQL = ("EXISTS (SELECT 1 FROM ground_register r WHERE r.source = 'mastr' AND r.geom IS NOT NULL "
            "AND r.geom && ST_Expand(freiflaeche.geom_zaun, 0.002) AND ST_DWithin(freiflaeche.geom_zaun::geography, r.geom::geography, {m})"
            "{date})")
CONFIRM_M = 20      # unit inside or ≤ 20 m: 23 of 36 such finds confirmed by hand, the 13 rejected mostly built after the
                    # orthophoto; at 20–100 m only 10 of 16 (Brandenburg, 30.11.2026) → no automatic confirmation there


def auto_confirm(con, region: str) -> int:
    """candidates of the coarse search with a MaStR unit on open land inside or ≤ CONFIRM_M, in operation before the month
    they were first seen in → 'gegenprobe_bestaetigt' (decision Christoph 30.11.2026). Hand reviews are never touched."""
    near = NEAR_SQL.format(m=CONFIRM_M, date=" AND r.start_date <= freiflaeche.first_seen + interval '1 month'")
    entry = json.dumps([{"aktion": "confirm", "von": "mastr", "neu": {"pruefstatus": "gegenprobe_bestaetigt"},
                         "notiz": f"MaStR-Freiflächeneinheit ≤ {CONFIRM_M} m, in Betrieb vor dem Suchfenster"}], ensure_ascii=False)
    return con.execute(f"""
      UPDATE freiflaeche SET pruefstatus = 'gegenprobe_bestaetigt', updated_at = now(),
             historie = historie || jsonb_set(%s::jsonb, '{{0,zeit}}', to_jsonb(now()::text))
      WHERE region = %s AND herkunft = 'suche' AND pruefstatus = 'kandidat' AND {near}""", [entry, region]).rowcount


REJECT_REOPEN = ("manuell:keine_pv", "manuell:acker", "manuell:wiese", "manuell:brache")
REJECT_M, REJECT_SINCE = 100, "2024-01-01"


def confirm_rejected(con, region: str, m: int = REJECT_M, since: str = REJECT_SINCE) -> int:
    """finds of the search rejected by hand as no PV / field / meadow / fallow with a MaStR open-land unit ≤ m in operation since
    `since` → 'gegenprobe_bestaetigt' (decision Christoph 20.12.2026: 30 such finds with 371 MW of 2026 in Brandenburg, rejected on
    orthophotos older than the plant). The first decision stays in quellen.erstpruefung and in historie."""
    near = NEAR_SQL.format(m=m, date=" AND r.start_date >= %s::date")
    entry = json.dumps([{"aktion": "confirm", "von": "mastr", "neu": {"pruefstatus": "gegenprobe_bestaetigt"},
                         "notiz": f"MaStR-Freiflächeneinheit ≤ {m} m, Inbetriebnahme ab {since[:4]}: Handverwurf aufgehoben"}],
                       ensure_ascii=False)
    return con.execute(f"""
      UPDATE freiflaeche SET pruefstatus = 'gegenprobe_bestaetigt', updated_at = now(),
             quellen = quellen || jsonb_build_object('erstpruefung', jsonb_build_object('status', pruefstatus, 'grund', verwurf_grund)),
             verwurf_grund = NULL,
             historie = historie || jsonb_set(%s::jsonb, '{{0,zeit}}', to_jsonb(now()::text))
      WHERE region = %s AND herkunft = 'suche' AND pruefstatus = 'verworfen' AND verwurf_grund = ANY(%s) AND {near}""",
                       [entry, region, list(REJECT_REOPEN), since]).rowcount


def nearest_units(con, ids: list[str], max_m: float = 300) -> dict[str, dict]:
    """per area: the nearest MaStR units on open land ≤ max_m (sum of kW, earliest and latest commissioning, distance) – a hint
    in the review panel; the orthophoto is often older than a plant from 2025/26 (Brandenburg: most finds rejected as 'no PV'
    despite a unit inside were built after the photo)"""
    if not ids:
        return {}
    rows = con.execute("""
      SELECT f.id, count(r.*), round(sum(r.brutto_kw)), min(r.start_date), max(r.start_date), round(min(ST_Distance(f.geom_zaun::geography, r.geom::geography)))
      FROM freiflaeche f JOIN ground_register r ON r.source = 'mastr' AND r.geom IS NOT NULL AND r.geom && ST_Expand(f.geom_zaun, 0.005)
        AND ST_DWithin(f.geom_zaun::geography, r.geom::geography, %s)
      WHERE f.id = ANY(%s) GROUP BY f.id""", [max_m, ids]).fetchall()
    return {i: {"n": n, "kw": kw, "von": a.isoformat() if a else None, "bis": b.isoformat() if b else None, "abstand_m": d}
            for i, n, kw, a, b, d in rows}


def place_units(con, ids: list[str]) -> dict[str, dict]:
    """per area: the Polish register entries matched by place (MIOZE, licences) – shown in the review panel like the MaStR
    hint: source, count, summed capacity (AC), operator, earliest start, distance of the place centre"""
    if not ids:
        return {}
    rows = con.execute("""
      SELECT m.fid, r.source, count(*), round(sum(r.netto_kw)), min(r.start_date), min(r.name), round(min(m.dist_m)), count(DISTINCT r.attrs->>'nip')
      FROM ground_register_match m JOIN ground_register r USING (source, unit_id)
      WHERE m.fid = ANY(%s) AND r.source IN ('mioze', 'koncesja') GROUP BY m.fid, r.source""", [ids]).fetchall()
    out: dict[str, dict] = {}
    for fid, src, n, kw, von, name, d, nips in rows:
        e = out.setdefault(fid, {"n": 0, "kw": 0, "quellen": [], "von": None, "name": None, "betreiber": 0, "abstand_ort_m": d})
        e["n"] += n
        e["kw"] += kw or 0
        e["quellen"].append("MIOZE" if src == "mioze" else "Konzession")
        e["von"] = min(x for x in (e["von"], von.isoformat() if von else None) if x) if (e["von"] or von) else None
        e["name"] = e["name"] or name
        e["betreiber"] += nips
    return out


def pairs(con, region: str) -> list[dict]:
    """fences with matched MaStR units: gross capacity (DC) summed per fence, first commissioning year"""
    rows = con.execute("""
      SELECT f.id, f.typ, f.flaeche_zaun_m2, f.split, sum(r.brutto_kw), sum(r.netto_kw), min(r.start_date), count(*)
      FROM ground_register_match m JOIN ground_register r USING (source, unit_id) JOIN freiflaeche f ON f.id = m.fid
      WHERE m.source = 'mastr' AND f.region = %s GROUP BY f.id, f.typ, f.flaeche_zaun_m2, f.split""", [region]).fetchall()
    return [{"id": a, "typ": b, "ha": (c or 0) / 1e4, "split": d, "brutto_kw": e, "netto_kw": f_, "year": g.year if g else None,
             "units": h} for a, b, c, d, e, f_, g, h in rows]


def _bin(year):
    for lo, hi in YEAR_BINS:
        if (lo is None or (year or 0) >= lo) and (hi is None or (year or 9999) <= hi):
            return f"{lo or ''}-{hi or ''}"
    return "?"


def calibrate(ps: list[dict], min_n: int = 5) -> dict:
    """density (MWp/ha) per year bin from train pairs: median and quartiles; plausibility limits; evaluated on the test pairs"""
    good = [p for p in ps if p["brutto_kw"] and p["ha"] > 0 and DENSITY_LIMITS[0] <= p["brutto_kw"] / 1000 / p["ha"] <= DENSITY_LIMITS[1]]
    train = [p for p in good if p["split"] != "test"]
    bins: dict[str, list] = {}
    for p in train:
        bins.setdefault(_bin(p["year"]), []).append(p["brutto_kw"] / 1000 / p["ha"])
    table = {}
    for b, v in bins.items():
        if len(v) >= min_n:
            q = statistics.quantiles(v, n=4) if len(v) >= 4 else [min(v), statistics.median(v), max(v)]
            table[b] = {"median": round(statistics.median(v), 3), "range": [round(q[0], 3), round(q[2], 3)], "n": len(v)}
    return {"table": table, "paare": len(ps), "plausibel": len(good), "train": len(train), "verworfen_unplausibel": len(ps) - len(good)}


def lookup(cal: dict, year) -> tuple[float, float] | None:
    hit = (cal or {}).get("table", {}).get(_bin(year))
    return tuple(hit["range"]) if hit else None


def evaluate(ps: list[dict], cal: dict, c: dict, tconf) -> dict:
    """test pairs: median relative error of the range centre and share inside the range, start values vs calibrated"""
    from . import capacity
    test = [p for p in ps if p["split"] == "test" and p["brutto_kw"] and p["ha"] > 0]
    res = {}
    for label, use in (("startwerte", None), ("kalibriert", cal)):
        errs, inside = [], 0
        for p in test:
            d = (lookup(use, p["year"]) if use else None) or capacity.density(p["typ"], p["year"], c)
            lo, hi = p["ha"] * d[0] * 1000, p["ha"] * d[1] * 1000
            errs.append(((lo + hi) / 2 - p["brutto_kw"]) / p["brutto_kw"])
            inside += lo <= p["brutto_kw"] <= hi
        if errs:
            res[label] = {"n": len(errs), "median_fehler": round(statistics.median(errs), 3),
                          "median_abs_fehler": round(statistics.median(abs(e) for e in errs), 3), "in_spanne": inside}
    return res


def gaps(con, region: str, radius_m: float = 3000, min_kw: float = 500) -> list[dict]:
    """MIOZE: registered PV capacity per place vs known/candidate fences within `radius_m` (search priority, PL)"""
    rows = con.execute("""
      SELECT r.ort, ST_X(r.geom), ST_Y(r.geom), count(*), sum(r.netto_kw),
             (SELECT count(*) FROM freiflaeche f WHERE f.region = %s AND f.pruefstatus <> 'verworfen'
                AND ST_DWithin(f.geom_zaun::geography, r.geom::geography, %s)) AS bekannt
      FROM ground_register r WHERE r.source = 'mioze' AND r.region = %s AND r.geom IS NOT NULL AND r.netto_kw >= %s
      GROUP BY r.ort, r.geom ORDER BY 5 DESC""", [region, radius_m, region, min_kw]).fetchall()
    return [{"ort": o, "lon": x, "lat": y, "anlagen": n, "kw_ac": kw, "flaechen_in_der_naehe": b, "luecke": max(0, n - b)}
            for o, x, y, n, kw, b in rows]


def get_retry(session, url: str, timeout: float = 180, tries: int = 4, wait: float = 15, sleep=None):
    """GET with a few retries and growing pauses: the URE server drops connections now and then (SSL EOF at 02:33 on
    24.12.2026 failed all 16 Polish register jobs at once) and answers 429 when asked too often (25.12.2026); then we wait
    as long as it says (Retry-After, at most 10 minutes) or at least 2 minutes"""
    import time
    sleep = sleep or time.sleep
    r = None
    for k in range(tries):
        try:
            r = session.get(url, headers={"User-Agent": UA}, timeout=timeout)
            if r.status_code == 429:
                ra = (r.headers or {}).get("Retry-After")
                sleep(min(float(ra), 600) if ra and str(ra).isdigit() else 120 * (k + 1))
                continue
            if r.status_code < 500:
                return r
        except requests.RequestException:
            if k == tries - 1:
                raise
        sleep(wait * (k + 1))
    return r


def cached_get(cache: str, name: str, url: str, max_age_h: float = 20, session=None, get=None) -> bytes:
    """a whole-register download shared by all regions of one run: 16 voivodeship jobs asking for the same MIOZE file
    within minutes made the URE server answer 429 (25.12.2026)"""
    import time
    os.makedirs(cache, exist_ok=True)
    f = os.path.join(cache, name)
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < max_age_h * 3600:
        return open(f, "rb").read()
    r = (get or get_retry)(session or requests.Session(), url)
    r.raise_for_status()
    open(f + ".part", "wb").write(r.content)
    os.replace(f + ".part", f)
    return r.content


# -- generation licences > 1 MW (PL) -------------------------------------------------------------------------------------

_WOJ = r"wojew[oó]dztw\w*\s+([a-ząćęłńóśźż]+(?:\s*[–-]\s*[a-ząćęłńóśźż]+)?)"


def koncesja_plants(text: str) -> list[dict]:
    """the plants of one licence decision: [{rodzaj (PVA, WIL, …), mw, ort, gmina, powiat, woj}] from section 1
    ("Przedmiot i zakres działalności"); PV also where no code is given but the words say photovoltaic"""
    t = re.sub(r"\s+", " ", text)
    a = re.search(r"PRZEDMIOT I ZAKRES", t, re.I)
    if a:
        t = t[a.end():]
        b = re.search(r"\b2\.\s*WARUNKI", t, re.I)
        t = t[: b.start()] if b else t[:4000]
    parts = re.split(r"\((PV[A-Z]?|WI[A-Z]|WO[A-Z]|BG[A-Z]|BM[A-Z]|SSP|[A-Z]{3})\)", t)
    chunks = [(parts[i], parts[i + 1]) for i in range(1, len(parts) - 1, 2)] or [("PVA" if re.search(r"fotowolt|słoneczn", t, re.I) else "", t)]
    out = []
    for code, c in chunks:
        m = re.search(r"(?:mocy zainstalowanej|zainstalowanej mocy)(?:\s+elektrycznej)?\s+(\d[\d\s]*(?:[,.]\d+)?)\s*MW", c)
        if not m:
            continue
        loc = re.search(r"miejscowo\w+\s+(.+?)(?:,|\s+i\s+|;)", c)
        gm = re.search(r"gmin\w*\s+([^,;]+)", c)
        pw = re.search(r"powiat\w*\s+([^,;]+)", c)
        wj = re.search(_WOJ, c)
        if not code and re.search(r"fotowolt|słoneczn", c, re.I):
            code = "PVA"
        out.append({"rodzaj": code, "mw": _num(re.sub(r"\s", "", m.group(1))), "ort": loc.group(1).strip() if loc else None,
                    "gmina": gm.group(1).strip() if gm else None, "powiat": pw.group(1).strip() if pw else None,
                    "woj": _voivodeship(wj.group(1)) if wj else None})
    return out


_VOIV = ["dolnośląskie", "kujawsko-pomorskie", "lubelskie", "lubuskie", "łódzkie", "małopolskie", "mazowieckie", "opolskie",
         "podkarpackie", "podlaskie", "pomorskie", "śląskie", "świętokrzyskie", "warmińsko-mazurskie", "wielkopolskie",
         "zachodniopomorskie"]


def _voivodeship(s: str) -> str | None:
    """the voivodeship's name in its standard form: decisions also write 'w województwie dolnośląskim', 'kujawsko – pomorskie'"""
    t = norm(re.sub(r"\s*[–-]\s*", "-", s))
    for v in sorted(_VOIV, key=len, reverse=True):              # 'pomorskie' would also start 'zachodniopomorskie'
        n = norm(v)
        if t.startswith(n[:-2]) or t == n:
            return v
    return None


def pdf_text(path: str) -> str:
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages[:4])


def koncesje(cache: str, log=print, session=None, pause: float = 3) -> list[dict]:
    """all generation licences with their PV plants, PDFs and parsed plants cached in `cache` (only new decisions are
    fetched, one at a time); one entry per plant: licence fields + koncesja_plants()"""
    import time
    os.makedirs(os.path.join(cache, "pdf"), exist_ok=True)
    s = session or requests.Session()
    lst = json.loads(cached_get(cache, "koncesje.json", KONCESJE_URL, session=s))
    pj = os.path.join(cache, "koncesje_parsed.json")
    parsed = json.load(open(pj)) if os.path.exists(pj) else {}
    new = failed = 0
    for x in lst:
        u = x.get("plik")
        if not u:
            continue
        key = u.rsplit("/", 1)[-1]
        if key in parsed:
            continue
        f = os.path.join(cache, "pdf", key + ".pdf")
        if not os.path.exists(f):
            if failed >= 20:                                            # server unwell: keep what we have, next run goes on
                continue
            try:
                r = get_retry(s, u, timeout=120, tries=3)
            except requests.RequestException as e:
                failed += 1
                log(f"Konzession {x.get('dkn')}: Bescheid nicht geladen ({type(e).__name__}) – nächster Lauf versucht es wieder")
                continue
            if r.status_code != 200:
                failed += 1
                continue
            failed = 0
            open(f + ".part", "wb").write(r.content)
            os.replace(f + ".part", f)
            new += 1
            time.sleep(pause)
        try:
            parsed[key] = koncesja_plants(pdf_text(f))
        except Exception as e:                                          # noqa: BLE001 – one unreadable decision
            parsed[key] = {"fehler": f"{type(e).__name__}: {e}"[:200]}
        if len(parsed) % 100 == 0:
            json.dump(parsed, open(pj, "w"), ensure_ascii=False)
            log(f"Konzessionen: {len(parsed)} von {len(lst)} Bescheiden gelesen")
    json.dump(parsed, open(pj, "w"), ensure_ascii=False)
    out = []
    for x in lst:
        key = (x.get("plik") or "").rsplit("/", 1)[-1]
        for i, p in enumerate(parsed.get(key) or [] if isinstance(parsed.get(key), list) else []):
            out.append({**p, "dkn": x.get("dkn"), "nr": i + 1, "name": (x.get("nazwa") or "").strip(), "nip": x.get("nip"),
                        "od": x.get("dataOd"), "do": x.get("dataDo"), "wydana": x.get("dataWydania")})
    log(f"Konzessionen: {len(lst)} Bescheide ({new} neu geladen), {len(out)} Anlagen, davon PV {sum(1 for p in out if p['rodzaj'].startswith('PV'))}")
    return out


def koncesja_units(plants: list[dict], area: str) -> list[dict]:
    """PV plants of one voivodeship as register units (capacity in the licence = installed electrical, taken as AC)"""
    want = norm(area)
    return [{"unit_id": f"K{p['dkn']}-{p['nr']}", "name": p["name"], "ort": p["ort"],
             "netto_kw": p["mw"] * 1000 if p.get("mw") is not None else None, "start_date": p.get("od"),
             "attrs": {"nip": p.get("nip"), "gmina": p.get("gmina"), "powiat": p.get("powiat"), "rodzaj": p["rodzaj"],
                       "koncesja_do": p.get("do")}}
            for p in plants if p["rodzaj"].startswith("PV") and norm(p.get("woj")) == want]


def match_places(con, source: str, region: str, radius_m: float = 3000) -> dict:
    """place-level match for registers without coordinates (MIOZE, licences): the units of a place go to the one area
    within `radius_m` of the place centre – only where exactly one area is there (a village with two parks stays open)"""
    con.execute("DELETE FROM ground_register_match WHERE source = %s AND unit_id IN "
                "(SELECT unit_id FROM ground_register WHERE source = %s AND region = %s)", [source, source, region])
    con.execute("""
      INSERT INTO ground_register_match (source, unit_id, fid, dist_m)
      SELECT r.source, r.unit_id, c.ids[1], c.ds[1] FROM ground_register r
      JOIN LATERAL (
        SELECT array_agg(f.id ORDER BY d) AS ids, array_agg(d ORDER BY d) AS ds, count(*) AS n FROM (
          SELECT f.id, ST_Distance(f.geom_zaun::geography, r.geom::geography) AS d FROM freiflaeche f
          WHERE f.pruefstatus <> 'verworfen' AND f.id NOT LIKE '%%#%%'
            AND ST_DWithin(f.geom_zaun::geography, r.geom::geography, %s)) f) c ON c.n = 1
      WHERE r.source = %s AND r.region = %s AND r.geom IS NOT NULL
      ON CONFLICT (source, unit_id) DO UPDATE SET fid = EXCLUDED.fid, dist_m = EXCLUDED.dist_m""", [radius_m, source, region])
    m, f = con.execute("SELECT count(*), count(DISTINCT m.fid) FROM ground_register_match m JOIN ground_register r USING (source, unit_id) "
                       "WHERE r.source = %s AND r.region = %s", [source, region]).fetchone()
    tot = con.execute("SELECT count(*) FROM ground_register WHERE source = %s AND region = %s AND geom IS NOT NULL", [source, region]).fetchone()[0]
    return {"einheiten_mit_ort": tot, "zugeordnet": m, "flaechen": f}


def compare(con, source: str, region: str) -> dict:
    """our capacity estimate against the register for areas matched by place (AC register → DC × 1.2 for the comparison)"""
    rows = con.execute("""
      SELECT f.id, (f.kwp_min + f.kwp_max) / 2, f.kwp_min, f.kwp_max, sum(r.netto_kw) * 1.2 FROM ground_register_match m
      JOIN ground_register r USING (source, unit_id) JOIN freiflaeche f ON f.id = m.fid
      WHERE m.source = %s AND f.region = %s AND f.kwp_min IS NOT NULL AND NOT f.quellen ? 'leistung_unplausibel'
      GROUP BY f.id, f.kwp_min, f.kwp_max""", [source, region]).fetchall()
    if not rows:
        return {"n": 0}
    rel = sorted(mid / reg - 1 for _, mid, _, _, reg in rows if reg)
    return {"n": len(rows), "summe_schaetzung_mw": round(sum(r[1] for r in rows) / 1000), "summe_register_mwp": round(sum(r[4] for r in rows) / 1000),
            "median_abweichung": round(statistics.median(rel), 3), "median_betrag": round(statistics.median(abs(x) for x in rel), 3),
            "in_spanne": sum(1 for _, _, lo, hi, reg in rows if lo <= reg <= hi)}


# -- job ---------------------------------------------------------------------------------------------------------------

def run(job, cfg: dict):
    """job kind 'ground_register': params region; MaStR → match → calibrate (DE) or MIOZE → places → gaps (PL)"""
    from . import capacity, store
    key = job.params.get("region") or cfg.get("ground_pilot")
    reg = inventory.regions(cfg)[key]
    d = inventory.workdir(cfg, key)
    con = store.connect(cfg)
    store.migrate(con)
    pbf = inventory.region_pbf(d)
    out: dict = {"region": key}
    if reg.get("register") == "mioze":
        units = parse_mioze(cached_get(os.path.join(os.path.dirname(d), "ure"), "mioze.xml", MIOZE_URL), reg["register_area"])
        if not pbf:
            raise RuntimeError("Erst den Ausgangsbestand laden (OSM-Auszug fehlt).")
        pl = places(pbf, d)
        loc = locate(units, pl)
        save(con, "mioze", key, units)
        g = gaps(con, key)
        mz = match_places(con, "mioze", key)
        out.update(einheiten=len(units), orte=loc, luecken=g, zuordnung=mz, vergleich=compare(con, "mioze", key))
        if job.params.get("koncesje", True):                            # licences > 1 MW, decisions cached for all regions
            plants = koncesje(os.path.join(os.path.dirname(d), "ure"), job.log)
            ku = koncesja_units(plants, reg["register_area"])
            kl = locate(ku, pl)
            save(con, "koncesja", key, ku)
            km = match_places(con, "koncesja", key)
            out["koncesje"] = {"einheiten": len(ku), "orte": kl, "zuordnung": km, "vergleich": compare(con, "koncesja", key)}
            job.log(f"Konzessionen ({reg['register_area']}): {len(ku)} PV-Anlagen über 1 MW, "
                    f"{sum(u['netto_kw'] or 0 for u in ku) / 1000:,.0f} MW; Ort gefunden {kl['ort']}, einer Fläche zugeordnet {km['zugeordnet']}".replace(",", "."))
        job.log(f"MIOZE: {mz['zugeordnet']} Anlagen über ihren Ort genau einer Fläche zugeordnet ({mz['flaechen']} Flächen); "
                f"Vergleich mit der Schätzung: {out['vergleich']}")
        job.log(f"MIOZE ({reg['register_area']}): {len(units)} PV-Anlagen, {sum(u['netto_kw'] or 0 for u in units) / 1000:,.0f} MW AC; "
                f"Ort gefunden {loc['ort']}, mehrdeutig {loc['mehrdeutig']}, unbekannt {loc['fehlt']}".replace(",", "."))
        top = [x for x in g if x["luecke"] > 0][:10]
        job.log(f"Orte mit Anlagen ab 0,5 MW, aber ohne bekannte Fläche im Umkreis von 3 km: {sum(1 for x in g if x['luecke'] > 0)}"
                + ("; größte Lücken: " + ", ".join(f"{x['ort']} ({x['luecke']})" for x in top) if top else ""))
    elif reg.get("register") == "mastr":
        base = os.path.join(os.path.dirname(d), "mastr")
        os.makedirs(base, exist_ok=True)
        url = mastr_url()
        zp = os.path.join(base, os.path.basename(url))
        if not os.path.exists(zp):
            for old in glob.glob(os.path.join(base, "Gesamtdatenexport_*.zip")):
                os.remove(old)
            job.log(f"MaStR: lade {os.path.basename(url)} (gut 3 GB) …")
            inventory.download(url, zp, timeout=120)
        units = parse_mastr(zp, reg["register_area"], job.log)
        save(con, "mastr", key, units)
        n_rej = confirm_rejected(con, key)
        job.log(f"MaStR: {n_rej} von Hand verworfene Funde mit Freiflächeneinheit ≤ {REJECT_M} m (Inbetriebnahme ab "
                f"{REJECT_SINCE[:4]}) als „bestätigt (Gegenprobe)“ markiert, erste Entscheidung vermerkt")
        out["handverwurf_aufgehoben"] = n_rej
        m = match_mastr(con, key)
        n_auto = auto_confirm(con, key)
        job.log(f"MaStR: {n_auto} Kandidaten der Grobsuche mit Freiflächeneinheit ≤ {CONFIRM_M} m als „bestätigt (Gegenprobe)“ markiert")
        out["auto_bestaetigt"] = n_auto
        ps = pairs(con, key)
        cal = calibrate(ps)
        ev = evaluate(ps, cal, capacity.conf(cfg), None)
        out.update(einheiten=len(units), zuordnung=m, kalibrierung=cal, test=ev)
        with open(os.path.join(d, "calibration.json"), "w") as f:
            json.dump({**cal, "test": ev, "quelle": os.path.basename(zp)}, f, ensure_ascii=False, indent=1)
        job.log(f"MaStR: {len(units)} Freiflächen-Einheiten in {reg['register_area']}, {m['zugeordnet']} eindeutig {m['flaechen']} Flächen "
                f"zugeordnet; {cal['plausibel']} Paare plausibel ({cal['verworfen_unplausibel']} außerhalb "
                f"{DENSITY_LIMITS[0]}–{DENSITY_LIMITS[1]} MWp/ha verworfen)")
        for b, v in sorted(cal["table"].items()):
            job.log(f"  Baujahre {b}: Median {v['median']:.2f} MWp/ha, Spanne {v['range'][0]:.2f}–{v['range'][1]:.2f} (n={v['n']})")
        for k, v in ev.items():
            job.log(f"  Testmenge {k}: Median-Abweichung {v['median_fehler']:+.0%}, Betrag {v['median_abs_fehler']:.0%}, "
                    f"in Spanne {v['in_spanne']}/{v['n']}")
    else:
        raise ValueError(f"Für {key} ist kein Register hinterlegt.")
    with open(os.path.join(job.dir, "register.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
