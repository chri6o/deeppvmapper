"""OpenStreetMap as a running confirmation (decision Christoph 02.12.2026).

The baseline reads OSM once; plants mapped later used to stay unseen. Now the monthly tick re-imports OSM before the search
(inventory.run, latest Geofabrik extract), and this module links what changed:

- a search find that a newly mapped OSM plant overlaps (> 30 % of the smaller area) gets `quellen.osm_spaeter = {id, name,
  start_date}` – an independent confirmation by a mapper (fine.decide: "in OpenStreetMap kartiert"); the OSM row gets
  `quellen.suchfund = <id of the find>` so the addition per quarter counts the plant once (the find carries the build month);
- `start_date` (YYYY-MM or YYYY-MM-DD) is a build month where the Sentinel-2 and radar histories have none (history.zubau).
"""

from __future__ import annotations

OVERLAP = 0.3


def link(con, region: str) -> dict:
    con.execute("UPDATE freiflaeche SET quellen = quellen - 'osm_spaeter' WHERE region = %s AND herkunft = 'suche' AND quellen ? 'osm_spaeter'",
                [region])
    con.execute("UPDATE freiflaeche SET quellen = quellen - 'suchfund' WHERE region = %s AND herkunft = 'bestand_osm' AND quellen ? 'suchfund'",
                [region])
    rows = con.execute(f"""
      SELECT DISTINCT ON (s.id) s.id, o.id, o.quellen->>'osm_name', o.quellen->>'osm_start_date'
      FROM freiflaeche s JOIN freiflaeche o ON o.region = s.region AND o.herkunft = 'bestand_osm' AND o.pruefstatus <> 'verworfen'
           AND o.geom_zaun && s.geom_zaun AND ST_Intersects(o.geom_zaun, s.geom_zaun)
      WHERE s.region = %s AND s.herkunft = 'suche' AND s.pruefstatus <> 'verworfen'
        AND ST_Area(ST_Intersection(o.geom_zaun, s.geom_zaun)) > {OVERLAP} * LEAST(ST_Area(o.geom_zaun), ST_Area(s.geom_zaun))
      ORDER BY s.id, ST_Area(ST_Intersection(o.geom_zaun, s.geom_zaun)) DESC""", [region]).fetchall()
    taken = set()
    for sid, oid, name, start in rows:
        con.execute("UPDATE freiflaeche SET quellen = quellen || jsonb_build_object('osm_spaeter', jsonb_strip_nulls(jsonb_build_object("
                    "'id', %s::text, 'name', %s::text, 'start_date', %s::text))) WHERE id = %s", [oid, name, start, sid])
        if oid not in taken:
            con.execute("UPDATE freiflaeche SET quellen = quellen || jsonb_build_object('suchfund', %s::text) WHERE id = %s", [sid, oid])
            taken.add(oid)
    return {"suchfunde_in_osm": len(rows), "osm_mit_suchfund": len(taken)}


# build month from OSM start_date where it names a month (SQL on freiflaeche f)
START_MONTH_SQL = """(SELECT to_date(substr(x, 1, 7) || '-01', 'YYYY-MM-DD') FROM (SELECT coalesce(f.quellen->>'osm_start_date',
                       f.quellen->'osm_spaeter'->>'start_date') x) s WHERE x ~ '^[12][0-9]{3}-[01][0-9]')"""
