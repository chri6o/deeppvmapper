# PV-Freiflächen (PV-Mapper-Modul, #377)

Stand: 18.11.2026, Plan freigegeben von Christoph (PV-Map #377). Umsetzung hier im Paket `pvmapper/ground/`; PV-Map übernimmt die
Ergebnisse. Dieselbe Datei liegt in PV-Map unter `docs/freiflaechen.md`, die Plugin-Art `imagery` in PV-Map `docs/plugins.md`.

## Abgrenzung

- Nur PV auf Freiflächen: Solarparks, Agri-PV, Floating-PV. Kandidaten mit mehr als 20 % Überlappung mit OSM-Gebäudegrundrissen werden
  verworfen und nicht weiterverarbeitet (`ground_max_building_share`, Standard 0,2).
- Mindestgröße 0,5 ha (`ground_min_ha`).
- Keine Käufe von Satellitenbildern; optional Export „Ausschnitt anfragen“ (GeoJSON) von Hand.
- Kein Download ganzer Orthofoto-Bestände: nur Ausschnitte um Kandidaten (500 m Puffer).
- Gebäude-Pipeline, Gebäudelisten und Dachanlagen bleiben unverändert.

## Ablauf

1. **Ausgangsbestand** (`ground/inventory.py`): OSM `power=plant` mit `plant:source=solar` und `power=generator` mit
   `generator:source=solar`, ohne `location=roof`/`generator:place=roof` und ohne Flächen, die überwiegend auf Gebäuden liegen; TZ-SAM
   (Zenodo, vierteljährlich). Dubletten: Flächenüberlappung > 50 % der kleineren Fläche oder Abstand < 100 m bei Punkten. Der Bestand
   ist Trainings- und Testmenge.
2. **Grobsuche** (`ground/coarse.py`, monatlich, Auftrag `ground_scan`): openEO im Copernicus Data Space. Sentinel-2 L2A
   (wolkenfreier Monatsmedian) und Sentinel-1 VV/VH; Ausschlussmasken serverseitig (ESA WorldCover, CORINE), OSM-Gebäude und bekannte
   Anlagen als hochgeladene Vektoren. Ausgangspunkt Eurac `clausmichele/openEO_photovoltaic` (Modell und Bänder werden in Schritt 3
   geprüft). Herunter lädt der PC nur das Wahrscheinlichkeitsraster (10 m, uint8); Polygone ab 0,5 ha entstehen lokal.
   Zugangsdaten nur über Umgebungsvariablen (`OPENEO_*`).
3. **Verdachtsliste:** Polygon, Wahrscheinlichkeit, `first_seen` (erster Monat mit PV-Signatur), Status `im_bau` (NDVI-Einbruch/Rodung
   und Strukturänderung ohne volle PV-Signatur) oder `in_betrieb`.
4. **Feinanalyse** (`ground/fine.py`, Auftrag `ground_fine`): Orthofoto-Ausschnitt mit 500 m Puffer per WMS/WMTS/WCS aus
   `ground_sources.yml` (Format = Plugin-Art `imagery`, `docs/plugins.md`). Zaunfläche und Modulfläche: zum Start ohne neues Modell über
   die FFT-Reihenanalyse aus `typology.py` (Reihenrichtung, Reihenabstand, Bedeckungsgrad); ein gelerntes Modell folgt aus geprüften
   Fällen. **Altersregel:** Orthofoto-Aufnahmedatum vor `first_seen` → nicht segmentieren, S2-Polygon gilt vorläufig, `wartet_auf =
   befliegung`; bei jedem Lauf wird das Aufnahmedatum neu geprüft. Ohne Aufnahmedatum gilt das Bild als älter.
5. **Typ und Leistung** (`ground/capacity.py`):

| Typ (`typ`) | Reihen | Merkmal |
|---|---|---|
| `fest_sued` | Ost-West | einzelne geneigte Reihen, Schattenstreifen nach Norden |
| `fest_ost_west` | Nord-Süd | Doppelreihen (zwei Helligkeiten je Reihe, `two_level`), sehr dicht |
| `tracker` | Nord-Süd | einzelne Reihen, eine Helligkeit, Abstand dazwischen |
| `agri_vertikal` | Nord-Süd | dünne Linien, breite Zwischenräume |
| `floating` | – | auf der Wassermaske |
| `unbekannt` | – | keine Reihen erkennbar (Bild zu alt/unscharf) |

   Grenzen für Reihenabstand und -breite werden an den bekannten Anlagen des Ausgangsbestands gemessen und in `ground_types.yml`
   gespeichert (änderbar), nicht fest eingetragen.

   - Baujahr aus `first_seen` bzw. der S2-Zeitreihe → Modulwirkungsgrad (`efficiency_by_year` wie bei Dächern).
   - DC = Modulfläche × Wp/m² nach Baujahr (`methode = modulflaeche`); ersatzweise Zaunfläche × Leistungsdichte nach Typ und Baujahr
     (`methode = zaunflaeche`), Tabelle `ground_density.yml`, Startwerte in MWp/ha: fest ab 2022 0,8–1,0; fest 2012–2018 0,5–0,7;
     Tracker 0,5–0,7; Agri-PV vertikal 0,3–0,4 (Jahre dazwischen linear).
   - Immer Spanne `kwp_min`/`kwp_max` und `methode`. AC = DC ÷ 1,4 bis DC ÷ 1,2. Ertrag kWh/kWp über PVGIS (Zwischenspeicher je 0,1°).
   - **Register** (geändert 18.11.2026, Christoph): Die Leistungsdichte darf mit Registern kalibriert werden, mit Schutz vor
     Fehleinträgen: nur eindeutige Zuordnungen (Einheit in genau einer Fläche bzw. einzige Fläche ≤ 100 m), Plausibilität
     0,2–2,0 MWp/ha, Median und Quartile je Baujahresklasse (mindestens 5 Paare), Testmenge räumlich zurückgehalten, Start- und
     kalibrierte Werte im Vergleich; eingeschaltet erst nach Sicht der Testzahlen (`ground_calibration`), Methode
     `zaunflaeche_kalibriert`. Deutschland: MaStR-Gesamtexport (Feld `ArtDerSolaranlage` = 852 Freiflächensolaranlage; Brutto =
     DC, Netto = AC), zweites Pilotgebiet Brandenburg. Polen: MIOZE-Register der URE (api.ure.gov.pl, Anlagen bis 1 MW, Ort und
     AC-Leistung, keine Koordinaten) nur zur **Eingrenzung der Suchregionen** (Orte mit Registerleistung ohne bekannte Fläche);
     in Polen ist die installierte PV-Leistung die Wechselrichterleistung (AC).

## Datenmodell

PostGIS auf dem PV-Mapper-PC (Docker-Container `pvmapper-db`, PostgreSQL 16 + PostGIS 3) und in PV-Map, **gleiche Tabellendefinition**.
So laufen Überlappung, Dubletten und Puffer als SQL, und die Übergabe ist ein Zeilenabgleich.

| Spalte | Typ | Bedeutung |
|---|---|---|
| `id` | text PK | `ff-<land>-<n>` (stabil, vergibt PV-Mapper) |
| `land` | char(2) | ISO-Ländercode |
| `geom_zaun` | geometry(MultiPolygon,4326) | Umzäunungsfläche bzw. S2-Polygon |
| `geom_module` | geometry(MultiPolygon,4326) null | Modulfläche (Reihen), nur nach Feinanalyse |
| `flaeche_zaun_m2`, `flaeche_module_m2` | real | aus den Geometrien (flächentreu berechnet) |
| `first_seen` | date | Monat des ersten Auftauchens (1. des Monats) |
| `status` | text | `im_bau` \| `in_betrieb` |
| `typ` | text | siehe Tabelle oben |
| `baujahr_schaetzung` | smallint | |
| `kwp_min`, `kwp_max` | real | DC-Spanne |
| `ac_kw_min`, `ac_kw_max` | real | AC-Spanne |
| `ertrag_kwh_kwp` | real | PVGIS |
| `methode` | text | `modulflaeche` \| `zaunflaeche` \| `s2_polygon` |
| `orthofoto_quelle` | text | Schlüssel aus `ground_sources.yml` |
| `orthofoto_datum` | date null | Aufnahmedatum des verwendeten Ausschnitts |
| `orthofoto_lizenz`, `orthofoto_nennung` | text | Lizenz und Quellenangabe, in der App angezeigt |
| `wartet_auf` | text null | `befliegung` (Altersregel) |
| `konfidenz` | real 0–1 | |
| `pruefstatus` | text | `kandidat` \| `manuell_geprueft` \| `gegenprobe_bestaetigt` \| `verworfen` |
| `verwurf_grund` | text null | z. B. `gebaeude` (> 20 % Überlappung), `zu_klein`, `manuell` |
| `quellen` | jsonb | `{"osm": ["way/…"], "tzsam": ["…"], "s2": "2026-10"}` |
| `zeitreihe` | jsonb | Monatswerte (Wahrscheinlichkeit, NDVI) für die Prüfliste |
| `historie` | jsonb | Prüfschritte: wer/was, wann, alter → neuer Wert |
| `updated_at` | timestamptz | für die Übergabe |

Indizes: GiST auf beiden Geometrien, `(land, pruefstatus)`. In PV-Map kommt die Tabelle mit eigener Migration (Entwurf vor dem PR,
Schritt 7) und einer Ebene `pvmapper_ground` (Art `ground`) nur für Sichtbarkeit, Kacheln und den Eintrag unter Datenquellen – **keine**
Zuordnung zu Gebäuden, kein `pv_merge`.

## Web-App (PV-Mapper)

Eigener Bereich „Freiflächen“ mit eigener Kartenebene (getrennt von Gebäuden). Prüfliste: Sentinel-Zeitreihe und Orthofoto-Ausschnitt
nebeneinander, Buttons „bestätigen“, „verwerfen“, „Typ korrigieren“; Filter Land, Status, Größe, Konfidenz; Lizenz und Quellenangabe am
Bild.

## Übergabe an PV-Map

Über den nächtlichen Abgleich: nach den Gebäuden `POST /api/detect/ground` (API-Token) mit allen seit dem letzten Lauf geänderten Zeilen.
Datenquelle „PV-Mapper Freiflächen“, unter Datenquellen ein- und ausblendbar (Standard: nur Owner). Als Anlage zählt nur
`manuell_geprueft` oder `gegenprobe_bestaetigt`; Kandidaten gehen nur mit Status-Kennzeichnung mit, `verworfen` nur als Rücknahme.

## Pilot und Abnahme

- Pilotregion konfigurierbar (`ground_pilot`); Start Polen, Woiwodschaft Wielkopolskie, dazu Brandenburg (Kalibrierung mit MaStR), dann ganz Tschechien.
- Hold-out räumlich (10-km-Blöcke), nicht zufällig.
- Trefferquote für Anlagen ab 1 ha ≥ 90 %.
- Fehlalarme: gegen den Bestand **und** eine Stichprobe von 100 Verdachtsfällen, von Hand in der Prüfliste geprüft (der Bestand ist
  unvollständig, ein Abgleich nur gegen ihn überschätzt die Fehlalarme). Ziel < 30 %.
- Medianer Leistungsfehler gegen Anlagen mit belegter Leistung (Auktions- oder Betreiberangaben; nicht Register).
- Tests: Gebäude-Überlappung (19 / 21 / 100 %), Altersregel (Bild älter, gleich alt, neuer, ohne Datum), Dubletten, Dichtetabelle.

## Rahmen

- Läuft auf dem PV-Mapper-PC; Sentinel-Rechnen bleibt in openEO.
- Drosselung je Quelle (`concurrency`, `min_interval_s`), Wiederaufnahme nach Abbruch über das Auftragssystem.
- Neue Abhängigkeiten in PV-Mapper: `openeo` (Apache-2.0), `rasterio`, `psycopg` (PostGIS), `pyogrio` (TZ-SAM-GeoPackage).

## Offene Entscheidungen

1. **TZ-SAM-Lizenz (CC BY-NC 4.0)** – entschieden 18.11.2026: TZ-SAM dient in PV-Mapper für Training und Test und darf an PV-Map
   gehen, solange PV-Map es nur für Test und Training nutzt. Jede Zeile mit TZ-SAM-Anteil trägt `quellen.lizenz_nc = true`; PV-Map zeigt
   sie nur dem Owner. Vor kommerzieller Nutzung wird die kommerzielle Lizenz bei TransitionZero angefragt; bis dahin bleiben diese Zeilen
   aus allen bezahlten Funktionen.
2. **Copernicus-Data-Space-Konto:** legt Christoph an; Zugangsdaten als Umgebungsvariablen auf dem PC.
3. **Belegte Leistungen für die Abnahme:** OSM mit Betreiberangabe (`plant:output:electricity`) plus Liste von Christoph.
4. **Zugriff auf den PC** – entschieden 18.11.2026: SSH über die Linux-VM der Claude-App auf dem Mac (Ordner `pv-map-ops`), Nutzer
   `claude` ohne Passwort und ohne allgemeines sudo, nur Schlüssel aus dem Heimnetz; erlaubt sind per sudo nur `pvmapper-update` und der
   Neustart des Dienstes.
5. **PostGIS auf dem PC** – entschieden 18.11.2026: kommt mit `pvmapper-update`.

## Trainingsprogramm (Stand 29.11.2026, Entscheidung Christoph)

Anlass: In Wielkopolskie lieferte die Grobsuche (Eurac-Modell, ohne eigenes Training) 1.492 Verdachtsflächen. Von 57 geprüften waren
19 echt: Fehlalarme sind das Hauptproblem, nicht das Finden. Das MaStR enthält Freiflächenanlagen in Deutschland lückenlos (Art 852, mit
Koordinaten); daraus entstehen Positive **und** Negative ohne Handarbeit.

**Entscheidungen:** Trainingsregionen ganz Ostdeutschland (Brandenburg, Sachsen-Anhalt, Mecklenburg-Vorpommern, Sachsen, Thüringen;
etwa 2.500 openEO-Credits). Zuerst das Nachprüf-Modell (Stufen 1, 2, 5, 6); eigenes Sentinel-Pixelmodell (Stufe 3) und
Luftbild-Segmentierung (Stufe 4) danach je nach Ergebnis.

1. **Labels in Deutschland.** Grobsuche in den fünf Ländern (gleicher Ablauf wie Polen, Fenster der letzten 12 Monate). MaStR-Einheiten
   Art 852, in Betrieb, Inbetriebnahme vor dem Bildfenster, den Flächen zuordnen (OSM, TZ-SAM, Suche; ≤ 100 m bzw. in der Fläche).
   - positiv: Fläche mit zugeordneter Einheit; negativ: Verdachtsfläche ohne Einheit im Umkreis von 300 m und ohne OSM/TZ-SAM-Fläche.
   - nicht verwendet: Einheiten „in Planung“ oder mit Inbetriebnahme im Bildfenster (Baustellen), Flächen mit Gebäudeanteil > 20 %.
   - Stichprobe von 50 „Negativen“ von Hand: hält „lückenlos“? (Agri-PV, als Dach gemeldete Anlagen, Baustellen, Gewächshäuser).
     Liegt der Anteil echter PV darunter über 10 %, werden die Negativregeln enger (Umkreis, Baujahr), bevor trainiert wird.
2. **Nachprüf-Modell.** Gradient Boosting (LightGBM, CPU) je Verdachtsfläche. Merkmale, die openEO ohnehin liefert oder lokal anfallen:
   Sentinel-2-Median (Bänder, PV- und Gebäudeindizes), Sentinel-1 VV/VH, Fläche, Rechteckigkeit, Kompaktheit, Ausrichtung der Kanten,
   WorldCover-Anteile, Abstand zu Umspannwerk und Hochspannungsleitung (OSM `power=substation`/`line`), NDVI-Einbruch der Zeitreihe,
   Wahrscheinlichkeit des Eurac-Modells. Test räumlich zurückgehalten (10-km-Blöcke, 20 %), Schwelle so, dass ≥ 90 % der Anlagen ab 1 ha
   bleiben. Ergebnis je Fläche: `konfidenz` (0–1) und Rang in der Prüfliste.
3. **Lücken der Suche** (danach): MaStR-Anlagen ohne Verdachtsfläche nach Typ, Größe und Baujahr auswerten (vertikale Agri-PV, Tracker,
   Floating, klein). Nur wenn sie mehr als 10 % der Anlagen ab 1 ha ausmachen: eigenes Pixelmodell (ONNX in openEO) als Ersatz für Eurac.
4. **Luftbild-Segmentierung** (danach): Zaun und Modulfläche, trainiert an Orthofotos Brandenburg (20 cm, offen) mit OSM- und
   MaStR-Flächen. In Polen nur Ausschnitte um Kandidaten; vorher Nutzungsbedingungen Geoportal/GUGiK prüfen (kein Massenabruf).
5. **Leistung.** MWp/ha je Baujahresklasse und Typ aus den deutschen MaStR-Paaren (vorhandene Kalibrierung mit Schutzregeln,
   `register.calibrate`), DC → AC für Polen (dort Register in AC).
6. **Abnahme in Polen.** Die 58 geprüften Fälle aus Wielkopolskie plus eine neue Stichprobe von 100 Verdachtsflächen nach dem
   Nachprüf-Modell; MIOZE-Summen je Ort als Plausibilität. Ziel: ≥ 90 % gefunden ab 1 ha, < 30 % Fehlalarme. Erst danach weitere
   Woiwodschaften.

## Luftbild-Prüfung der Suchfunde (Stand 30.11.2026, Entscheidung Christoph)

Anlass: In Polen bleiben nach Grobsuche und Nachprüf-Modell viele Fehlalarme. Zweite Runde am amtlichen Luftbild, aber nur, wo
es aktuell genug ist (`pvmapper/ground/fine.py`, Auftrag `ground_fine`).

- **Aufnahmemonat:** GUGiK fliegt ländliche Gebiete nur alle fünf Jahre. Der WMS `HighResolutionTime` liefert zu einer Zeit T das
  neueste Bild bis T; Rückwärts-Abfragen kleiner Ausschnitte (je Jahr, dann je Monat) ergeben den Monat des aktuellen Bilds.
  Nur Ausschnitte um Kandidaten, gedrosselt (keine Massen-Downloads; Entscheidung „Ausschnitte nach Jahr“).
- **Luftbild-Modell:** ResNet-18 auf Ausschnitten (Fläche + 20 m, RGB + Flächenmaske), trainiert mit den Handprüfungen
  (sie wurden am Bild entschieden) und vor 2022 gebauten Anlagen aus OSM/MaStR in Brandenburg und Sachsen-Anhalt; Test: die
  Handprüfungen in Polen. Modellentscheidungen (`modell:…`) sind nie Trainingslabels.
- **Sentinel-2-Rückschau:** Baumonat aus der Zeitreihe seit 2015 (`ground_history`, Parameter `ids`/`herkunft`/`only_missing`).
- **Empfehlung** (`quellen.feinpruefung`): Luftbild neuer als der Bau und PV sichtbar → bestätigen; neuer und keine PV →
  verwerfen (bei Bau laut Sentinel-2 nach dem Bild: prüfen); Luftbild älter als der Bau → Sentinel-2 entscheidet (Bau → prüfen,
  keiner → verwerfen). Nur Vorschlag und Sortierung, verworfen wird von Hand.

## Global Renewables Watch als dritte Quelle (Stand 30.11.2026, Entscheidung Christoph)

Global Renewables Watch (Microsoft AI for Good, Planet, TNC; Lizenz des Repositorys MIT) erkennt Freiflächenanlagen auf
PlanetScope-Mosaiken 2017Q4–2024Q2 und nennt das Bauquartal. Die Erkennung ist unabhängig von der Sentinel-2-Grobsuche.

- **Laden:** Auftrag `ground_grw` (Parameter `region` oder `regions`) lädt `solar_all_2024q2_v1.gpkg` einmalig von GitHub nach
  `<ground_dir>/grw/` (eine neuere Datei dort hat Vorrang) und schreibt die Flächen der Region in `ground_grw`.
- **Abgleich:** Bestand und Suchfunde mit mehr als 30 % Überlappung bekommen `quellen.grw = {jahr, quartal, version}`; die
  Prüfliste zeigt das Bauquartal.
- **Nachprüf-Modell:** Wo kein Register vorliegt (Polen), sind GRW-Anlagen, die vor dem Suchfenster gebaut wurden, positive
  Labels. Negative Labels liefert GRW nicht (Ende 2024Q2, kleine Anlagen fehlen). Handprüfungen haben Vorrang.
  Probe 30.11.2026 (Wielkopolskie, 176 von Hand geprüfte Suchflächen): AUC 0,76 nur mit deutschen Labels, 0,84 mit der Hälfte
  der polnischen GRW-Flächen; bestätigte Anlagen über der Schwelle 71 → 108 von 133, verworfene unverändert 12–14 von 43.
- **Luftbild-Prüfung:** Ein Suchfund mit GRW-Treffer wird zur Bestätigung empfohlen; zeigt ein neueres Luftbild keine PV,
  zur Prüfung.
- **Befund:** In Wielkopolskie liegen 312 der 339 GRW-Flächen im Bestand (OSM/TZ-SAM), in Brandenburg 545 von 600. Nur 30 der
  1.487 offenen polnischen Suchfunde überlappen GRW, keiner der 20 von Hand bestätigten: die bestätigten Funde sind nach 2024Q2
  gebaut. Neue Bestandszeilen aus GRW werden vorerst nicht angelegt (27 bzw. 55 Flächen).

### Sentinel-1 im Nachprüf-Modell (Stand 01.12.2026)

Schritt `s1` von `ground_rerank`: VV/VH-Rückstreuung (sigma0, Monatsmediane des Suchfensters) je Fläche und Ring → Pegel,
Kontrast zum Ring, VH/VV-Verhältnis, Schwankung (dB). Nur doppelt polarisierte Szenen, Höhenmodell COPERNICUS_30; Aufträge, die
am Orfeo-Schritt des Backends scheitern, laufen geteilt durch. Befund: Modulfelder sind in VV rund 3,4 dB dunkler als ihre
Umgebung (Spiegelreflexion vom Sensor weg), Äcker und Wiesen nicht.

Probe (räumlicher Testteil; 176 von Hand geprüfte polnische Suchflächen):

| Modell | AUC DE-Test | AUC PL-Handprüfungen |
|---|---|---|
| nur deutsche Labels, ohne S1 (bisher) | 0,962 | 0,75 |
| nur deutsche Labels, mit S1 | 0,967 | 0,84 |
| deutsche Labels + GRW Polen, ohne S1 | 0,953 | 0,85 |
| deutsche Labels + GRW Polen, mit S1 | 0,965 | 0,88 |

## Zubau je Quartal: Test gegen das MaStR (Entscheidung Christoph, 02.12.2026)

Ziel: Zubau in MW je Quartal und Land mit ±10 % Fehler. Erster Stand (02.12.): in Brandenburg und Sachsen-Anhalt hatten nur 5
Flächen eine Sentinel-2-Rückschau; ohne Baudatum fällt der ganze Bestand ins Scanjahr, ein Vergleich ist so nicht möglich.

- **Umfang:** zuerst nur Brandenburg (~1.050 nicht verworfene Flächen, geschätzt ~4.700 openEO-Credits), Sachsen-Anhalt später.
- **Zählweise:** Bestand und offene Suchfunde, jeweils gewichtet mit der Wahrscheinlichkeit des Nachprüf-Modells – wie später
  in Polen.
- **Vergleich:** MaStR brutto (DC), Inbetriebnahme je Quartal 2020–2025, Einheiten ab 500 kW.
- **Auswertung:** Abweichung je Quartal und Jahr, Anteil der MW mit falschem Quartal, Korrekturfaktoren (Trefferquote,
  Fehlalarme, Leistung je Fläche) für Polen.

## Such- und Filterschema (Stand 02.12.2026)

```mermaid
flowchart TD
  S([Start: Region, Suchmonat]) --> G[Grobsuche: Sentinel-2, ganze Region]
  D1[/Sentinel-2 L2A/] --> G
  G --> B[Abgleich mit Bestand: bekannte Anlagen markieren]
  D2[/OSM, TZ-SAM, GRW/] --> B
  B --> R[Register-Abgleich: nur DE, MaStR ≤20 m bestätigt, keine Einheit ≤300 m + niedriger Score verworfen]
  D3[/MaStR/] --> R
  R --> N[Nachprüf-Modell: Form, Umfeld, Sentinel-2, Sentinel-1 → Score]
  D4[/Sentinel-1 GRD/] --> N
  N --> L[Luftbild-Prüfung: neuestes Orthofoto, PV-Modell]
  D5[/GUGiK, Landes-WMS/] --> L
  L --> H[Sentinel-2-Rückschau: Baumonat seit 2015]
  H --> E{GRW-Treffer?}
  E -- ja --> OK[bestätigen]
  E -- nein --> P{PV auf Luftbild?}
  P -- ja --> OK
  P -- nein / kein Bild --> X{Nicht-Bau belegt? Luftbild aus dem Suchfenster ohne PV oder Sentinel-2 ohne Bau}
  X -- ja --> NO[verwerfen]
  X -- nein --> Q[prüfen]
  Q --> M[Handprüfung: Entscheid wird Trainingslabel]
  M -. Labels .-> N
  OK --> K[Leistung und Zubau: kWp aus Fläche, je Quartal]
  M --> K
  NO --> END([Ende])
  K --> Z([Ergebnis: MW je Quartal])
```

Ausnahme: Ein GRW-Treffer, auf dessen neuerem Luftbild keine PV zu sehen ist, geht auf „prüfen“.

## Nachprüf-Score in der Empfehlung, Flanken (Entscheidung Christoph, 02.12.2026)

- **Score in der Empfehlung:** Nach den Luftbild- und Rückschau-Regeln entscheidet der Score des Nachprüf-Modells (mit
  Sentinel-1) mit: ein offener Fall („prüfen“) mit Score ≥ 0,95 wird bestätigt, sofern Sentinel-2 nicht „kein Bau“ zeigt; ein
  offener Fall mit Score ≤ 0,10 und Luftbild ohne PV wird verworfen; ein „verwerfen“ gegen einen Score ≥ 0,95 geht zurück auf
  „prüfen“. Schwellen: `ground_fine_score_hi` / `ground_fine_score_lo`; vor dem Einsatz an den Handprüfungen kontrollieren.
  Kontrolle 02.12. mit Modell 2026-09b: von 11 geprüften PL-Funden mit Score ≥ 0,95 waren nur 5 PV, von 34 mit ≤ 0,10 waren 8 PV –
  Regel bis zur Kalibrierung mit dem neuen Modell abgeschaltet (Voreinstellung 2 / −1).
- **Prüfdialog:** zeigt den Score und den Radarkontrast (VV/VH zur Umgebung, Flanke); Modulfelder liegen in VV rund 3 dB unter
  ihrer Umgebung.
- **Flanken:** neuer Testschritt `edges` (`e2`, `e1`): schmaler Streifen innen gegen schmalen Streifen außen (je 20 m) für
  Sentinel-2 und Sentinel-1, dazu die Schärfe (Anteil des Ringkontrasts, der schon am Zaun auftritt). Übernahme in das Modell
  (`train` mit `edges: true`) nur, wenn PL-Handprüfungen und DE-Testteil besser werden.

## Achsenfehler EPSG:2180 und neues Luftbild-Modell (02.12.2026)

Bis 02.12. fragte PV-Mapper WMS 1.3.0 in EPSG:2180 (GUGiK) mit vertauschtem Rechts- und Hochwert ab: alle polnischen
Luftbild-Ausschnitte und Aufnahmemonate zeigten einen Ort weit entfernt (meist Acker). Folge: Luftbild-Modell in Polen
scheinbar unbrauchbar (AUC 0,62), „hochaufgelöste Ebene auf dem Land leer“. Behoben in `sources._north_first` (EPSG-
Achsenreihenfolge über pyproj); keine Gebäudeprüfung in Polen war betroffen.

Neu geschnitten und neu trainiert (`luftbild-freiflaeche-2026-12`, Training wie bisher nur DE): Test Polen AUC 0,992, PV
erkannt 58/60, keine PV erkannt 45/45. Empfehlungen Wielkopolskie danach: bestätigen 451, prüfen 276, verwerfen 780; von den
20 von Hand bestätigten Anlagen 14 „bestätigen“, 6 „prüfen“ (alle nach dem Luftbild gebaut), keine „verwerfen“.

## Neubauten ohne aktuelles Luftbild (Entscheidung Christoph, 02.12.2026)

Befund Wielkopolskie: Das Nachprüf-Modell (mit Sentinel-1) gibt 18 der 20 von Hand bestätigten, nach dem Luftbild gebauten
Anlagen einen Score ≥ 0,95, aber nur 2 der 42 verworfenen Funde. Die Sentinel-2-Rückschau datiert 13 der 20; bei den 420
per Luftbild bestätigten Anlagen findet sie bei 90 keinen Bau.

- **Satelliten-Bestätigung:** Score ≥ 0,95 und Sentinel-2-Baumonat nach dem Luftbild → „bestätigen (Satellit)“. Ein „verwerfen“
  ohne Luftbild aus dem Suchfenster wird bei Score ≥ 0,95 zu „prüfen“ (`ground_fine_sat_hi`).
- **Radar-Rückschau:** `ground_history` mit `sensor: "s1"` (history_s1.py) – Sentinel-1 VV/VH seit 2015, Kontrast Fläche minus
  Ring in dB, Baumonat am Abfall um mindestens 1,5 dB; Tabelle `ground_history_s1`. Fehlt der Sentinel-2-Baumonat, gilt der
  Radar-Baumonat (Empfehlung und Zubau je Quartal).
- **MaStR-Test Brandenburg:** zusätzlich ohne Luftbild auswerten (nur Satellit), Genauigkeit der Radar-Rückschau gegen MaStR.

## OpenStreetMap laufend (Entscheidung Christoph, 02.12.2026)

- **Monatlich neu:** Der Monatstakt lädt vor der Suche den aktuellen OSM-Auszug (Geofabrik) neu (`ground_inventory`,
  abschaltbar mit `ground_osm_refresh: false`). Danach werden GRW-Vermerke neu gesetzt (der Import ersetzt `quellen`).
- **Bestätigung:** Ein Suchfund, den inzwischen eine OSM-Anlage überlappt (> 30 % der kleineren Fläche), bekommt
  `quellen.osm_spaeter` und die Empfehlung „bestätigen – in OpenStreetMap kartiert“ (zeigt ein Luftbild nach dem
  OSM-Inbetriebnahmedatum keine PV: „prüfen“). Die OSM-Zeile verweist mit `quellen.suchfund` auf den Fund; im Zubau zählt die
  Anlage einmal.
- **Baumonat:** `start_date` aus OSM (mindestens Jahr-Monat) gilt, wo Sentinel-2- und Radar-Rückschau keinen Baumonat haben.
- **Labels Polen:** OSM-Anlagen sind positive Labels des Nachprüf-Modells (neben GRW und Handprüfungen).

**Nachtrag 03.12.2026 (blinde Stichprobe, 45 Funde):** per Luftbild bestätigt 15 von 24 entschiedenen PV (die meisten
Verwerfungen stammen aus der Prüfung mit älterem Kartenhintergrund, vor dem Ausschnitt im Dialog); per Satellit bestätigt nur
5 von 19 PV. Die Satelliten-Bestätigung ist deshalb abgeschaltet (`ground_fine_sat_confirm`, Voreinstellung 2); die
Herabstufung „verwerfen“ → „prüfen“ bei Score ≥ 0,95 bleibt.

## openEO-Budget (03.12.2026)

Die 10.000 freien Credits für Dezember waren nach drei Tagen verbraucht (Sentinel-2-Rückschauen, ~5 Credits je Fläche, plus
wiederholte Teile nach Serverfehlern). Seitdem prüft jeder openEO-Auftrag vorher das Monatsbudget (`ground_openeo_budget`,
Voreinstellung 8.000) gegen eine Schätzung und bucht die Kosten fertiger und fehlgeschlagener Aufträge
(`<ground_dir>/openeo_credits.json`); ist das Budget erreicht, endet der Auftrag sauber und lässt sich im Folgemonat fortsetzen.

## Lokale Verarbeitung statt openEO (Entscheidung Christoph, 04.12.2026)

- **Grobsuche lokal als Standard** (`ground_scan_engine: lokal`, `pvmapper/ground/local_s2.py`): der monatliche Lauf und
  manuelle Läufe rechnen auf dem PC aus Earth-Search-COGs; `engine: openeo` bleibt als Parameter möglich. Die Ergebnis-Kacheln
  haben das Format der openEO-Kacheln, die Weiterverarbeitung in `coarse.py` ist dieselbe.
- **Sentinel-2-Rückschau lokal** (`ground_history_engine: lokal`, `pvmapper/ground/history_local.py`): je Gruppe (20-km-Zelle)
  die drei klarsten Szenen je Monat, 10-m-Bänder aus der 20-m-Übersicht, Monatsmedian, Mittel über Fläche und Ring – dasselbe
  JSON wie openEO, Auswertung unverändert. Damit läuft der MaStR-Test Brandenburg ohne Credits.
- **Eigenes Grobsuch-Modell mit Radar** (Entscheidung Christoph, 04.12.2026: Sentinel-1 als fester Teil der Suche, nicht nur
  der Nachprüfung; „gleich eigenes Modell“): `pvmapper/ground/coarse_model.py`, Radar aus `local_s1.py` (Microsoft Planetary
  Computer, `sentinel-1-rtc`, Gamma0 VV/VH, 2017 bis heute, kostenlos, anonymes Zugangs-Token).
  - Merkmale je Pixel: Eurac-Eingabe (10 Bänder, Median), NDVI, Kontrast NIR/SWIR zur Umgebung (300 m); Radar: VV/VH
    Median und zeitliche Streuung (dB), Kontrast zur Umgebung, VV−VH.
  - Kennzeichnungen: PV = OSM/TZ-SAM-Bestand, bestätigte Funde, GRW-Anlagen vor dem Fenster; nicht PV = von Hand
    verworfene Funde (dreifach gewichtet), Ring 60–300 m um jede Anlage, Zufallspixel. 60 m um Anlagen werden ignoriert.
  - Ein Viertel der Zeilen ohne Sentinel-2 (nur Radar), damit das Modell auch im Winter und unter Wolken arbeitet.
  - Training: Wielkopolskie, Sachsen-Anhalt, Sachsen, Thüringen, Mecklenburg-Vorpommern (je 12 Kacheln mit der meisten
    PV-Fläche und 4 zufällige). **Brandenburg bleibt draußen** und dient der Auswertung: alle Kacheln, eigenes Modell,
    eigenes Modell nur mit Radar und Eurac nebeneinander (gefundene Anlagen ≥ 0,5 ha, Fehlfunde ohne Anlage in der Nähe).
  - Auftragstyp `ground_coarse_model`, Schritte `features`, `train`, `eval`. In der Grobsuche schaltet
    `ground_scan_model: <Modelldatei>` das eigene Modell ein; Standard bleibt `eurac`, bis die Auswertung den Gewinn zeigt.
  - **Erster Lauf (05.12.2026, Modell v1): schlechter als Eurac.** Training AUC 0,99 auf Pixeln, aber in Brandenburg
    (Zwischenstand 46 von 104 Kacheln): eigen 412/437 Anlagen gefunden (94 %), 3 981 Fehlfunde; Eurac 421/437 (96 %),
    1 332 Fehlfunde; nur Radar 365/437 (84 %), 55 045 Fehlfunde – unbrauchbar. Ursachen: Schwelle am Trainingsverhältnis
    (jedes sechste Pixel PV) statt an ganzen Kacheln geeicht; kaum schwierige Gegenbeispiele. Auswertung abgebrochen
    (Entscheidung Christoph: nachbessern).
  - **v2:** zusätzliche Gegenbeispiele – Eurac-Funde ohne bekannte Anlage (dessen typische Fehlalarme, doppelt gewichtet) und
    WorldCover bebaut/Wasser –, mehr Zufallspixel; neuer Schritt `calib`: ganze Kacheln der Trainingsregionen, die nicht im
    Training sind (3 je Region), Schwelle = niedrigste, bei der die Fehlfunde nicht über Eurac liegen. Die Auswertung speichert
    die Wahrscheinlichkeiten je Kachel, Schwellen lassen sich nachträglich durchprobieren.
- **EarthPV als dritter Kandidat** (Entscheidung Christoph, 16.12.2026: im Brandenburg-Vergleich testen). Open Energy
  Transition, github.com/open-energy-transition/earthpv, Alpha. Segmentierungsmodell v28 (ResNet-50 + UNet, Fenster 224 px
  à 10 m, Gewichte CC BY 4.0), trainiert auf OSM-Solarflächen u. a. in Deutschland; Eingabe: Median der 12 wolkenärmsten
  Sentinel-2-Szenen, Rohwerte mit +1000-Offset ÷ 10 000 (Earth Search hat den Offset entfernt, STAC-Eigenschaft
  `earthsearch:boa_offset_applied` – er wird wieder addiert), Schwelle 0,3. `pvmapper/ground/earthpv.py` baut die
  Zusammensetzung, `tools/earthpv_infer.py` rechnet in einer eigenen Umgebung (torch, terratorch, earthpv;
  `ground_earthpv_python`, `ground_earthpv_checkpoint`). Auftragstyp `ground_coarse_model`, Schritt `earthpv`: dieselben
  Brandenburg-Kacheln, Kennzeichnungen und Eurac-Ergebnis aus dem Lauf des eigenen Modells, Schwellen 0,1–0,7.
- **Brandenburg-Vergleich, alle 104 Kacheln (17.12.2026)**, 1 146 bekannte Anlagen ≥ 0,5 ha, Fenster 07–09/2026:

  | Verfahren | gefunden | Fehlfunde |
  |---|---|---|
  | Eurac | 1 085 (95 %) | 3 752 (3 029 ha) |
  | EarthPV v28, Schwelle 0,3 | 1 076 (94 %) | 3 274 (3 469 ha) |
  | eigenes Modell v2, 0,7 / 0,9 / 0,95 | 91 % / 85 % / 82 % | 16 740 / 2 772 / 749 |
  | Eurac oder EarthPV | 1 109 (97 %) | 5 699 |
  | Eurac und EarthPV | 1 050 (92 %) | 1 311 |
  | zwei von drei (Eurac, EarthPV, eigen 0,7) | 1 084 (95 %) | 1 424 (1 631 ha) |

  Das eigene Modell allein schlägt Eurac bei keiner Schwelle (überträgt sich nicht auf eine neue Region). „Zwei von drei“
  findet so viele Anlagen wie Eurac bei 62 % weniger Fehlfunden. „Fehlfunde“ enthalten auch echte, nicht kartierte Anlagen
  und bei EarthPV große Dachanlagen.
- **Kette ohne Luftbild, Messung Brandenburg (18.12.2026;** Entscheidung Christoph 17.12.: keine Luftbilder, erst messen**)**,
  `pvmapper/ground/chain_eval.py`, Fundflächen ≥ 0,5 ha von „zwei von drei“, Fenster 07–09/2026, Zweitlauf 04–06/2026:

  | Stufe | an bekannten Anlagen | Fehlfunde |
  |---|---|---|
  | Funde | 886 | 420 |
  | MaStR-Einheit ≤ 100 m (wohl echte Anlage, fehlt in OSM) | – | 68 |
  | > 20 % OSM-Gebäude | 41 | 177 |
  | nicht im Zweitlauf | 22 | 26 |
  | bleiben | 823 | 149 (582 ha) |

  Endliste damit 85 % echt (Ziel 98–99 %). Der Zweitlauf hilft kaum (die übrigen Fehlfunde sind beständige Objekte) und
  kostet echte, neu gebaute Anlagen; der Gebäude-Ausschluss kostet 41 Anlagen (Flächen mit Hofgebäuden verschmolzen →
  Gebäude ausschneiden statt verwerfen). Die 149 übrigen sieht EarthPV mit 0,97 so sicher wie echte Anlagen.
- **Handprüfung der 147 übrigen Funde (Christoph, 18.12.2026, blind, Satellitenhintergrund):** 49 echte Anlagen (in
  keiner Quelle), 98 falsch: Dach 44, Acker 30, Brache 16, Wiese 4, Sonstiges 3, Gewächshaus 1. Endliste der Kette damit
  **89,9 % echt** (872 echt, 98 falsch). Dächer haben niedrige Werte im eigenen Modell (0,56), Acker/Brache/Wiese hohe
  (0,86–0,91) und sind eher groß. Einfache Regeln: eigenes Modell ≥ 0,85 → 94,9 % echt bei 94 % der Anlagen; ≥ 0,9 → 96,8 %
  bei 89 %. Nächste Hebel: vollständigere Gebäudeumrisse gegen Dächer; Jahresgang des Vegetationsindex (Sentinel-2-Monats-
  reihe) gegen Acker, Brache, Wiese.
- **Overture-Gebäude, NDVI-Jahresgang, Neuprüfung (18.12.2026).** Overture-Gebäude (Release 2026-12-16.0, > 20 % der
  Fläche) entfernen 40 von 46 Dächern und das Gewächshaus, kosten 18 echte Anlagen (2 %). Der NDVI-Jahresgang trennt nicht:
  die als Acker/Brache/Wiese verworfenen Funde schwankten so wenig wie Anlagen. Grund: die Kartenhintergründe im Prüfdialog
  sind Jahre alt; auf Sentinel-2 2026 zeigten die Flächen Modulfelder. Neuprüfung der 50 Fälle mit Sentinel-2 aktuell neben
  Sommer vor 3 Jahren (`s2chip.py`, Prüfdialog): **44 echte Anlagen**, 5 falsch, 1 offen. Ergebnis der Kette ohne Luftbild
  in Brandenburg: „zwei von drei“ → MaStR-Abgleich → OSM- und Overture-Gebäude ≤ 20 % → **98,7 % echt** (898 echt, 12
  falsch), dabei 93 Anlagen, die in keiner Quelle stehen. Der Zweitlauf entfällt (bringt kaum etwas, kostet neue Anlagen).
  Prüfdialog zeigt künftig immer den Sentinel-2-Vergleich.
- **Wielkopolskie, alle 112 Kacheln (19.12.2026)**, 1 993 bekannte Anlagen ≥ 0,5 ha (OSM, GRW, bestätigte Funde):
  Eurac 93 % / 7 521 Fehlfunde; EarthPV (0,3) 95 % / 4 748; „zwei von drei“ 95 % / 2 466; „Eurac und EarthPV“ 91 % / 2 366.
  Das eigene Modell ist zum Teil auf Kacheln dieser Region trainiert. Kette mit OSM- und Overture-Gebäuden, übrige Funde
  als blinde Stichprobe `kette-pl-2026-12` (kein Register mit Koordinaten in Polen).
- **Wielkopolskie, Handprüfung (Christoph, 19.12.2026):** Kette ohne Luftbild, 613 übrige Funde (keine bekannte Anlage,
  kein Gebäude); blinde Stichprobe der ersten 86 (zufällige Reihenfolge, Sentinel-2 aktuell/2023): **81 echt, 5 falsch**
  (Sonstiges 2, Brache, Dach, Gewächshaus). Hochgerechnet ≈ 575 echte Anlagen, die weder in OSM noch in GRW stehen, und
  ≈ 35 Fehlfunde; Endliste (754 Funde an bekannten Anlagen + 613) damit ≈ 97 % echt (95-%-Bereich der Stichprobe: etwa
  95–99 %). Ergebnis ähnlich wie Brandenburg → Kette wird Standard (Entscheidung 18.12.: „erst Polen prüfen, dann Standard“).
- **Nächste Schritte (Entscheidung Christoph, 19.12.2026):** Kette als Standard der Grobsuche (`ground_scan_model: kette`,
  eigener Kachelordner `scan/<Monat>/kette`, Overture-Gebäude im Gebäude-Ausschluss); dann ganz Polen (16 Woiwodschaften als
  Regionen, ≈ 800 Kacheln, ≈ 4 Tage) und parallel die **Quartals-Rückschau ab 2020** (`pvmapper/ground/history_q.py`):
  je Anlage und Quartal die klarsten Sentinel-2-Szenen (20 m), Merkmale Zaun gegen Ring und gegen den eigenen Anfang,
  Klassifikator „bis zu diesem Quartal gebaut?“ gelernt an MaStR-Inbetriebnahmen (BB) und GRW-Bauquartalen (PL), Bauquartal
  = erstes Quartal, ab dem die Wahrscheinlichkeit hoch bleibt. Prüfung: Kreuzvalidierung des Datierungsfehlers, Zubau MW je
  Quartal gegen das MaStR in Brandenburg.
- **Schneller laden (19.12.2026, PC am 250-Mbit-Anschluss):** gemessen kamen nur ~15 MB/s an – Engpass sind die Wege
  nach Oregon (Earth Search), nicht die Leitung. Sentinel-2 jetzt vom Microsoft Planetary Computer (Azure West Europe,
  anonymes Token, Rohwerte mit +1000-Offset ab Baseline 04.00 → wird für Eurac abgezogen), 48 parallele Anfragen; EarthPV
  bekommt seine Zusammensetzung aus denselben Lesevorgängen (12 wolkenärmste Szenen, SCL 4–7) statt eines zweiten Downloads.
  Schätzung: ~2–3 min je Kachel statt ~7, Polen ~1–1,5 Tage, EU-27 ~12–20 Tage je Lauf.
- Die Radar-Rückschau und die Flanken laufen danach ebenfalls lokal über `local_s1.py` (noch nicht umgesetzt).
- Korrektur zum Probelauf: Die Earth-Search-COGs sind schon harmonisiert, obwohl ihre Metadaten noch den Offset −1000
  nennen (Blau im Sommer um 500, nicht 1500). Das Modell bekommt die harmonisierten Werte wie auf CDSE; der Offset wird nur
  abgezogen, wenn der Blau-Kanal einer Szene zeigt, dass er noch in den Daten steckt. Mit falschem Offset meldete eine Kachel
  ein Viertel aller Felder als PV.
- Kontrolle: zwei Kacheln (E4700N3220, E4840N3280) im gültigen Bereich openEO 13 725 / lokal 13 400 Pixel, 87 von 118
  openEO-Flächen auch lokal, je 1 Fläche ≥ 1 ha nur auf einer Seite. Vergleichswerkzeug: `tools/compare_scan.py`.

## Probelauf lokale Grobsuche (04.12.2026)

Die openEO-Grobsuche (Eurac-UDP) ist in `tools/local_scan.py` nachgebaut: Sentinel-2-L2A-COGs von Earth Search (AWS, frei),
SCL-Dilatationsmaske, Wochenmittel, lineare Lückenfüllung, Median, Random Forest (ONNX), 3×3-Öffnung, auf dem Raster einer
openEO-Kachel. Das Modell der UDP liegt bei VITO (artifactory.vgt.vito.be, derzeit nicht erreichbar); verwendet ist das Modell aus
dem Repo der Autoren (`clausmichele/openEO_photovoltaic`, `random_forest_median_depth_15.onnx`).

- Kachel E4840N3280 (östlich Poznań), Fenster 07–09/2026, 77 Szenen (33UXU, 33UYU).
- **Werte ohne Abzug des Offsets**: mit −1000 erkennt das Modell nichts (die Daten sind schon harmonisiert, siehe oben);
  im Probe-Skript schaltet `LS_RAW_DN=1` das ein.
- Ergebnis: alle 8 GRW-Anlagen der Kachel gefunden, mit fast derselben Abdeckung wie openEO (z. B. 0,69/0,69, 0,72/0,67,
  0,86/0,84).
- Vergleich mit der openEO-Kachel (PV-Mapper-PC): openEO meldet 30 363 Pixel, davon 23 627 in zwei Randstreifen ohne
  WorldCover-Daten (Phantomflächen, die `valid_area` ohnehin verwirft). Im gültigen Bereich: openEO 6 637, lokal 6 467 Pixel,
  IoU 0,50; 45 von 62 openEO-Flächen (≥ 20 Pixel) auch lokal, 47 von 66 lokalen auch bei openEO. Alle Flächen ≥ 100 Pixel
  (1 ha) bis auf eine stimmen überein; die Abweichungen sind kleine Flächen um 0,4 ha an der Schwelle.
- Laufzeit PV-Mapper-PC: 3,5 Minuten je 20-km-Kachel, davon 2,9 min Lesen der Bilder (77 Szenen), 33 s Median, 6 s Modell.
  Das Lesen ist der Engpass; Hochrechnung ohne Optimierung: Wielkopolskie (~75 Kacheln) ~4,5 h, Polen (~780 Kacheln) ~45 h
  je Monatslauf.

### Produktionslauf Kette mit Planetary Computer (19.12.2026)

- Testkacheln Wielkopolskie E4700N3220 / E4840N3280: 4,8 bzw. 4,6 min je Kachel (lesen 140–150 s, Median 40–45 s, Modelle 96 s).
  Ergebnis stimmt mit der Auswertung aus Earth-Search-Daten überein (99,7 % bzw. 100 % der Kette-Pixel gleich; auf bekannten Anlagen gleich viele Treffer).
- Durchsatz rund 33 MB/s ≈ 265 Mbit/s: der 250-Mbit-Anschluss ist voll ausgelastet, er begrenzt das Lesen (nicht das WLAN).
- COG-Lesen hat jetzt Zeitlimits (60 s, Verbindung 20 s): eine hängende Verbindung hatte den ersten Testlauf blockiert.
- Polen gesamt (16 Woiwodschaften) eingeplant: Ausgangsbestand je Woiwodschaft, GRW, danach Rückschau Brandenburg je Quartal, dann Grobsuche Kette 2026-09.
  Schätzung bei ~4,7 min je Kachel und rund 800 Kacheln: etwa 2,5–3 Tage.

### Rückschau Brandenburg je Quartal – erster Lauf und Korrekturen (19.12.2026)

- Erster Lauf (Reihe ab 2020): 941 Anlagen mit Bauquartal, 121 vor 2020, 79 ohne Datum. Kreuzvalidierung (175 Anlagen mit MaStR-Datum ab 2020):
  162 datiert, 28 % exakt, 67 % ±1 Quartal, 76 % ±2 Quartale.
- Fehler an den Rändern: 2020 Q2–Q3 Satellit 1.385 MW gegen MaStR 55 MW (alte Anlagen in 2020 einsortiert); 2026 Satellit 98 MW gegen MaStR 1.159 MW
  (davon 806 MW einer Anlage der Liste zugeordnet; die Zwei-Quartale-Regel lässt das letzte Quartal leer).
- Entscheidung Christoph: alle drei Korrekturen, Lauf nach Wielkopolskie.
  - Reihe ab 2019 als Vorlaufjahr; ein Bauquartal 2019 gilt als „vor 2020“; Anlagen mit MaStR-Datum vor der Reihe lernen als „durchgehend gebaut“.
  - Reicht eine hohe Folge bis ans Ende der Reihe, wird sie datiert und als `vorlaeufig` markiert.
  - Neufunde: Funde der Suche, die nicht verworfen sind, sind bereits Teil der Liste und werden mitdatiert.
  - Der Bericht nennt zusätzlich `mastr_zugeordnet_mw` (nur MaStR-Einheiten, die einer Anlage der Liste zugeordnet sind).

### Vorladen der nächsten Kachel (19.12.2026)

Vorschlag Christoph: Bilder der nächsten Kachel laden, während die Modelle der aktuellen rechnen. `local_s2.run_tiles` teilt jede Kachel in
`prepare_tile` (Suche, Lesen, Median) und `finish_tile` (Modelle, WorldCover, GeoTIFF); ein Hintergrund-Thread bereitet die nächste Kachel vor.
Abschaltbar mit `ground_scan_prefetch: false`. Erwartung: statt Lesen + Rechnen (~4,7 min) etwa das Längere von beiden (~2,5–3 min je Kachel).

### Anzeige des Baudatums (20.12.2026)

Christoph: „fast alle Anlagen 2026 installiert“ – Ursache: Zubau-Grafik und Anlagendialog nutzten `first_seen` (Monat, in dem die Suche die
Fläche zuerst sah, für alle Funde des Laufs 2026-09). Jetzt hat die Rückschau je Quartal (`ground_history_q`) Vorrang: `zubau()` zählt
nach `bau_quartal`, „vor 2020“ als eigener Posten; der Dialog zeigt „Gebaut (Sentinel-2-Rückschau)“, `first_seen` nur noch als „zuerst gesehen (Suche)“.
Rückschau Brandenburg mit Korrekturen: 649 vor 2020, 2020–2026: 63/53/58/61/89/112/54, 2 ohne Datum. Kreuzvalidierung: vor 2020 zu 97 % erkannt;
ab 2020 140/175 datiert, 34 exakt, 87 ±1 Quartal.

### Aktueller Rand 2026 in Brandenburg – Ursachen und Korrekturen (20.12.2026)

MaStR 2026 Brandenburg: 113 Freiflächeneinheiten, 1.356 MW. Davon 537 MW auf Anlagen der Liste mit Datierung 2026, 269 MW auf Anlagen mit
Datierung 2025 (Baustelle 1–2 Quartale vor der Inbetriebnahme sichtbar), 371 MW (30 Einheiten) auf Funden, die am 30.11. von Hand als
„keine PV“/„Acker“/„Wiese“ verworfen wurden (veraltete Luftbilder), 100 MW Inbetriebnahme Okt./Nov. (nach dem Bildfenster), 77 MW nicht gefunden.
Für die 25 jüngsten zugeordneten Anlagen ergab die Leistungsschätzung 348 MW gegen 763 MW im MaStR.

Entscheidungen Christoph:
- **Handverwürfe mit MaStR automatisch bestätigen:** verworfene Suchfunde (keine PV, Acker, Wiese, Brache) mit MaStR-Freiflächeneinheit ≤ 100 m
  und Inbetriebnahme ab 2024 → „bestätigt (Gegenprobe)“; erste Entscheidung in `quellen.erstpruefung` (`register.confirm_rejected`, läuft im Registerauftrag).
- **Leistung korrigieren:** MWp je Hektar Zaun aus dem MaStR Brandenburg (459 zugeordnete Anlagen auf OSM-/TZ-SAM-Zäunen): vor 2018 0,54,
  2018–21 0,89, 2022–23 1,19, ab 2024 1,53. Neue Dichtetabelle (fest/unbekannt): 2012 0,45–0,65; 2018 0,6–0,8; 2020 0,8–1,0; 2023 1,0–1,3; 2025 1,3–1,7.
  Sentinel-2-Polygone der Suche liegen enger als der Zaun: Faktor 1,15–1,35 (Median ab 2024: 1,58 gegen 1,24 MWp/ha). Das Baujahr kommt jetzt aus der
  Rückschau (vor 2020 → 2016), nicht mehr aus „zuerst gesehen“. Folge: der MaStR-Gegencheck der Leistung in Brandenburg ist nicht mehr unabhängig.
- **Beide Daten:** `bau_quartal` = sichtbar ab (Satellit), `inbetrieb_quartal` = sichtbar ab + Versatz (Median aus der Kreuzvalidierung gegen das MaStR).
  Die Zubaukurve nutzt die Inbetriebnahme, der Anlagendialog zeigt beide.
- Die Quartalsreihen bleiben je Teil erhalten, wenn sich die Gruppen nur teilweise ändern (neue Anlagen lösen kein vollständiges Neulesen mehr aus).

### Ergebnisse 20.12.2026 morgens, Doppelte und MaStR-Zuordnung

- Rückschau (BB + Wielkopolskie gemeinsam): vor 2020 zu 93 % erkannt (446/481); ab 2020 mit Versatz 1 Quartal (Median, sichtbar → Inbetriebnahme)
  63 % ±1 Quartal, 80 % ±2. Wielkopolskie: 1.371 Anlagen mit Quartal, 90 vor 2020, Höhepunkt 2023 (424).
- Brandenburg MW je Inbetriebnahmejahr (Satellit/MaStR): 2024 906/989, 2026 1.403/1.480 – der aktuelle Rand passt. Summe 10,0 gegen 7,6 GW;
  auf zugeordneten Anlagen 6,4 gegen 6,0 GW (+7 %): der Überschuss kommt aus Flächen ohne MaStR-Einheit.
- **Doppelte (Entscheidung Christoph: zusammenführen):** 86 Paare in BB, 32 in Wielkopolskie, meist Prüfzeilen der Kette (`ff-de-kette-…`)
  neben Zeilen der Suche. `store.dedupe`: Überdeckung > 30 % der kleineren Fläche → eine bleibt (Bestandszaun vor Suchpolygon, sonst die größere),
  sie übernimmt den besseren Prüfstatus; die andere „verworfen“, Grund `doppelt:<id>`. Läuft in jeder Grobsuche und im Leistungsauftrag.
- **MaStR-Zuordnung (Entscheidung: untersuchen):** 550 nicht zugeordnete Einheiten (1.554 MW): 24 MW ohne Koordinate, 348 MW neben mehreren Flächen
  ≤ 100 m, 428 MW mit Fläche in 100–300 m, 148 MW in 300–1000 m, 605 MW ohne Fläche im Umkreis von 1 km (nicht gefunden). Neue Regel: Punkt in genau
  einer Fläche, sonst die nächste Fläche ≤ 300 m, wenn die zweitnächste mindestens 100 m weiter liegt.
  Offen: 68 von Hand bestätigte Funde (524 MW) liegen > 1 km von jeder MaStR-Freiflächeneinheit – prüfen, ob sie im MaStR unter einer anderen Lage
  (z. B. „bauliche Anlagen (sonstige)“, Gewässer) oder ohne passende Koordinate stehen.

### Radar zurück in die Rückschau (Entscheidung Christoph, 20.12.2026)

Seit der Umstellung auf den PC fehlten die Radar-Schritte, die über openEO liefen (Nachprüf-Score, Radar-Rückschau `history_s1`); Radar steckte
nur noch im eigenen Suchmodell. Jetzt: `history_local.group_series_s1` liest je Quartal 6 über das Quartal verteilte Sentinel-1-RTC-Szenen
(Planetary Computer, 20 m, VV/VH in dB, Median), Mittel je Zaun und Ring; Cache `<ground>/history_q/<region>/s1/teilN.json`.
`history_q` bekommt fünf Radar-Merkmale (VV und VH der Fläche, Fläche minus Ring, VV-Kontrast gegen den eigenen Anfang); Quartale ohne
wolkenfreies Sentinel-2 zählen mit, wenn Radar da ist. Spalten ohne Werte bleiben beim Training außen vor. Der Prüfdialog zeigt wieder den
Radarkontrast (VV Fläche minus Umgebung im letzten Quartal; Modulfelder um −3 dB). Abschaltbar mit `radar: false`. Der Nachprüf-Score bleibt aus.

### Prüfdialog als Seitenleiste (Christoph, 20.12.2026)

Das Kartenfenster verdeckte den Kartenhintergrund (oft das Luftbild), die beiden Sentinel-2-Bilder waren zu klein. Jetzt: Seitenleiste am rechten
Kartenrand (`#g-dock`), die Fläche wird links davon eingepasst; oben Kacheln mit Icons (Leistung mit Methode und MWp/ha, Inbetriebnahme mit
„sichtbar ab“, Anlagenart und Fläche, Erkennung, Konfidenz als Balken, Radarkontrast, Register, Luftbild-Prüfung), darunter die Sentinel-2-Bilder
und der Luftbild-Ausschnitt in voller Breite, unten die Prüfknöpfe (Tasten wie bisher, Esc schließt), alle übrigen Angaben eingeklappt.
In der blinden Stichprobe bleiben Modellwerte verborgen.

### Leistung aus Luftbildern und Selbstkalibrierung (Entscheidungen Christoph, 20.12.2026)

Anlass: die Leistungsschätzung ist oft deutlich zu hoch (Wielkopolskie +40 % gegen OSM-Angaben, Brandenburg +22 %).
Entscheidungen: Modulfläche per DeepPVMapper-Segmentierung; grundsätzlich überall, wo es brauchbare Luftbilder gibt (Polen und
Brandenburg zuerst, Methode im Modell verankert: jede Quelle aus `sources.yml`); Kalibrierung je Land und Baujahresgruppe
(Region ab 30 Paaren); dazu OSM-Zäune als Maßstab, Plausibilitätsgrenze und Bauart aus dem Luftbild.

- `pvmapper/ground/ortho.py`, Auftrag `ground_ortho` (GPU-Spur; Schritte `measure`, `calib`):
  - Quelle: Polen GUGiK mit Aufnahmemonat (Zeitachse, Monat der Luftbild-Prüfung wird übernommen), sonst die beste Quelle des Katalogs am Ort
    (Aufnahmemonat unbekannt).
  - Je Anlage bis zu 6 Fenster à 60 m innerhalb der Fläche (zufällig, je Id fest) – nur diese kleinen Ausschnitte werden abgerufen, nie die ganze Anlage.
  - Segmentierung mit dem Luftbild-PV-Modell (Detector) in Modellauflösung; Modulanteil = Modulpixel in der Fläche / Flächenpixel.
  - Nur wenn das Luftbild jünger ist als der Bau („sichtbar ab“ + 1 Quartal, wo beides bekannt ist) und der Anteil ≥ 5 %:
    `flaeche_module_m2` = Anteil × Fläche → Leistung über Modulfläche × Wirkungsgrad des Baujahrs (`modulflaeche`).
  - Reihenrichtung (Strukturtensor der Modulmaske): Reihen Ost–West → fest Süd; Nord–Süd und dicht (≥ 50 %) → Ost-West; Nord–Süd und locker → Tracker.
    Setzt den Typ nur, wo er noch „unbekannt“ ist.
  - Ergebnis je Fläche in `quellen.luftbild_modul` (Anteil, Fenster, Monat, Quelle, genutzt/Grund).
- Kalibrierung (`calib`): MWp je Hektar Sentinel-2-Fläche aus den Suchfunden mit Modulfläche, je Land × Baujahresgruppe (bis 2019, 2020–21,
  2022–23, ab 2024; mindestens 8 Paare), je Region ab 30 Paaren; Spanne = Quartile → `<ground>/ortho_kalibrierung.json`. Funde ohne brauchbares
  Luftbild: Methode `s2_kalibriert`. Ohne Gruppe: Zaundichte geteilt durch das Flächenverhältnis Sentinel-2 : OSM-Zaun des Landes (aus den
  zusammengeführten Doppelten), sonst der bisherige Faktor.
- Plausibilitätsgrenze: 0,2–2,0 MWp/ha; außerhalb `quellen.leistung_unplausibel`, gezählt, aber nicht in den MW-Summen; im Prüfdialog markiert.

### Prüfung der Luftbild-Modulfläche und weitere Entscheidungen (20.12.2026)

- Test Brandenburg (60 größte Flächen, gegen MaStR): dunkle Module werden sauber erkannt; daraus +31 % zu hoch, Streuung nach Korrektur ±15 %
  (Zaunfläche × Dichte: ±25 %). Graue, helle und Dünnschicht-Module (2010–2012, in Polen helle Module im GUGiK-Bild) erkennt das Dachmodell kaum.
  13 von 60 Luftbildern in Brandenburg zeigen noch Acker (älter als die Anlage). Modulfläche wirkt erst mit `ground_ortho_use` auf die Leistung.
- Ohne Antwort von Christoph angenommen: Korrekturfaktor 0,76 als Start mit Nachkalibrierung je Land gegen Register (DE: MaStR); unbekanntes
  Luftbilddatum: keine Module und laut Rückschau nach 2022 gebaut → „Luftbild älter“; graue Module: Belegungsgrad aus dem Reihenmuster (farbunabhängig),
  Modell als Gegenprobe.
- Prüfdialog (Christoph): breit statt hoch, ohne Scrollen – Kacheln, Bilder und Knöpfe nebeneinander am unteren Kartenrand; linke Liste einklappbar
  (Taste „[“).
- **Flächen erweitern (Christoph):** Ziel automatisch; Modell so erweitern, dass es trainiert werden kann – Vorschlag „auf Modulfeld erweitern“ aus
  Luftbild und Sentinel-2, Ecken von Hand korrigierbar; jede Korrektur wird Trainingsbeispiel. Später gebaute Erweiterungen werden **eigene
  Bauabschnitte** (an anderen Flächen abgeschnitten, eigenes Bauquartal, eigene Leistung) – keine Doppelzählung.

### Flächen erweitern – umgesetzt (20.12.2026)

`pvmapper/ground/extend.py`, Auftrag `ground_extend` (Netz-Spur, läuft neben den Suchläufen):
- Je Fläche ein Fenster von mindestens 2,4 km; je 10-m-Pixel Eurac, EarthPV-Wahrscheinlichkeit, eigenes Modell (relativ zur Schwelle), NDVI, Blau,
  SWIR und Abstand zur Fläche; zwischengespeichert in `<ground>/extend/<fid>.npz`.
- Vorschlag: ohne trainiertes Modell die Regel der Kette „zwei von drei“ (erster Test: „eines von dreien, Schwellen gesenkt“ ließ Flächen bis aufs
  2,6-Fache in Nachbarfelder wachsen), nur mit der
  Fläche verbundene Pixel bis 300 m, Löcher geschlossen → `quellen.erweiterung` (GeoJSON, ha vorher/nachher).
- Prüfdialog: Vorschlag grün gestrichelt auf der Karte; „Erweiterung übernehmen“ (U) oder „Umriss bearbeiten“ (V, Ecken ziehen) und „Speichern“.
- Speichern (`POST /api/ground/{id}/geometry`, `extend.apply_geometry`): neuer Umriss wird an allen anderen Flächen abgeschnitten; der Teil der alten
  Fläche bleibt die Fläche, der hinzugekommene Teil (ab 0,2 ha) wird eigener **Bauabschnitt** `<id>-a<n>` (`quellen.bauabschnitt_von`) mit eigenem
  Bauquartal (Rückschau) und eigener Leistung – nichts doppelt gezählt. Jede Speicherung landet in `ground_extend_label`.
- Training (`step: train`): Pixel in der gespeicherten Fläche 1, außerhalb bis 300 m 0; Gradient Boosting, Schwelle nach F1 auf einem Fünftel der
  Flächen; ab 10 korrigierten Flächen ersetzt das Modell die Regel.

- Modulflächen-Faktor 0,76 (Startwert, `ortho_modul_faktor`); `ortho calib` kalibriert ihn je Land gegen ein Register (ab 15 Anlagen mit Modulanteil
  ≥ 20 %, DE: MaStR). Ohne Aufnahmedatum (DE): keine Module im Bild und laut Rückschau ab 2023 gebaut → „Luftbild vermutlich älter als der Bau“.
  Die Modulfläche wirkt weiter erst mit `ground_ortho_use` – vorher der farbunabhängige Belegungsgrad aus dem Reihenmuster (graue/Dünnschicht-Module).

### Prüfdialog, Runde 3 (Christoph, 20.12.2026)

- Sentinel-2-Ausschnitte enger: quadratisch um die Fläche, Rand ein Viertel der größeren Seite (mindestens 80 m) statt fester 400 m; 480 px (Cache `_v3`).
- Umriss-Werkzeug als eigene Leiste oben rechts auf der Karte (wie bei den Dachanlagen): Vorschlag übernehmen (U), Bearbeiten (V), Speichern, Abbrechen.
  Ursache des Fehlers: die Flächen sind MultiPolygone, Leaflet.draw bearbeitet nur einfache Polygone – jetzt je Teil ein bearbeitbares Polygon.
  Während der Bearbeitung öffnen Klicks keine andere Fläche und die Prüftasten ruhen.
- Erkennungsergebnisse als kompakte Liste (eine Zeile je Befund: Icon, Bezeichnung, Wert, Detail mit Tooltip).
- Adresse im Titel: OSM-Nominatim-Rückwärtssuche am Mittelpunkt (Ortsebene: PLZ Ort, Kreis, Land), einmal je Fläche, gespeichert in `quellen.adresse`;
  höchstens eine Anfrage je Sekunde.

### Umriss im Trainings-Editor, Prüfdialog-Feinschliff (Christoph, 20.12.2026)

- „Umriss bearbeiten“ (V, Leiste oben rechts) öffnet die Fläche im Editor der Trainingsansicht mit all seinen Werkzeugen: Zeiger (Ecken und Flächen ziehen,
  Doppelklick auf Kante = neue Ecke, Entf), Hand, Lupe, Polygon, Rechteck, gedrehtes Rechteck, Umriss suchen mit Toleranz, Fang an Bildecken und
  Nachbarflächen, Rückgängig, Vorschlag gestrichelt (O) und übernehmen (M). Hintergrund: neuestes amtliches Luftbild am Ort (Polen GUGiK mit
  Aufnahmemonat) oder per „Luftbild ⇄ Sentinel-2“ (L) das klarste Sentinel-2-Bild der letzten 200 Tage. Nachbarflächen gelb gestrichelt; Doppelklick hinein übernimmt eine Nachbarfläche (beim Speichern zusammengeführt, `doppelt:<id>`, besserer Prüfstatus geht über).
  Enter speichert: an Nachbarflächen abgeschnitten, Hinzugekommenes eigener Bauabschnitt, Trainingsbeispiel (`ground/editor.py`, `/api/ground/{id}/editor`).
- Prüfdialog: Linien-Icons statt Emoji, ruhigere Befundliste (Trennlinien, Tabellenziffern), Ort mit Pin im Titel, Bildunterschriften sichtbar,
  Tastaturfokus sichtbar; alles ohne Scrollen bei 1600 × 960.

- Fehler „Die neue Fläche überdeckt die alte nicht mehr“ (20.12.2026): Ursache eine noch nicht zusammengeführte Prüfzeile der Kette genau auf dem Fund –
  das Abschneiden an „anderen Flächen“ nahm alles weg. Jetzt führt das Speichern zuerst die Doppelten der Region zusammen (bleibt die andere Zeile,
  trägt sie den neuen Umriss); ein Umriss an anderer Stelle verschiebt die Fläche statt eines Fehlers; nur ein Umriss ganz in Nachbarflächen wird abgelehnt.
- Nachtrag: Doppelte der bearbeiteten Fläche werden in **diese** Fläche zusammengeführt (vorher gewann regionsweit die andere Zeile, die bearbeitete
  verschwand als „doppelt“ aus der Liste); ihr besserer Prüfstatus geht über. Verlässt die Fläche dadurch die aktuelle Auswahl, sagt das die Meldung.
- Korrektur (Christoph: „Umriss wird nicht übernommen“): Der neue Umriss wird jetzt immer ganz zur Fläche. Vorher wurde ein hinzugefügter Teil
  unter 0,2 ha verworfen und ein größerer sofort als Bauabschnitt abgetrennt – im Prüfdialog blieb der alte Umriss. Der hinzugefügte Teil steht in
  `quellen.teile`; die Rückschau datiert ihn als eigene Fläche (`<id>#t<k>`) und trennt ihn erst ab (`history_q.split_parts`), wenn er mindestens
  zwei Quartale nach der Fläche gebaut wurde – so wie entschieden („ist er laut Rückschau später gebaut“).
- Korrektur (Christoph: „Übernahme von Nachbarflächen unvollständig“): Eine Fläche wurde beim Speichern auf 0 ha geleert. Ursache: Der Fund lag ganz in
  einem OSM-Zaun der Nachbar-Woiwodschaft (Kujawsko-Pomorskie); Doppelte wurden nur in derselben Region erkannt, das Abschneiden an Nachbarflächen
  nahm alles weg. Jetzt: Doppelte über Regionsgrenzen hinweg, ihr Umriss geht in den neuen ein; bleibt nach dem Abschneiden weniger als die Hälfte
  des gezeichneten Umrisses, wird nicht gespeichert (Hinweis: Nachbarfläche per Doppelklick übernehmen); Speichern ist eine Transaktion – alles oder nichts.
  Die übernommenen Nachbarflächen erkennt der Editor jetzt auch bei konkaven Umrissen.
  Doppelt heißt jetzt: Überdeckung über 30 % der kleineren Fläche mit dem bisherigen **oder** dem neuen Umriss – wer über einen großen Teil einer
  Nachbarfläche zeichnet, führt sie zusammen (ihr Umriss geht ein); kleinere Überlappungen werden abgeschnitten.

### Modulfläche aus Luftbildern eingeschaltet (Entscheidung Christoph, 20.12.2026)

„Es ist ok, die Dünnschichtmodule rauszulassen und für ein späteres Training vorzumerken.“ `ground_ortho_use` ist an: Die Leistung kommt aus Modulfläche
× Faktor (0,76, je Land gegen Register nachkalibriert) × Wirkungsgrad des Baujahrs, wo das Luftbild jünger ist als der Bau und das Modell mindestens 20 %
der Fläche als Module erkennt (dunkle kristalline Module; Brandenburg ±15 % gegen MaStR). Darunter – helle, graue und Dünnschicht-Module – bleibt
Zaunfläche × Dichte; diese Anlagen tragen `quellen.luftbild_modul.nachtrainieren`, die Liste für ein späteres Training liefert
`ortho.training_candidates` (nur bestätigte oder bekannte Anlagen). Funde ohne brauchbares Luftbild: kalibrierte Dichte aus den gemessenen (`s2_kalibriert`).

**Luftbild leer an Landesgrenzen (20.12.2026).** Im ersten Gesamtlauf Brandenburg kamen 271 Flächen ohne Bild zurück: Sie liegen außerhalb
Brandenburgs (östlich der Oder in Polen, in Sachsen-Anhalt, Sachsen, Mecklenburg-Vorpommern) oder wurden über das Berliner Rechteck dem Berliner
Dienst zugeordnet; der LGB- bzw. Berliner Dienst liefert dort nur leere Kacheln. `ortho.photo_sources` probiert jetzt alle Dienste, die den Punkt
abdecken, der Reihe nach (Heimatland zuerst, GUGiK nur bei Bedarf und über die datierte Zeitreihe), bis einer ein Bild liefert.

**Polnische Register: MIOZE und Konzessionen (23.12.2026).** Das URE stellt seine Register über eine offene, kostenlose Schnittstelle
bereit (api.ure.gov.pl, Weiterverwendung erlaubt, tägliche Aktualisierung). MIOZE (50 kW bis 1 MW) hat je Anlage Ort, Woiwodschaft,
Leistung, Beginn der Tätigkeit, Betreiber und NIP, aber keine Koordinaten. Die Konzessionen zur Stromerzeugung (über 1 MW) stehen dort nur
als Liste; Art, Leistung und Ort der Anlage stehen im Bescheid (PDF), den `register.koncesje` einmal lädt, liest (`koncesja_plants`, pypdf)
und zwischenspeichert. Beide Register werden über den Ort zugeordnet (`match_places`): Die Anlagen eines Ortes gehen an die eine Fläche
im Umkreis von 3 km um den Ortsmittelpunkt, nur wenn es genau eine gibt. `compare` stellt unsere Schätzung der Registerleistung gegenüber
(Register = AC, für den Vergleich × 1,2). Entscheidung Christoph: MIOZE importieren und abgleichen, Konzessionsbescheide auswerten,
Marktauswertung als Dokument.

**Ergebnisliste filtern, sortieren, gruppieren (25.12.2026).** Die Liste im Reiter Freiflächen hat eine Filterleiste (Quartal
der Inbetriebnahme von–bis, Leistung, Anlagenart, Größenklasse, Register mit/ohne/Abweichung > 40 %), sortierbare Spalten
(Klick auf den Kopf), Gruppieren mit Summen (Region, Jahr, Quartal, Prüfstatus, Herkunft, Größenklasse, Anlagenart,
Register-Zuordnung; Klick auf eine Gruppe filtert auf sie), „alle Regionen“, breite Ansicht und CSV-Export. Unplausible
Leistungen werden gezählt, aber nicht summiert; Registerleistung in Polen = AC × 1,2. Die Ansicht wird im Browser gespeichert.
