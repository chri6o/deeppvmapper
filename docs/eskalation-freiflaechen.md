# Freiflächen: Eskalationsstrategie für Erkennung, Leistung und Quartalsdaten

Stand 25.12.2026. Ziel: möglichst genaue Funde, Leistungen und Zubau je Quartal aus den verfügbaren Daten, mit so wenig
Handprüfung wie möglich. Jede Fläche durchläuft die Stufen nur so weit, bis ihr Ergebnis sicher genug ist; teure Stufen
(Luftbild, Handprüfung) bekommen nur, was die billigen nicht entscheiden können.

## Entscheidungen (Christoph, 25.12.2026)

- Reihenfolge: erst diese Strategie und die filterbare Ergebnisliste, dann die Trainings (Leistungsmodell aus Luftbildern,
  Erkennungs-Training Sentinel-2 + Radar).
- Trainingsbeispiele für die Erkennung: MaStR-Einheiten mit Koordinaten, luftbild-bestätigte Flächen, Handprüfungen
  (Verworfene als Gegenbeispiele) und zusätzlich die polnischen Register (MIOZE, Konzessionen; über den Ort zugeordnet,
  daher mit geringerem Gewicht).
- Neue Modelle werden automatisch übernommen, wenn sie in der Kreuzvalidierung messbar besser sind als das bisherige;
  sonst bleibt das alte, und der Lauf berichtet.
- Ergebnisliste: Gruppieren und Summieren nach Region, Quartal/Jahr, Prüfstatus, Herkunft, Größenklasse, Anlagenart und
  Register-Zuordnung.

## Stufen

| Stufe | Daten | Liefert | Kosten | Gemessene Güte |
| --- | --- | --- | --- | --- |
| 0 Bestand | OSM, TZ-SAM, MaStR (DE), URE-Register (PL) | bekannte Anlagen, Leistung, Datum | gering | Register: Leistung exakt, Ort in PL nur Gemeinde |
| 1 Grobsuche | Sentinel-2 je Quartal, Kette „2 von 3“ (Eurac, EarthPV, eigenes Modell) | neue Kandidaten | 3–4 min je Kachel | Wielkopolskie: 98 % der geprüften Funde echt |
| 2 Radar | Sentinel-1 VV/VH, Kontrast zum Umfeld und zum eigenen Anfang | Bestätigung bei Wolken, Bauart-Hinweis | gering | VV-Kontrast ≤ −1,5 dB typisch für Modulfelder |
| 3 Register-Abgleich | MaStR-Koordinaten, PL über den Ort | Bestätigung, Leistung, Inbetriebnahme | gering | BB: zugeordnete Leistung −2 % zur Summe |
| 4 Luftbild | amtliche Orthofotos (nur Ausschnitte) | Existenz (Feinprüfung), Modulfläche, Bauart | GPU, je Fläche Sekunden | Modulfläche → Leistung ±19 % je Anlage, Summe +1 % |
| 5 Erweiterung | Sentinel-2/-1 je Pixel | ganzes Modulfeld statt Kern | gering | lernt aus jeder Korrektur |
| 6 Rückschau | Sentinel-2 + Radar je Quartal seit 2019 | Bau- und Inbetriebnahme-Quartal | gering je Anlage | ±1 Quartal 63 %, ±2 Quartale 80 %, vor 2020 93 % |
| 7 Handprüfung | Prüfdialog mit allen Belegen | endgültige Entscheidung, Trainingsbeispiel | Zeit | Referenz |

## Wann eine Fläche eskaliert

Eine Fläche gilt als **sicher**, wenn mindestens zwei unabhängige Belege übereinstimmen: Kette und Radar, Kette und Register,
oder Luftbild nach dem Bau. Sonst geht sie eine Stufe weiter:

1. **Kette ja, Radar untypisch, kein Register** → Luftbild-Feinprüfung, falls ein Bild nach dem Baubeginn existiert;
   sonst „vorläufig“ und Neubewertung im nächsten Quartal.
2. **Register vorhanden, Kette nein** → gezielte Suche mit niedrigerer Schwelle im Umkreis des Registerorts (Lücke der Suche
   oder kleine Anlage); bleibt nichts, wird der Eintrag als „nicht sichtbar“ geführt.
3. **Luftbild zeigt keine Module, obwohl die Anlage laut Rückschau vor dem Bild gebaut ist** → Handprüfung; häufigster Grund
   sind helle oder Dünnschicht-Module (für das Training vorgemerkt).
4. **Leistung unplausibel** (außerhalb 0,2–2,0 MWp/ha) oder Schätzung und Register weichen um mehr als 40 % ab → Handprüfung,
   nach Leistung sortiert.
5. **Handprüfung** bekommt nur, was danach offen ist, sortiert nach Leistung × Unsicherheit: große unsichere Flächen zuerst.

## Der aktuelle Rand

Für die jüngsten ein bis zwei Quartale fehlen meist Luftbild und Registereintrag (Eintrag und Bildflug hinken nach). Dort gilt:

- **Erkennung:** Kette plus Radar; Radar zählt hier stärker, weil Wolken im Winter Sentinel-2 oft ausfallen lassen.
  Ein Fund im jüngsten Quartal ist „vorläufig“, bis ihn das nächste Quartal bestätigt (Bau abgeschlossen statt Baustelle).
- **Leistung:** Satellitenfläche × kalibrierte Dichte (Methode „s2_kalibriert“). Sie liegt in Brandenburg derzeit 25 % zu
  niedrig; das Leistungsmodell lernt die Korrektur aus Anlagen, die ein Jahr später Luftbild und Register haben.
- **Datum:** Rückschau mit Schwanz am Rand; Inbetriebnahme geschätzt mit dem gemessenen Versatz von einem Quartal.
- **Nachlauf:** Jedes neue Quartal bewertet die vorläufigen Funde neu; sobald Register oder Luftbild kommen, ersetzen sie die
  Schätzung, und der Unterschied fließt als Trainingsbeispiel zurück.

## Quartalsdaten

Zubau je Quartal = Summe der Leistung nach Inbetriebnahme-Quartal (Register, sonst Rückschau), mit Spanne aus den
Leistungsspannen. Ältere Quartale stützen sich zunehmend auf Register und Luftbild, die jüngsten auf Satellit und Radar;
jede Zahl trägt ihre Methode. Funde mit unplausibler Leistung werden gezählt, aber nicht summiert.

## Automatischer Trainingskreislauf

Monatlich nach dem Suchlauf, ohne Handgriff:

1. **Beispiele sammeln:** Register (MaStR mit Koordinaten voll, PL-Ortszuordnung mit halbem Gewicht), luftbild-bestätigte
   Flächen, Handprüfungen; Verworfene als harte Gegenbeispiele.
2. **Modelle neu trainieren:** eigenes Erkennungsmodell (Sentinel-2 + Radar, Schwellen der Kette), Rückschau,
   Leistungsmodell aus Luftbildern, Erweiterung.
3. **Prüfen:** Kreuzvalidierung nach Anlagen gruppiert, eine Region zurückgehalten; Vergleich mit dem bisherigen Modell auf
   denselben Daten.
4. **Übernehmen** nur bei messbarer Verbesserung (Erkennung: F1 und Trefferquote bei gleicher Fehlfundquote; Leistung:
   mittlerer absoluter Fehler; Datierung: Anteil ±1 Quartal). Bericht im Auftragsprotokoll, Modelle versioniert.

### Umsetzung (25.12.2026)

- Auftrag `ground_training` (`pvmapper/ground/training.py`), CPU-Spur, monatlich nach dem Suchlauf
  (`ground_auto_training`, Standard an); von Hand mit `steps` `kapazitaet` und/oder `erkennung`.
- **Leistungsmodell** (`capmodel.py`): Ziel kW je m² Zaun, Gradient Boosting. Variante `luftbild` (Modulfläche, Anteil,
  Reihenrichtung, Bauart, Baujahr) und `s2` (ohne Luftbild, für den Rand). Paare: MaStR brutto (DC, Gewicht 1), polnische
  Register netto (AC, Gewicht 0,5, Merkmal `ac`). Kreuzvalidierung je Region. Übernahme, wenn der Median-Fehler je Anlage
  um ≥ 2 Punkte sinkt und der Summenfehler nicht schlechter wird; aktiv in `models/kapazitaet_aktiv.json`, Methoden
  `modulflaeche_modell` / `s2_modell`, Spanne aus den CV-Residuen (20.–80. Perzentil). Danach Leistung in allen Regionen neu.
- **Erkennungsmodell v3** (`coarse_model.py`): Positive zusätzlich MaStR-Anlagen bis Fensterende und luftbildbestätigte
  Flächen; polnische Ortszuordnung als weiches Positiv (Art 6, Gewicht 0,5); Anlagen aus dem Jahr vor dem Fenster
  doppelt gewichtet (Art 7, „Rand“). Training auf allen Regionen außer Brandenburg; Prüfung gegen das aktive Modell auf
  denselben Brandenburger Kacheln. Übernahme, wenn ≥ 1 Punkt mehr Anlagen bei höchstens 5 % mehr Fehlfunden, oder gleich
  viele Anlagen bei ≥ 10 % weniger Fehlfunden; aktiv in `models/kette_aktiv.json`, sonst `ground_kette_model`.

## Nachfilter: Zeitreihe und Form (Entscheidung Christoph, 26.12.2026)

Anlass: v3 der Erkennung brachte nur 1,7 Punkte mehr Anlagen; die übrigen Fehlfunde (Acker, Brache, Wiese, Dächer) sehen
in einem Dreimonatsbild wie Module aus. Neuer Ansatz als Stufe nach der Kette (`pvmapper/ground/postfilter.py`, Auftrag
`ground_postfilter`, CPU-Spur):

- Je Suchfund (auch verworfene) Quartalsreihen der letzten 12 Quartale, Sentinel-2 und Radar (eigener Zwischenspeicher
  `<ground>/nachfilter/<region>`), daraus Merkmale: NDVI-Mittel, -Spanne und -Streuung, Jahresgang (gleiches Quartal im
  Vorjahr gegen Vorquartal), Kontraste zum Umfeld, Umbruch gegenüber dem Anfang, Radarkontrast, Wahrscheinlichkeit
  „gebaut“ aus dem Datierungsmodell.
- Formmerkmale (EPSG:3035): Größe, Kompaktheit, Rechteckigkeit, Konvexität, Ecken je km Umriss, Anteil der Kanten entlang
  zweier rechtwinkliger Hauptrichtungen.
- Kennzeichnung: von Hand, per MaStR oder Gegenprobe bestätigt = PV; von Hand verworfen = nicht PV (Baustellen außen vor).
- Prüfung gegen die jeweils andere Region (Brandenburg ↔ Wielkopolskie). Übernahme, wenn mindestens 30 % der Fehlfunde
  wegfallen bei höchstens 2 % verlorenen echten Anlagen. Dann werden offene Funde unter der Schwelle „verworfen“ mit Grund
  `nachfilter` (ein späterer Lauf stellt sie wieder her, wenn der Wert steigt); geprüfte Funde behalten ihre Entscheidung.
  Der Wert steht je Fläche in `quellen.nachfilter`.
- Blinde Stichprobe mit Radar (26.12.2026): von 40 entschiedenen abgelehnten Funden 36 Fehlfunde (Wielkopolskie 28/30,
  Brandenburg 8/10); durchgelassen in Wielkopolskie 3 von 20 Fehlfunde, in Brandenburg 5 von 9. Der Filter bleibt aktiv.
- Monatlich im Trainingslauf (`ground_training`, Schritt `nachfilter`): Reihen, Training und Anwendung in jeder Region mit
  mindestens 20 geprüften Suchfunden; ein neuer Filter wird nur übernommen, wenn er die Prüfung besteht und nicht weniger
  Fehlfunde entfernt als der aktive (Toleranz 2 Punkte).
- Rand-Ausnahme (30.12.2026): Der neue Suchlauf (September–November) fand in 15 Woiwodschaften 729 neue Flächen; der Filter
  lehnte 398 davon ab, weil frisch gebaute Anlagen über die letzten vier Quartale noch wenig „gebaut“ zeigen. Seitdem lehnt
  der Filter keinen Fund ab, dessen letztes Quartal laut Datierung „gebaut“ ist (≥ 0,5); er bewertet ihn nur.
