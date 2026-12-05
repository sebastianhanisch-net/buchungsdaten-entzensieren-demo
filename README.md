# Ausverkauft ist nicht Nachfrage – die Zensur-Schleife beim Schutzniveau

**[→ Demo live ausprobieren](https://sebastianhanisch-buchungsdaten-entzensieren-demo.streamlit.app/)**

Interaktive Konzept-Demo der Linie „Revenue Management und Preise“ im Portfolio von Sebastian Hanisch (Operations Research und Machine Learning). Eine Abfahrt hat
**C Slots** und zwei **Buchungsklassen**; die billige bucht zuerst, und ein **Schutzniveau** y hält Slots für die teure Klasse frei. Wird y nach jeder Abfahrt neu
geschätzt, liest die naive Rechnung ausgebuchte Abfahrten als Nachfrage, und die eigene Buchungsgrenze erzeugt genau diese Daten. Alle Daten sind erfunden;
ein Anwendungsbeispiel, keine Beratung.

Voraussetzung ist Littlewood bei bekannter Verteilung (`schutzniveau-demo`). Eine verwandte Schleife mit einem anderen Fehler (ein Teil der Kunden, die teuer zahlen würden,
kauft billig, solange billig offen ist) behandelt `spiral-down-demo`. Einen Vergleich auf **festen** zensierten Daten (naiv, Kaplan-Meier, zensiertes Lognormal, am Bestellproblem) zeigt
[zensierte-nachfrage-demo](https://github.com/sebastian-hanisch/zensierte-nachfrage-demo); hier geht es um den geschlossenen Kreis.

## Kernfrage

Was passiert, wenn ein Schutzniveau aus den eigenen Verkäufen neu geschätzt wird, und welche Gegenmittel helfen, unter welchen Annahmen?

## Befunde in Kürze (gemessen, mit Bedingungen)

* Auf 150 Zufallsaufgaben (zwei Klassen, billig bucht zuerst, Nachfragen unabhängig, Start 0 bis 1,5 × teures Mittel, 150 Abfahrten, 200 Läufe) verlor die naive
  Rechnung mit Normalfit im Mittel 4,07 Punkte (Median 2,15, 90-%-Quantil 11,03, höchstens 45,1), EM im Mittel 0,40, direktes Nachführen (C/10) 0,38; die Kontrolle, die die Nachfrage sieht, 0,23.
* **Sperrklinke (eigene Herleitung):** Beim empirischen Quantil über die ganze Historie kann y nie steigen, **wenn** die billige Klasse in jeder Abfahrt ihre Grenze füllt.
* Ohne Stichprobenfehler ist beim Basisfall mit m = 40 jedes y von 0 bis 12 ein Fixpunkt (empirisches Quantil; 12 ist das beste), beim Normalfit jedes y von 0 bis 10. Bei kleinerer
  billiger Nachfrage sind es weniger (m = 25: 7 bis 12 bzw. 9 bis 10; m = 15: 11 bis 12 bzw. 11).
* **Gegenfall** (eine gemessene Aufgabe, gegenläufige Nachfrage, Start y = 4): Die naive Rechnung (Normalfit 99,62 %) lag vor EM, Kaplan-Meier, Faktor, Projection
  Detruncation und Nachführen (97,5 bis 99,2 %); ausgebuchte Abfahrten wegzulassen war mit 99,87 % noch besser. Auch die Kontrolle, die die Nachfrage sieht, kam nur auf 98,81 %.
* **Seltener Ausverkauf** (eine gemessene Aufgabe, ausgebucht je nach Regel in 11 bis 15 % der Abfahrten, Starts 4 und 18): alle Regeln über 99,7 %, selbst ohne Schutz 99,3 %.

## Modell

* Eine Abfahrt, C Slots, Klasse 1 teuer (Preis 1), Klasse 2 billig (Preis r). Klasse 2 bucht zuerst, höchstens C − y; Klasse 1 bekommt alles, was frei ist.
* Nachfragen ganzzahlig, über die Abfahrten gleich verteilt, **unabhängig von der Steuerung**; keine Stornos, keine No-Shows, kein Ausweichen auf den anderen Preis.
  Ohne gemeinsamen Tagesfaktor sind die Klassen unabhängig; der Tagesfaktor (je 1/3: 0,5 / 1 / 1,5) macht sie gleichläufig oder gegenläufig.
* Beobachtet werden der Verkauf s der teuren Klasse und „ausgebucht“ (s = frei; der Gleichstand Nachfrage = frei zählt dazu).
* Littlewood in dieser Linie: **größtes y mit P(D1 ≥ y) > r**, auch bei der empirischen Verteilung.
* **Zähleinheit:** erwarteter Erlös je Abfahrt des gerade benutzten y, **exakt** gerechnet, in Prozent des **besten festen y**; zufällig ist nur der Lernweg.
  „Verlust in Punkten“ = 100 minus diese Zahl.
* Feste Werte der App: 30 Slots, teure Nachfrage im Mittel 10, 200 Wiederholungen je Live-Rechnung.

## Methodik

| Regel | Kurz |
|---|---|
| Kontrolle (Normalfit / empirisch) | sieht die Nachfrage selbst, nur als Vergleich |
| naiv (Normalfit / empirisch) | Verkäufe als Nachfrage; Voreinstellung empirisch |
| weglassen | ausgebuchte Abfahrten weglassen, Normalfit; mit weniger als zwei Werten y + 1 |
| Faktor 1,25 / 1,5 | ausgebuchte Verkäufe hochrechnen, Normalfit |
| EM | zensierte Normalverteilung, warm gestartet (in den ersten 21 Abfahrten 40, danach 10 Schritte), Stetigkeitskorrektur c − 0,5; mit weniger als zwei vollständigen Werten y + 1 |
| Projection Detruncation | wie EM mit dem bedingten Median (τ = 0,5) |
| Kaplan-Meier, + 1 Slot probieren | Anteile ohne Verteilungsannahme; probieren, wenn y am Ende der Daten liegt |
| Nachführen (nach van Ryzin/McGill) | θ ← θ + γ_k (1[s ≥ y] − r), ganze Slots per Los, γ_k = C/10 · k^(−0,6) bzw. C/2 · k^(−0,6) |

Die Normalfit-Regeln werden in der App gegen die naive Rechnung mit Normalfit verglichen, Kaplan-Meier gegen die empirische.

**Abstimmung:** Faktor und Schrittweite wurden auf 40 **getrennten** Zufallsaufgaben (eigener Zufalls-Seed) nach dem vorab festgelegten Maßstab „höchster mittlerer
Erlös über 150 Abfahrten“ gewählt: Faktor aus {1,1; 1,25; 1,5; 1,75; 2} → **1,5** (98,89 %, 1,25: 98,64 %), Schritt A · C/30 aus A ∈ {1, 3, 6, 12, 24, 48} → **A = 3, also C/10**
(99,625 %; C/5 liegt mit 99,622 % praktisch gleichauf).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen sind eingefroren (`bez_tabellen.json`, Erzeuger `tools/bez_make_tables.py`, Prüfung mit `--check`) und in `tests/test_claims.py` gegen die Datei und gegen
Neurechnung einzelner Zellen geprüft.

### Basisfall (30 Slots, teure Nachfrage Poisson(10), r = 0,3, 200 Abfahrten, 1000 Läufe; Erlös in % des besten festen y)

| Regel | m = 15, Start 4 | m = 15, Start 18 | m = 25, Start 4 | m = 40, Start 4 | m = 40, Start 18 |
| --- | --- | --- | --- | --- | --- |
| Kontrolle: Nachfrage unzensiert (Normalfit) | 99,98 | 99,96 | 99,85 | 99,80 | 99,86 |
| Kontrolle: Nachfrage unzensiert (empirisch) | 99,97 | 99,95 | 99,82 | 99,76 | 99,82 |
| naiv: Verkäufe als Nachfrage (Normalfit) | 99,98 | 99,96 | 97,76 | 79,73 | 95,61 |
| naiv: Verkäufe als Nachfrage (empirisch) | 99,97 | 99,95 | 96,61 | 79,42 | 95,99 |
| ausgebuchte Abfahrten weglassen | 99,96 | 99,91 | 96,12 | 88,57 | 93,26 |
| ausgebuchte Verkäufe mal 1,25 | 99,96 | 99,94 | 99,73 | 99,43 | 99,71 |
| ausgebuchte Verkäufe mal 1,5 | 99,82 | 99,81 | 98,95 | 98,85 | 98,88 |
| EM (zensierte Normalverteilung) | 99,98 | 99,93 | 99,66 | 99,47 | 99,73 |
| Projection Detruncation (τ = 0,5) | 99,98 | 99,93 | 99,23 | 97,09 | 98,79 |
| Kaplan-Meier | 99,97 | 99,95 | 99,54 | 84,17 | 96,61 |
| Kaplan-Meier + 1 Slot probieren | 99,97 | 99,95 | 99,62 | 96,55 | 96,90 |
| Nachführen, Schritt C/10 · k^(−0,6) | 99,95 | 99,76 | 99,67 | 99,58 | 99,36 |
| Nachführen, Schritt C/2 · k^(−0,6) | 99,81 | 99,78 | 99,38 | 99,30 | 99,35 |

* Start 4, m = 40, naive Rechnung (beide Fassungen): y bleibt im Mittel bei 4,0 bis 4,1 statt 12; 79,4 bis 79,7 % (der festgehaltene Start 4 selbst bringt 79,34 %).
* Start 18, m = 40, naive Rechnung (beide Fassungen): y sinkt im Mittel auf 8,5 bis 9,0; 95,6 bis 96,0 % (18 festgehalten brächte nur 91,37 %).
* Von den Starts 12, 18 und 30 endet y beim selben Mittel (empirisch 8,89, Normalfit 8,4 bis 8,5) und bei rund 95 bis 96 %. Von 0 aus: 63,1 % (empirisch) bzw. 65,8 %.
* Selten ausverkauft (m = 15): ausgebucht je nach Regel in 11 bis 15 % der Abfahrten, alle Regeln über 99,7 %, ohne Schutz 99,31 %.

### Lange Historie (m = 40, Start 4, 1000 Abfahrten, 300 Läufe; Erlös in der jeweiligen Abfahrt)

| Regel | 10 | 50 | 200 | 1000 |
|---|---|---|---|---|
| naiv (Normalfit) | 79,63 | 79,81 | 79,82 | 79,82 |
| weglassen | 94,01 | 90,02 | 86,71 | 83,47 |
| Kaplan-Meier | 79,96 | 81,91 | 87,35 | 94,70 |
| Kaplan-Meier + probieren | 96,12 | 96,31 | 96,81 | 98,18 |
| Projection Detruncation | 96,45 | 97,17 | 97,69 | 98,09 |
| EM | 98,07 | 99,80 | 99,98 | 99,98 |
| Nachführen C/10 | 98,92 | 99,85 | 99,87 | 99,92 |

### 150 Zufallsaufgaben

Slots 15 bis 60, teure Nachfrage 0,15 bis 0,55 × Slots, billige 0,5 bis 1,6 × Slots, Streuung/Mittel 1 bis 3, r 0,2 bis 0,7, Start 0 bis 1,5 × teures Mittel,
150 Abfahrten, 200 Läufe. Verlust in Punkten; „letztes Viertel“ = Abfahrten 114 bis 150.

| Regel | Median | Mittel | 90-%-Quantil | Maximum | letztes Viertel: Median | letztes Viertel: Mittel | letztes Viertel: über 1 Punkt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Kontrolle: Nachfrage unzensiert (Normalfit) | 0,21 | 0,23 | 0,41 | 0,6 | 0,06 | 0,07 | 0 % |
| Kontrolle: Nachfrage unzensiert (empirisch) | 0,23 | 0,24 | 0,44 | 0,6 | 0,04 | 0,05 | 0 % |
| naiv: Verkäufe als Nachfrage (Normalfit) | 2,15 | 4,07 | 11,03 | 45,1 | 2,13 | 3,89 | 68 % |
| naiv: Verkäufe als Nachfrage (empirisch) | 2,35 | 4,66 | 12,62 | 45,9 | 2,29 | 4,60 | 67 % |
| ausgebuchte Abfahrten weglassen | 3,54 | 4,44 | 10,13 | 18,5 | 3,97 | 4,89 | 78 % |
| ausgebuchte Verkäufe mal 1,25 | 0,33 | 1,05 | 1,38 | 40,1 | 0,11 | 0,70 | 10 % |
| ausgebuchte Verkäufe mal 1,5 | 0,66 | 0,76 | 1,20 | 8,4 | 0,49 | 0,54 | 11 % |
| EM (zensierte Normalverteilung) | 0,26 | 0,40 | 0,96 | 3,5 | 0,06 | 0,07 | 0 % |
| Projection Detruncation (τ = 0,5) | 0,66 | 1,08 | 2,75 | 6,7 | 0,49 | 0,78 | 30 % |
| Kaplan-Meier | 0,60 | 2,09 | 5,77 | 38,9 | 0,18 | 1,43 | 27 % |
| Kaplan-Meier + 1 Slot probieren | 0,58 | 0,98 | 2,23 | 7,5 | 0,17 | 0,59 | 20 % |
| Nachführen, Schritt C/10 · k^(−0,6) | 0,26 | 0,38 | 0,80 | 3,1 | 0,10 | 0,11 | 0 % |
| Nachführen, Schritt C/2 · k^(−0,6) | 0,63 | 0,62 | 0,88 | 1,1 | 0,29 | 0,30 | 0 % |

Gepaart gegen die naive Rechnung mit Normalfit (Gewinn in Punkten): EM +3,68 (SE 0,43), um mehr als 0,05 Punkte besser auf 127, schlechter auf 1 Aufgaben; Nachführen C/10 +3,70 (SE 0,44), um mehr als 0,05 Punkte besser auf 124, schlechter auf 4 Aufgaben; naiv (empirisch) −0,58 (SE 0,12), um mehr als 0,05 Punkte besser auf 43, schlechter auf 86 Aufgaben; weglassen −0,37 (SE 0,29), um mehr als 0,05 Punkte besser auf 23, schlechter auf 115 Aufgaben.

101 der 150 Aufgaben starten unter dem besten Niveau (letztes Viertel, naiv Normalfit: Median 2,70, Mittel 5,00), 49 ab dem besten (Median 1,47, Mittel 1,61).

### Benannte Falle: ausgebuchte Abfahrten weglassen

Ausgebuchte Abfahrten wegzulassen war auf den 150 Aufgaben im Median (3,54 gegen 2,15 Punkte) und im Mittel (4,44 gegen 4,07) schlechter als die naive Rechnung (Normalfit), auf 115 Aufgaben schlechter und auf 23 besser; im 90-%-Quantil (10,13 gegen 11,03) und im Maximum (18,5 gegen 45,1) war es besser. Im Basisfall hängt es von der Zelle ab: mit m = 40 war es bei Start 18 schlechter und bei Start 4 besser, mit m = 25 und Start 4 schlechter (96,12 gegen 97,76 %), mit m = 15 lagen beide weniger als 0,1 Punkte auseinander. In der gegenläufigen Aufgabe war es die beste Regel.

### Gemeinsamer Tagesfaktor (m = 30, teure 10, r = 0,3, Start 4, 400 Abfahrten, 600 Läufe; Erlös aller Abfahrten in %)

| Regel | unabhängig | gleichläufig | gegenläufig | nur die teure schwankt |
| --- | --- | --- | --- | --- |
| Kontrolle: Nachfrage unzensiert (Normalfit) | 99,90 | 99,47 | 98,81 | 99,84 |
| Kontrolle: Nachfrage unzensiert (empirisch) | 99,89 | 99,43 | 98,75 | 99,78 |
| naiv: Verkäufe als Nachfrage (Normalfit) | 92,39 | 88,21 | 99,62 | 91,59 |
| naiv: Verkäufe als Nachfrage (empirisch) | 87,45 | 85,57 | 99,42 | 88,21 |
| ausgebuchte Abfahrten weglassen | 91,59 | 86,69 | 99,87 | 87,26 |
| ausgebuchte Verkäufe mal 1,25 | 99,77 | 97,49 | 98,69 | 99,11 |
| ausgebuchte Verkäufe mal 1,5 | 98,92 | 99,58 | 97,53 | 99,38 |
| EM (zensierte Normalverteilung) | 99,76 | 98,40 | 98,78 | 99,52 |
| Projection Detruncation (τ = 0,5) | 98,63 | 94,37 | 99,16 | 97,44 |
| Kaplan-Meier | 98,92 | 95,39 | 98,60 | 98,52 |
| Kaplan-Meier + 1 Slot probieren | 99,41 | 96,30 | 98,61 | 99,13 |
| Nachführen, Schritt C/10 · k^(−0,6) | 99,75 | 99,24 | 98,75 | 99,65 |
| Nachführen, Schritt C/2 · k^(−0,6) | 99,53 | 99,43 | 98,22 | 99,52 |

* Beim gegenläufigen Fall stieg y von 4 auf 11,1 bis 11,2 (beide naiven Fassungen): Die Sperrklinke greift nicht, wenn die billige Klasse ihre Grenze verfehlt.
* Auch Littlewood mit der wahren Randverteilung der teuren Klasse ist dort nicht optimal (y = 13 statt 10, 98,66 %); dass die Verzerrung der naiven Rechnung in die richtige
  Richtung geht, ist eine **Deutung**, keine gemessene Ursache.
* Dieselbe Aufgabe von Start 10, 18 und 30: Die naive Rechnung (Normalfit 99,53 bis 99,63 %) bleibt vor den schätzenden Korrekturen, weglassen bleibt am besten
  (99,76 bis 99,91 %). Das Nachführen mit C/10 hängt dort vom Start ab (Start 30: 93,74 %).

### Streuung der teuren Klasse (die Normalannahme passt nicht; teure Nachfrage mit Varianz / Mittel s, m = 40, 200 Abfahrten, 1000 Läufe; Erlös aller Abfahrten in %)

| s | r | Start | naiv empirisch | naiv Normalfit | EM | Kaplan-Meier | KM probieren | Faktor 1,5 | Nachführen C/10 | Nachführen C/2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 0,15 | 4 | 66,8 | 79,4 | 98,5 | 72,5 | 88,9 | 99,1 | 98,5 | 99,3 |
| 4 | 0,15 | 18 | 84,6 | 90,2 | 99,2 | 86,9 | 88,7 | 99,3 | 99,8 | 99,4 |
| 4 | 0,50 | 4 | 94,2 | 94,2 | 99,6 | 95,9 | 97,8 | 99,4 | 99,7 | 99,4 |
| 1 | 0,15 | 4 | 65,1 | 73,9 | 99,1 | 71,8 | 92,7 | 98,9 | 99,4 | 99,3 |
| 2 | 0,15 | 4 | 66,2 | 76,3 | 98,9 | 72,3 | 90,9 | 99,1 | 99,2 | 99,3 |
| 3 | 0,15 | 4 | 66,7 | 78,8 | 98,7 | 72,4 | 89,8 | 99,1 | 98,8 | 99,3 |

* s = 4, r = 0,15, Start 4: EM 98,45 %, das Nachführen mit C/10 liegt gleichauf. Bei Poisson (s = 1, sonst gleich, aber mit anderem besten y) kam EM auf 99,08 %; mit der breiten
  Verteilung verlor es in dieser Messung also 1,55 statt 0,92 Punkte.
* Die naive Rechnung und Kaplan-Meier ohne Probieren verlieren bei r = 0,15 und Start 4 bei allen gemessenen s viel.

## Ehrliche Grenzen

* Alle Zahlen sind simuliert und gelten nur für die genannten Aufgaben. Gegenläufige Nachfrage und seltener Ausverkauf sind je **eine** Aufgabenfamilie.
* Nicht gemessen: mehr als zwei Klassen, andere Buchungsreihenfolge, Nachfrage mit Trend oder Saison, gleitendes Fenster, Buy-down, Stornos.
* Das EM rechnet mit einer Normalverteilung; ein EM mit der Zählverteilung der Wahrheit ist nicht gemessen.
* Das Nachführen braucht keine Verteilungsform, aber stationäre Nachfrage und „billig zuerst“; die Konvergenzbedingungen der Quelle sind hier nicht geprüft.
  Die Abstimmung der Schrittweite überträgt sich nicht überall (verkehrte Verteilung mit r = 0,15, Start 4, s = 2 bis 4: C/2 besser als C/10).
* Die Sperrklinke ist eine eigene Herleitung für das empirische Quantil; für den Normalfit gilt sie nicht: Dort steigt y in der Voreinstellung gelegentlich,
  auch nach Abfahrten, in denen die billige Klasse ihre Grenze füllt.

## Befunde und Korrekturen

Fünf naheliegende Erwartungen, die die Messung nicht oder nur eingeschränkt stützt:

* **„Die Zensur zu korrigieren ist immer besser, als naiv zu rechnen.“** Nicht in der gemessenen gegenläufigen Aufgabe (Start y = 4): Die naive Rechnung mit Normalfit kam auf
  99,62 %, die schätzenden Korrekturen auf 97,5 bis 99,2 % (alle Abfahrten). Im letzten Viertel lagen die naive Rechnung bei 99,67 % und weglassen bei 99,97 %.
* **„EM ist nie schlechter als die naive Rechnung.“** Auf den 150 Zufallsaufgaben war EM gegen die naive Rechnung mit Normalfit um mehr als 0,05 Punkte besser auf 127 und
  schlechter auf 1 Aufgabe; beim Nachführen mit C/10 sind es 124 und 4.
* **„Die abgestimmte Schrittweite hält auch den größten Verlust klein.“** Auf den 150 Aufgaben verlor das Nachführen mit C/10 im Mittel 0,38 Punkte, höchstens aber 3,1; mit
  C/2 waren es im Mittel 0,62 und höchstens 1,1.
* **„Passt die Normalannahme nicht, ist das Nachführen, das keine Form braucht, dem EM überlegen.“** Bei s = 4, r = 0,15, Start 4 lagen Nachführen C/10 (98,49 %) und EM
  (98,45 %) gleichauf; erst C/2 erreichte 99,30 %. In den anderen fünf gemessenen Zellen lag C/10 um 0,15 bis 0,6 Punkte über EM.
* **„Wer zu niedrig startet, bei dem steigt y nicht mehr.“** Im Basisfall mit m = 40 und Start 4 steigt y in einzelnen Wiederholungen, weil die billige Klasse ihre Grenze
  nicht immer füllt; im Mittel bleibt y trotzdem bei 4,0 bis 4,1 statt 12.

## Verifikation

Zahl der Tests: 215. Ebenen: kleine Einheiten mit Mini-Instanzen (Handbeispiel mit sechs Abfahrten), Orakel gegen die Definition (Aufzählung des Erlöses,
Simulation einzelner Buchungsanfragen, Likelihood-Raster für das EM, Schleifenrechnung für Kaplan-Meier), Eigenschaften (Sperrklinke auf Zufallsfolgen mit Gegenprobe),
Randfälle, Verdikte, Presets, AppTest, Kopien der Originale und die Zahlen dieser README (`tests/test_claims.py`). Alle eingefrorenen Teile prüft zusätzlich
`python tools/bez_make_tables.py --check` (einige Minuten, nicht Teil der Testsuite).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App: eine Historie, fünf Experimente, Grenzen, Formeln |
| `bez_constants.py`, `bez_presets.py` | Regler, Presets, Permalink |
| `bez_world.py` | Verteilungen, exakter Erlös je y, Nachfragefolgen, eine Abfahrt |
| `bez_loop.py` | die Regeln der Schleife, Kennzahlen, Fixpunkte ohne Stichprobenfehler |
| `bez_estimators.py` | Blockfassungen: Littlewood empirisch, Normalfit, Kaplan-Meier, Faktor |
| `bez_em.py` | Original der Linie: EM und Projection Detruncation für zensierte Normalverteilungen (nur numpy) |
| `bez_regeln.py`, `bez_nachfuehren.py` | unveränderte Kopien der Originale aus `schutzniveau-demo` |
| `bez_rng.py` | SplitMix64 mit Blockfassung |
| `bez_raster.py`, `bez_tables.py`, `bez_tabellen.json` | Messreihen und eingefrorene Zahlen |
| `tools/bez_make_tables.py` | Erzeuger der Tabellen (`--check`, `--nur TEIL`) |
| `bez_evaluation.py` | Auswertung und Verdikte (reine Funktionen) |
| `bez_visualization.py`, `bez_layout.py` | Plotly-Abbildungen, fester Kopf |
| `modul_frisch.py` | Hilfsmodule nach einem Update neu laden |
| `tests/` | Einheiten, Orakel, Eigenschaften, Randfälle, Verdikte, Presets, Layout, AppTest, Kopien, Zahlen dieser README |

## Bewusst nicht umgesetzt

* Schätzervergleich auf festen Daten (`zensierte-nachfrage-demo` vergleicht naiv, Kaplan-Meier und zensiertes Lognormal am Bestellproblem).
* Wahlmodelle und Buy-down (`spiral-down-demo`), Netze, Überbuchung.
* EM mit der Zählverteilung der Wahrheit, gleitende Fenster, Doppelglättung.

## Literatur

* Littlewood 1972 (AGIFORS), Nachdruck J. Revenue and Pricing Management 4 (2005); Original nicht gelesen.
* van Ryzin und McGill 2000, Management Science 46(6), 760–775: Grundlage des Nachführens (in Teilen gelesen).
* Guo, Xiao und Li 2012, Unconstraining methods in revenue management systems, Advances in Operations Research: Übersicht zu EM, Projection Detruncation (Hopperstad) und den
  naiven Varianten (in Teilen gelesen).

## Lokal ausführen

Entwickelt mit Python 3.14.

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Repository: [github.com/sebastianhanisch-net/buchungsdaten-entzensieren-demo](https://github.com/sebastianhanisch-net/buchungsdaten-entzensieren-demo)

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
