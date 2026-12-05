"""Jede Zahl der README (und die Kernsätze der App) gegen die eingefrorenen Tabellen und gegen eine Neurechnung.

Aufbau: (1) die README-Tabellen werden aus `bez_tabellen.json` neu formatiert und Zeile für Zeile gesucht; (2) die Sätze im Fließtext werden als
Bedingungen auf der Datei geprüft; (3) ausgewählte Teile werden neu gerechnet und mit der Datei verglichen (Toleranz 0,05 wie im Erzeuger).
Die ganze Datei prüft `tools/bez_make_tables.py --check`."""

from pathlib import Path

import numpy as np
import pytest

import bez_estimators as E
import bez_evaluation as ev
import bez_loop as L
import bez_raster as R
import bez_tables as T
from bez_evaluation import de
from bez_world import baue_welt

WURZEL = Path(__file__).resolve().parent.parent
README = (WURZEL / "README.md").read_text(encoding="utf-8")
APP = (WURZEL / "app.py").read_text(encoding="utf-8")
D = T.lade()
TOL = 0.05


# --- Formatierer der README-Tabellen -------------------------------------------------------------------------------------------------------

def zeile(*zellen):
    return "| " + " | ".join(str(z) for z in zellen) + " |"


def tabelle_basis():
    spalten = D["basis"]["spalten"]
    kopf = zeile("Regel", *[f"m = {s['m']}, Start {s['y0']}" for s in spalten])
    return [kopf, zeile(*["---"] * (len(spalten) + 1))] + [zeile(L.NAMEN[n], *[de(s["regeln"][n]["mittel"], 2) for s in spalten]) for n in L.REGELN]


def tabelle_raster():
    zeilen = [zeile("Regel", "Median", "Mittel", "90-%-Quantil", "Maximum", "letztes Viertel: Median", "letztes Viertel: Mittel", "letztes Viertel: über 1 Punkt"),
              zeile(*["---"] * 8)]
    for n in L.REGELN:
        a, b = T.raster_statistik(D, n, 0), T.raster_statistik(D, n, 1)
        zeilen.append(zeile(L.NAMEN[n], de(a["median"], 2), de(a["mittel"], 2), de(a["q90"], 2), de(a["max"], 1),
                            de(b["median"], 2), de(b["mittel"], 2), f"{de(b['ueber1'], 0)} %"))
    return zeilen


ABH_KOPF = {"unabhaengig": "unabhängig", "gleichlaeufig": "gleichläufig", "gegenlaeufig": "gegenläufig", "teure_schwankt": "nur die teure schwankt"}


def tabelle_abh():
    kopf = [zeile("Regel", *[ABH_KOPF[a] for a in T.ARTEN]), zeile(*["---"] * (len(T.ARTEN) + 1))]
    return kopf + [zeile(L.NAMEN[n], *[de(D["abhaengig"][a]["starts"]["4"]["regeln"][n]["mittel"], 2) for a in T.ARTEN]) for n in L.REGELN]


VERKEHRT_SPALTEN = (("naiv empirisch", "naiv_emp"), ("naiv Normalfit", "naiv_normal"), ("EM", "em"), ("Kaplan-Meier", "km"), ("KM probieren", "km_probe"),
                    ("Faktor 1,5", "faktor150"), ("Nachführen C/10", "nach_c10"), ("Nachführen C/2", "nach_c2"))


def tabelle_verkehrt():
    kopf = [zeile("s", "r", "Start", *[k for k, _ in VERKEHRT_SPALTEN]), zeile(*["---"] * (3 + len(VERKEHRT_SPALTEN)))]
    return kopf + [zeile(de(f["streuung"], 0), de(f["r"], 2), f["y0"], *[de(f["regeln"][n]["mittel"], 1) for _, n in VERKEHRT_SPALTEN])
                   for f in D["verkehrt"]["faelle"]]


def paarvergleich(regel):
    """Gepaarte Differenz Verlust naiv (Normalfit) minus Verlust der Regel über die 150 Aufgaben: Mittel, SE, besser, schlechter."""
    d = np.array([a["verlust"]["naiv_normal"][0] - a["verlust"][regel][0] for a in D["raster"]["aufgaben"]])
    return float(d.mean()), float(d.std() / np.sqrt(d.size)), int((d > 0.05).sum()), int((d < -0.05).sum())


def satz_paar():
    teile = []
    for n, name in (("em", "EM"), ("nach_c10", "Nachführen C/10"), ("naiv_emp", "naiv (empirisch)"), ("weglassen", "weglassen")):
        m, se, besser, schlechter = paarvergleich(n)
        vorz = "+" if m >= 0 else "−"
        teile.append(f"{name} {vorz}{de(abs(m), 2)} (SE {de(se, 2)}), um mehr als 0,05 Punkte besser auf {besser}, schlechter auf {schlechter} Aufgaben")
    return "Gepaart gegen die naive Rechnung mit Normalfit (Gewinn in Punkten): " + "; ".join(teile) + "."


def satz_start():
    aufgaben = D["raster"]["aufgaben"]
    unter = sum(a["y0"] < a["y_best"] for a in aufgaben)
    a = T.raster_statistik(D, "naiv_normal", 1, lambda x: x["y0"] < x["y_best"])
    b = T.raster_statistik(D, "naiv_normal", 1, lambda x: x["y0"] >= x["y_best"])
    return (f"{unter} der 150 Aufgaben starten unter dem besten Niveau (letztes Viertel, naiv Normalfit: Median {de(a['median'], 2)}, Mittel {de(a['mittel'], 2)}), "
            f"{150 - unter} ab dem besten (Median {de(b['median'], 2)}, Mittel {de(b['mittel'], 2)}).")


def satz_kurz():
    n = T.raster_statistik(D, "naiv_normal")
    return (f"im Mittel {de(n['mittel'], 2)} Punkte (Median {de(n['median'], 2)}, 90-%-Quantil {de(n['q90'], 2)}, höchstens {de(n['max'], 1)}), "
            f"EM im Mittel {de(T.raster_statistik(D, 'em')['mittel'], 2)}, direktes Nachführen (C/10) {de(T.raster_statistik(D, 'nach_c10')['mittel'], 2)}; "
            f"die Kontrolle, die die Nachfrage sieht, {de(T.raster_statistik(D, 'kontrolle_normal')['mittel'], 2)}.")


def satz_falle():
    w, n = T.raster_statistik(D, "weglassen"), T.raster_statistik(D, "naiv_normal")
    _, _, besser, schlechter = paarvergleich("weglassen")
    return (f"Ausgebuchte Abfahrten wegzulassen war auf den 150 Aufgaben im Median ({de(w['median'], 2)} gegen {de(n['median'], 2)} Punkte) und im Mittel "
            f"({de(w['mittel'], 2)} gegen {de(n['mittel'], 2)}) schlechter als die naive Rechnung (Normalfit), auf {schlechter} Aufgaben schlechter und auf {besser} besser; "
            f"im 90-%-Quantil ({de(w['q90'], 2)} gegen {de(n['q90'], 2)}) und im Maximum ({de(w['max'], 1)} gegen {de(n['max'], 1)}) war es besser.")


# --- (1) README-Tabellen und erzeugte Sätze --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tabelle", [tabelle_basis, tabelle_raster, tabelle_abh, tabelle_verkehrt])
def test_readme_tabellen_stimmen_mit_der_datei(tabelle):
    block = "\n".join(tabelle())
    assert block in README


@pytest.mark.parametrize("satz", [satz_paar, satz_start, satz_kurz, satz_falle])
def test_readme_saetze_stimmen_mit_der_datei(satz):
    assert satz() in README


def test_readme_hat_keine_platzhalter():
    for wort in ("RASTER_", "_TABELLE", "VERIFIKATION"):
        assert wort not in README


def test_readme_befunde_und_korrekturen():
    """Jede Zahl des Abschnitts „Befunde und Korrekturen“ gegen die Datei."""
    abschnitt = " ".join(README.split("## Befunde und Korrekturen\n")[1].split("\n## ")[0].split())
    g = D["abhaengig"]["gegenlaeufig"]["starts"]["4"]["regeln"]
    schaetzend = [g[n]["mittel"] for n in ("em", "km", "km_probe", "faktor125", "faktor150", "pd", "nach_c10", "nach_c2")]
    em, c10 = paarvergleich("em"), paarvergleich("nach_c10")
    a, b = T.raster_statistik(D, "nach_c10"), T.raster_statistik(D, "nach_c2")
    v = next(f["regeln"] for f in D["verkehrt"]["faelle"] if (f["streuung"], f["r"], f["y0"]) == (4.0, 0.15, 4))
    basis = next(s for s in D["basis"]["spalten"] if (s["m"], s["y0"]) == (40, 4))
    y_ende = sorted(basis["regeln"][n]["y_ende"] for n in ("naiv_normal", "naiv_emp"))
    assert y_ende[0] > 4.0                                          # im Mittel über 4: in einzelnen Wiederholungen ist y gestiegen
    for stueck in (
            f"Normalfit kam auf {de(g['naiv_normal']['mittel'], 2)} %, die schätzenden Korrekturen auf {de(min(schaetzend), 1)} bis {de(max(schaetzend), 1)} %",
            f"bei {de(g['naiv_normal']['spaet'], 2)} % und weglassen bei {de(g['weglassen']['spaet'], 2)} %",
            f"besser auf {em[2]} und schlechter auf {em[3]} Aufgabe; beim Nachführen mit C/10 sind es {c10[2]} und {c10[3]}.",
            f"C/10 im Mittel {de(a['mittel'], 2)} Punkte, höchstens aber {de(a['max'], 1)}; mit C/2 waren es im Mittel {de(b['mittel'], 2)} und höchstens {de(b['max'], 1)}.",
            f"Nachführen C/10 ({de(v['nach_c10']['mittel'], 2)} %) und EM ({de(v['em']['mittel'], 2)} %) gleichauf; erst C/2 erreichte {de(v['nach_c2']['mittel'], 2)} %.",
            f"bleibt y trotzdem bei {de(y_ende[0], 1)} bis {de(y_ende[1], 1)} statt {basis['y_best']}."):
        assert stueck in abschnitt, stueck
    assert abs(v["nach_c10"]["mittel"] - v["em"]["mittel"]) < 0.1


# --- (2) Aussagen im Fließtext ------------------------------------------------------------------------------------------------------------

def test_basisfall_aussagen():
    spalten = {(s["m"], s["y0"]): s for s in D["basis"]["spalten"]}
    s4, s18 = spalten[(40, 4)], spalten[(40, 18)]
    assert s4["y_best"] == s18["y_best"] == 12
    naiv4 = [s4["regeln"][n] for n in ("naiv_normal", "naiv_emp")]
    assert all(4.0 <= z["y_ende"] <= 4.15 and 79.35 <= z["mittel"] <= 79.75 for z in naiv4)
    assert de(s4["start_fest"], 2) == "79,34" and "79,34" in README
    naiv18 = [s18["regeln"][n] for n in ("naiv_normal", "naiv_emp")]
    assert all(8.45 <= z["y_ende"] <= 9.05 and 95.55 <= z["mittel"] <= 96.05 for z in naiv18)
    assert de(s18["start_fest"], 2) == "91,37" and "91,37" in README
    for start in (4, 18):                                        # die beiden Sätze nennen, für welche Regeln sie gelten
        assert f"Start {start}, m = 40, naive Rechnung (beide Fassungen): y" in README


def test_selten_ausverkauft_aussagen():
    for y0 in (4, 18):
        s = next(x for x in D["basis"]["spalten"] if x["m"] == 15 and x["y0"] == y0)
        assert all(z["mittel"] > 99.7 for z in s["regeln"].values())
        assert all(10.5 <= z["voll"] <= 15.0 for z in s["regeln"].values())
        assert de(s["ohne_schutz"], 2) == "99,31"


def test_starts_aussagen():
    st = D["starts"]
    for y in ("12", "18", "30"):
        assert de(st[y]["regeln"]["naiv_emp"]["y_ende"], 2) == "8,89"
        assert 8.4 <= st[y]["regeln"]["naiv_normal"]["y_ende"] <= 8.55
        assert all(95.3 <= st[y]["regeln"][n]["mittel"] <= 96.0 for n in ("naiv_emp", "naiv_normal"))
    assert de(st["0"]["regeln"]["naiv_emp"]["mittel"], 1) == "63,1" and de(st["0"]["regeln"]["naiv_normal"]["mittel"], 1) == "65,8"


def test_lange_historie_tabelle_in_der_readme():
    for kurz, n in (("naiv (Normalfit)", "naiv_normal"), ("weglassen", "weglassen"), ("Kaplan-Meier", "km"), ("Kaplan-Meier + probieren", "km_probe"),
                    ("Projection Detruncation", "pd"), ("EM", "em"), ("Nachführen C/10", "nach_c10")):
        assert zeile(kurz, *[de(p, 2) for p in D["lang"][n]["punkte"]]) in README, kurz


def test_gegenlaeufig_aussagen():
    g = D["abhaengig"]["gegenlaeufig"]
    r = g["starts"]["4"]["regeln"]
    naiv = r["naiv_normal"]["mittel"]
    andere = [r[n]["mittel"] for n in ("em", "km", "km_probe", "faktor125", "faktor150", "pd", "nach_c10", "nach_c2")]
    assert all(x < naiv - 0.1 for x in andere)
    assert de(min(andere), 1) == "97,5" and de(max(andere), 1) == "99,2" and "97,5 bis 99,2" in README
    assert de(naiv, 2) == "99,62" and de(r["weglassen"]["mittel"], 2) == "99,87"
    assert r["weglassen"]["mittel"] == max(z["mittel"] for z in r.values())
    assert de(r["naiv_normal"]["spaet"], 2) == "99,67" and de(r["weglassen"]["spaet"], 2) == "99,97"
    assert de(r["kontrolle_normal"]["mittel"], 2) == "98,81"
    assert all(11.1 <= r[n]["y_ende"] <= 11.25 for n in ("naiv_normal", "naiv_emp"))
    assert (g["y_best"], g["y_rand"], de(g["anteil_y_rand"], 2)) == (10, 13, "98,66")
    for y0 in ("10", "18", "30"):
        s = g["starts"][y0]["regeln"]
        assert all(s[n]["mittel"] < s["naiv_normal"]["mittel"] for n in ("em", "km", "km_probe", "faktor125", "faktor150", "pd"))
        assert s["weglassen"]["mittel"] == max(z["mittel"] for z in s.values())
    n_werte = [g["starts"][y]["regeln"]["naiv_normal"]["mittel"] for y in ("10", "18", "30")]
    w_werte = [g["starts"][y]["regeln"]["weglassen"]["mittel"] for y in ("10", "18", "30")]
    assert (de(min(n_werte), 2), de(max(n_werte), 2), de(min(w_werte), 2), de(max(w_werte), 2)) == ("99,53", "99,63", "99,76", "99,91")
    assert de(g["starts"]["30"]["regeln"]["nach_c10"]["mittel"], 2) == "93,74"


def test_verkehrt_aussagen():
    faelle = {(f["streuung"], f["r"], f["y0"]): f["regeln"] for f in D["verkehrt"]["faelle"]}
    for s in (2.0, 3.0, 4.0):
        r = faelle[(s, 0.15, 4)]
        assert r["nach_c2"]["mittel"] > r["nach_c10"]["mittel"]
    r = faelle[(4.0, 0.15, 4)]
    assert abs(r["em"]["mittel"] - r["nach_c10"]["mittel"]) < 0.1
    assert (de(r["em"]["mittel"], 2), de(faelle[(1.0, 0.15, 4)]["em"]["mittel"], 2)) == ("98,45", "99,08")
    assert faelle[(4.0, 0.15, 18)]["nach_c10"]["mittel"] > faelle[(4.0, 0.15, 18)]["nach_c2"]["mittel"]
    assert faelle[(4.0, 0.5, 4)]["nach_c10"]["mittel"] > faelle[(4.0, 0.5, 4)]["nach_c2"]["mittel"]
    verlust = [de(100 - faelle[(s, 0.15, 4)]["em"]["mittel"], 2) for s in (4.0, 1.0)]
    assert f"also {verlust[0]} statt {verlust[1]} Punkte" in README
    uebrige = [v["nach_c10"]["mittel"] - v["em"]["mittel"] for k, v in faelle.items() if k != (4.0, 0.15, 4)]
    assert len(uebrige) == 5 and (de(min(uebrige), 2), de(max(uebrige), 1)) == ("0,15", "0,6")
    assert "In den anderen fünf gemessenen Zellen lag C/10 um 0,15 bis 0,6 Punkte über EM" in README
    assert "Streuung/Mittel 2 bis 4 lag C/2 darüber" in APP and "Nachführen C/2" in APP


def test_projection_detruncation_hinter_em_wo_behauptet():
    for s in D["basis"]["spalten"]:
        if s["m"] in (25, 40):
            assert s["regeln"]["pd"]["mittel"] < s["regeln"]["em"]["mittel"]
    assert T.raster_statistik(D, "pd")["mittel"] > T.raster_statistik(D, "em")["mittel"]
    assert "im Basisfall (m = 25 und 40) und auf den 150 Aufgaben hinter EM" in APP


def test_weglassen_im_basisfall_je_zelle():
    """Der Satz zur benannten Falle nennt jede Basiszelle; keine Verallgemeinerung von m = 40 auf den ganzen Basisfall."""
    z = {(s["m"], s["y0"]): s["regeln"] for s in D["basis"]["spalten"]}
    diff = {k: v["weglassen"]["mittel"] - v["naiv_normal"]["mittel"] for k, v in z.items()}
    assert diff[(40, 18)] < -0.1 < 0.1 < diff[(40, 4)] and diff[(25, 4)] < -0.1
    assert abs(diff[(15, 4)]) < 0.1 and abs(diff[(15, 18)]) < 0.1
    paar = (de(z[(25, 4)]["weglassen"]["mittel"], 2), de(z[(25, 4)]["naiv_normal"]["mittel"], 2))
    assert paar == ("96,12", "97,76") and "(96,12 gegen 97,76 %)" in README
    assert "mit m = 25 und Start 4 schlechter" in README and "mit m = 25 und Start 4 schlechter" in APP


def test_fixpunkte_bei_kleinerer_billiger_nachfrage():
    for m, empirisch, normal in ((25, range(7, 13), range(9, 11)), (15, range(11, 13), range(11, 12))):
        welt = baue_welt(T.C_BASIS, m, T.M_TEUER, T.R_BASIS)
        assert L.fixpunkte(welt, True) == list(empirisch) and L.fixpunkte(welt, False) == list(normal)
    assert "m = 25: 7 bis 12 bzw. 9 bis 10; m = 15: 11 bis 12 bzw. 11" in README
    assert "beim Basisfall mit m = 40 jedes y von 0 bis 12" in README


def test_buy_down_und_voraussetzung_weglassen_in_der_app():
    assert "wer den teuren Preis zahlen würde, greift nicht zum offenen billigen" in APP
    assert "Ausweichen auf den teuren Preis" not in APP and "Zensur zufällig" not in APP
    assert "hängt nicht von der Höhe der Nachfrage ab" in APP


def test_weglassen_ist_auch_bei_unabhaengiger_grenze_verzerrt():
    """Begründung der Voraussetzung: D ~ Poisson(10), Grenze c unabhängig von D; behalten wird nur D < c, das Mittel sinkt."""
    pmf = np.array([np.exp(-10.0)])
    for k in range(1, 60):
        pmf = np.append(pmf, pmf[-1] * 10.0 / k)
    d = np.arange(pmf.size)
    for grenzen in ((12,), (8, 10, 12, 14, 16)):
        gewicht = sum(np.where(d < c, pmf, 0.0) for c in grenzen)
        assert float((d * gewicht).sum() / gewicht.sum()) < 9.0


def test_app_falle_saetze_gelten():
    w, n = T.raster_statistik(D, "weglassen"), T.raster_statistik(D, "naiv_normal")
    assert w["median"] > n["median"] and w["mittel"] > n["mittel"] and w["q90"] < n["q90"] and w["max"] < n["max"]
    b = D["basis"]["spalten"]
    assert (b[3]["m"], b[3]["y0"], b[4]["m"], b[4]["y0"]) == (40, 4, 40, 18)
    assert b[4]["regeln"]["weglassen"]["mittel"] < b[4]["regeln"]["naiv_normal"]["mittel"]
    assert b[3]["regeln"]["weglassen"]["mittel"] > b[3]["regeln"]["naiv_normal"]["mittel"]


def test_abstimmung_ergibt_die_genannten_werte():
    a = D["abstimmen"]
    assert a["faktoren"][int(np.argmax(a["faktor"]))] == 1.5
    assert a["schritte"][int(np.argmax(a["schritt"]))] == 3.0                  # 3 * C / 30 = C / 10
    assert (de(max(a["faktor"]), 2), de(a["faktor"][1], 2)) == ("98,89", "98,64")
    assert (de(max(a["schritt"]), 3), de(a["schritt"][2], 3)) == ("99,625", "99,622")
    for text in ("98,89", "98,64", "99,625", "99,622"):
        assert text in README
    assert R.SEED_ABSTIMMEN != R.SEED_RASTER and "40 getrennten" in APP.replace("{T.R.N_ABSTIMMEN}", "40")


def test_fixpunkte_ohne_stichprobenfehler():
    welt = baue_welt(T.C_BASIS, 40, T.M_TEUER, T.R_BASIS)
    assert welt.y_best == 12
    assert L.fixpunkte(welt, True) == list(range(13))
    assert L.fixpunkte(welt, False) == list(range(11))
    assert "jedes y von 0 bis 12 ein Fixpunkt" in README and "jedes y von 0 bis 10" in README
    assert "m = 40" in README


def test_sperrklinke_gelegentliche_anstiege_beim_normalfit_und_empirisch():
    """README und App: beim Normalfit steigt y in der Voreinstellung auch nach Abfahrten mit gefüllter billiger Grenze."""
    assert E.letzte_wahre_spalte(np.array([True, True, False])) == 1
    s = ev.Settings(fassung="normal")
    assert (s.y0, s.m) == (18, 40)
    welt = ev.welt_von(s)
    nachfrage = ev.nachfrage_von(s, welt)
    y = L.lauf_schleife("naiv_normal", welt, nachfrage, s.y0).y
    voll = nachfrage.billig[:-1] >= welt.C - y[:-1]
    assert int(((np.diff(y, axis=0) > 0) & voll).sum()) > 0
    assert "auch nach Abfahrten, in denen die billige Klasse ihre Grenze füllt" in " ".join(README.split())
    assert "Dort kann y auch dann steigen, wenn die billige Klasse ihre Grenze füllt" in APP
    st = D["starts"]["0"]["regeln"]
    assert st["naiv_emp"]["y_ende"] > 0 and st["naiv_normal"]["y_ende"] > 0


# --- (3) Neurechnung ausgewählter Teile ----------------------------------------------------------------------------------------------------

def _gleich(alt, neu, pfad=""):
    if isinstance(neu, dict):
        assert set(alt) == set(neu), pfad
        for k in neu:
            _gleich(alt[k], neu[k], f"{pfad}.{k}")
    elif isinstance(neu, (list, tuple)):
        assert len(alt) == len(neu), pfad
        for i, (a, n) in enumerate(zip(alt, neu)):
            _gleich(a, n, f"{pfad}[{i}]")
    elif isinstance(neu, float) or isinstance(alt, float):
        assert abs(alt - neu) <= TOL, f"{pfad}: {alt} gegen {neu}"
    else:
        assert alt == neu, pfad


@pytest.mark.parametrize("teil", ["abstimmen", "starts"])
def test_neurechnung_kleiner_teile(teil):
    _gleich(D[teil], T.TEILE[teil]())


def test_neurechnung_basisfall_start_4():
    welt = baue_welt(T.C_BASIS, 40, T.M_TEUER, T.R_BASIS)
    nachfrage = T.ziehe_nachfrage(welt, T.ABFAHRTEN_BASIS, T.LAEUFE_BASIS, T.SEED_BASIS)
    _gleich(D["basis"]["spalten"][3]["regeln"], T._alle_regeln(welt, nachfrage, 4))


def test_neurechnung_gegenlaeufig_start_4():
    welt = baue_welt(T.C_BASIS, T.M_ABHAENGIG, T.M_TEUER, T.R_BASIS, abhaengigkeit="gegenlaeufig")
    nachfrage = T.ziehe_nachfrage(welt, T.ABFAHRTEN_ABHAENGIG, T.LAEUFE_ABHAENGIG, T.SEED_ABHAENGIG)
    _gleich(D["abhaengig"]["gegenlaeufig"]["starts"]["4"]["regeln"], T._alle_regeln(welt, nachfrage, 4))


@pytest.mark.parametrize("nummer", [0, 57, 149])
def test_neurechnung_einzelner_zufallsaufgaben(nummer):
    aufgabe = R.aufgaben(R.SEED_RASTER, R.N_RASTER)[nummer]
    werte = R.aufgabe_rechnen(aufgabe, nummer, T.ALLE)
    gespeichert = D["raster"]["aufgaben"][nummer]
    assert (gespeichert["C"], gespeichert["y0"]) == (aufgabe.C, aufgabe.y0)
    for n in T.ALLE:
        _gleich(gespeichert["verlust"][n], list(werte[n]), n)


def test_lange_historie_punkte_neu_gerechnet_ohne_em():
    welt = baue_welt(T.C_BASIS, 40, T.M_TEUER, T.R_BASIS)
    nachfrage = T.ziehe_nachfrage(welt, T.ABFAHRTEN_LANG, T.LAEUFE_LANG, T.SEED_LANG)
    for n in ("naiv_normal", "weglassen", "km", "km_probe", "nach_c10"):
        verlauf = L.lauf_schleife(n, welt, nachfrage, 4).anteil.mean(axis=1)
        _gleich(D["lang"][n]["punkte"], [float(verlauf[p - 1]) for p in T.PUNKTE_LANG], n)


def test_raster_umfang():
    assert len(D["raster"]["aufgaben"]) == R.N_RASTER == 150
    assert R.N_ABSTIMMEN == 40 and R.ABFAHRTEN == 150 and R.LAEUFE_RASTER == 200
