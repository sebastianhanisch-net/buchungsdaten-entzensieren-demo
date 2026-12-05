"""Verdikte als reine Funktionen: Schwellen und jede Zahl im Text an handgesetzten Werten."""

import numpy as np

import bez_evaluation as ev
import bez_loop as L


def test_klinke_unter_dem_besten():
    kind, text = ev.verdict_klinke(8.9, 12, 95.66, 0.64, 200)
    assert kind == "warning"
    assert text == "Nach 200 Abfahrten steht y im Mittel bei 8,9 statt 12; im Mittel über alle Abfahrten sind es 95,7 % des besten festen Niveaus."


def test_klinke_unter_einem_punkt_nennt_keine_sperrklinke():
    for verlust in (0.0, 0.5, 0.999):
        kind, text = ev.verdict_klinke(11.0, 12, 100 - verlust, 0.14, 200)
        assert kind == "info" and "weniger als einen Punkt" in text and "14 %" in text


def test_klinke_ueber_und_beim_besten():
    kind, text = ev.verdict_klinke(16.0, 12, 90.0, 0.1, 100)
    assert kind == "info" and "über dem besten (16,0 statt 12)" in text and "steigt nie" not in text
    kind, text = ev.verdict_klinke(12.2, 12, 95.0, 0.4, 100)
    assert kind == "info" and "beim besten Niveau (12,2 gegen 12)" in text and "95,0 %" in text


def test_wann_zaehlt_es_schwellen():
    assert ev.verdict_wann(99.95, 0.14, 99.96) == ("success", "Selten ausverkauft: Hier verliert die naive Rechnung unter 0,1 Punkte (ausgebucht in 14 % der Abfahrten).")
    kind, text = ev.verdict_wann(99.95, 0.6, 99.96)
    assert kind == "success" and not text.startswith("Selten")
    assert ev.verdict_wann(99.5, 0.3, 99.8) == (
        "info", "Ausgebucht in 30 % der Abfahrten: Die naive Rechnung verliert 0,50 Punkte (die Kontrolle, die die Nachfrage sieht: 0,20).")
    assert ev.verdict_wann(80.0, 0.99, 98.0) == (
        "warning", "Ausgebucht in 99 % der Abfahrten: Die naive Rechnung verliert 20,0 Punkte (die Kontrolle, die die Nachfrage sieht: 2,0).")


def test_gegenmittel_besser_schlechter_gleich():
    kind, text = ev.verdict_gegenmittel("R", 99.5, "N", 95.0, 0.1, 200)
    assert kind == "success" and "99,50 %" in text and "95,00 %" in text
    kind, text = ev.verdict_gegenmittel("R", 98.0, "N", 99.5, 0.1, 200)
    assert kind == "warning" and "schadet die Korrektur R" in text
    kind, text = ev.verdict_gegenmittel("R", 99.95, "N", 99.9, 0.001, 200)
    assert kind == "info" and "Kein Unterschied über 0,10 Punkte" in text
    # großes Rauschen verschiebt die Schwelle auf zwei Standardfehler
    kind, text = ev.verdict_gegenmittel("R", 99.0, "N", 98.5, 0.4, 200)
    assert kind == "info" and "0,80 Punkte" in text


def _e(werte):
    w = np.array(werte, dtype=float)
    return ev.Ergebnis(w, 0.0, 0.0, 0.0, np.zeros(1))


def _alle(**mittel):
    return {n: _e([mittel.get(n, 90.0)] * 4) for n in L.REGELN}


def test_abhaengig_nennt_den_besten_ohne_die_kontrollen():
    alle = _alle(em=99.0, kontrolle_normal=100.0, kontrolle_emp=100.0, naiv_emp=95.0)
    kind, text = ev.verdict_abhaengig(alle, "naiv_emp", "unabhaengig")
    assert kind == "info"
    assert text.startswith("Am besten ist hier EM (zensierte Normalverteilung) (99,00 %)")
    assert "95,00 %" in text and "Deutung" not in text


def test_abhaengig_deutungssatz_nur_bei_abhaengigkeit_und_naiv_vorn():
    alle = _alle(naiv_normal=99.7, weglassen=99.95)
    text = ev.verdict_abhaengig(alle, "naiv_normal", "gegenlaeufig")[1]
    assert "weglassen" in text and "Deutung, keine Empfehlung" in text
    assert "Deutung" not in ev.verdict_abhaengig(alle, "naiv_normal", "unabhaengig")[1]
    alle = _alle(naiv_normal=99.7, em=99.9)
    assert "Deutung" not in ev.verdict_abhaengig(alle, "naiv_normal", "gegenlaeufig")[1]


def test_abhaengig_gleichauf_nennt_alle():
    alle = _alle(em=99.0, nach_c10=99.05, naiv_emp=80.0)
    text = ev.verdict_abhaengig(alle, "naiv_emp", "unabhaengig")[1]
    assert "2 Regeln gleichauf" in text and "EM" in text and "C/10" in text


def test_verkehrt_text():
    kind, text = ev.verdict_verkehrt(4.0, 98.41, 98.52, 99.36)
    assert kind == "info" and "4,0" in text and "98,41 %" in text
    assert "C/10 bei 98,52 %" in text and "C/2 bei 99,36 %" in text


def test_zahlenformat():
    assert ev.de(3.14159, 2) == "3,14" and ev.de(-0.0001, 1) == "0,0" and ev.de(1000.0, 0) == "1000"


def test_vergleichsgegner_derselben_fassung():
    s = ev.Settings()
    assert ev.vergleichs_naiv("em", s) == "naiv_normal" and ev.vergleichs_naiv("km", s) == "naiv_emp"
    assert ev.vergleichs_naiv("nach_c10", s) == "naiv_emp"
    assert ev.vergleichs_naiv("nach_c10", ev.Settings(fassung="normal")) == "naiv_normal"
