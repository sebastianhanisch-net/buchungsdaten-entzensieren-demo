"""Randfälle: y = 0 und y = C, alle ausgebucht, keine vollständige Beobachtung, Preisverhältnis nahe 0 und 1, leere Eingaben."""

import numpy as np
import pytest

import bez_em
import bez_estimators as E
import bez_loop as L
from bez_regeln import littlewood, littlewood_stichprobe
from bez_world import abfahrt, baue_welt, verteilung, ziehe_nachfrage


def test_y_null_und_y_gleich_kapazitaet():
    b, s, voll = abfahrt(0, np.array([50]), np.array([3]), 10)
    assert (b[0], s[0], voll[0]) == (10, 0, True)
    b, s, voll = abfahrt(10, np.array([50]), np.array([3]), 10)
    assert (b[0], s[0], voll[0]) == (0, 3, False)


@pytest.mark.parametrize("name", list(L.REGELN))
@pytest.mark.parametrize("y0", [0, 30])
def test_jede_regel_laeuft_von_beiden_enden(name, y0):
    welt = baue_welt(30, 40, 10, 0.3)
    v = L.lauf_schleife(name, welt, ziehe_nachfrage(welt, 40, 20, 1), y0)
    assert v.y.min() >= 0 and v.y.max() <= 30 and np.isfinite(v.anteil).all()


@pytest.mark.parametrize("r", [0.01, 0.99])
def test_preisverhaeltnis_nahe_null_und_eins(r):
    welt = baue_welt(30, 40, 10, r)
    n = ziehe_nachfrage(welt, 40, 20, 1)
    for name in L.REGELN:
        v = L.lauf_schleife(name, welt, n, 10)
        assert v.y.min() >= 0 and v.y.max() <= 30, name


def test_alle_ausgebucht_und_nichts_vollstaendig_beobachtet():
    hu, hz = bez_em.histogramme([3, 3, 3], [True] * 3, 11)
    s, ident = E.kaplan_meier(hu[None], hz[None])
    assert s[0, :4].min() == 1.0 and ident[0, :4].all() and not ident[0, 4:].any()
    y, ende = E.schutz_km(hu[None], hz[None], 0.3, 10)
    assert (y[0], ende[0]) == (3, 3) and E.km_probe(y, ende, 10)[0] == 4
    mu, sd = bez_em.em_normal(hu, hz, 3.0, 1.0, 50)
    assert np.isfinite(mu) and mu > 3 and sd >= bez_em.SD_MIN


def test_em_ohne_daten_behaelt_den_start():
    mu, sd = bez_em.em_schritt(np.zeros(5), np.zeros(5), 2.0, 1.5)
    assert (float(mu), float(sd)) == (2.0, 1.5)
    with pytest.raises(ValueError):
        bez_em.em_normal_stichprobe([], [])


def test_littlewood_ohne_beobachtung_oder_mit_preis_null():
    with pytest.raises(ValueError):
        littlewood_stichprobe([], 1.0, 0.3)
    assert littlewood(verteilung(5), 0.0, 0.0) == 0


def test_streuung_der_verkaeufe_null_bleibt_bei_mindeststreuung():
    mu, sd = E.momente_aus_summen(5.0, 20.0, 80.0)
    assert mu == 4.0 and sd == 0.5


def test_kapazitaet_null_slots_der_billigen_klasse_ist_kein_fehler():
    welt = baue_welt(5, 3, 2, 0.5)
    v = L.lauf_schleife("naiv_emp", welt, ziehe_nachfrage(welt, 10, 5, 2), 5)
    assert (v.verkauft_billig[0] == 0).all()


def test_nachfrage_null_ist_erlaubt():
    p = verteilung(0)
    assert p[0] == 1.0 and p.sum() == 1.0
