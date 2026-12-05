"""Eigenschaften: Sperrklinke (mit Gegenprobe), D >= y ist ablesbar, ohne Zensur sind die Schätzer gleich, jede Regel wirkt."""

import numpy as np
import pytest

import bez_em
import bez_estimators as E
import bez_loop as L
from bez_regeln import littlewood_stichprobe
from bez_world import abfahrt, baue_welt, ziehe_nachfrage


def test_sperrklinke_y_steigt_nie_wenn_die_billige_klasse_fuellt():
    rng = np.random.default_rng(7)
    for lauf in range(300):
        C = int(rng.integers(4, 21))
        y = int(rng.integers(0, C + 1))
        r = float(rng.integers(1, 10)) / 10
        historie = []
        for _ in range(25):
            historie.append(min(int(rng.integers(0, 2 * C + 1)), y))       # billig füllt: teuer hat genau y frei
            neu = littlewood_stichprobe(historie, 1.0, r, C)
            assert neu <= y, (lauf, y, neu)
            y = neu


def test_sperrklinke_in_der_schleife_mit_voller_billiger_klasse():
    welt = baue_welt(30, 200, 10, 0.3)                                      # billige Klasse füllt immer
    for y0 in (4, 12, 18, 30):
        v = L.lauf_schleife("naiv_emp", welt, ziehe_nachfrage(welt, 100, 100, 2), y0)
        reihe = np.vstack([np.full(100, y0), v.y])
        assert (np.diff(reihe, axis=0) <= 0).all(), y0


def test_gegenprobe_ohne_volle_billige_klasse_kann_y_steigen():
    historie = [min(9, 8), min(9, 8), min(9, 8)]                            # frei = 8 > y = 4
    assert littlewood_stichprobe(historie, 1.0, 0.3, 10) == 8
    welt = baue_welt(30, 5, 10, 0.3)
    v = L.lauf_schleife("naiv_emp", welt, ziehe_nachfrage(welt, 40, 50, 3), 4)
    assert (v.y[-1] > 4).all()


def test_normalfit_hat_keine_sperrklinke_in_der_voreinstellung():
    welt = baue_welt(30, 40, 10, 0.3)
    v = L.lauf_schleife("naiv_normal", welt, ziehe_nachfrage(welt, 200, 200, 1), 4)
    assert (np.diff(v.y, axis=0) > 0).any()


def test_ereignis_d_mindestens_y_ist_aus_dem_verkauf_ablesbar():
    C = 12
    for d_billig in range(0, 20, 3):
        for d in range(0, 16):
            for y in range(C + 1):
                _, s, _ = abfahrt(y, np.array([d_billig]), np.array([d]), C)
                assert (s[0] >= y) == (d >= y)


def test_ohne_zensur_sind_alle_schaetzer_die_naive_rechnung():
    welt = baue_welt(60, 5, 10, 0.3)                                        # 60 Slots: nie ausgebucht
    n = ziehe_nachfrage(welt, 60, 50, 4)
    naiv_emp = L.lauf_schleife("naiv_emp", welt, n, 20)
    assert not naiv_emp.ausgebucht.any()
    naiv_normal = L.lauf_schleife("naiv_normal", welt, n, 20)
    assert not naiv_normal.ausgebucht.any()
    for name in ("km", "km_probe", "kontrolle_emp"):
        v = L.lauf_schleife(name, welt, n, 20)
        if name == "km_probe":
            assert (v.y >= naiv_emp.y).all()                                # probiert am Datenende einen Slot mehr
        else:
            assert np.array_equal(v.y, naiv_emp.y), name
    for name in ("faktor125", "faktor150", "kontrolle_normal"):
        v = L.lauf_schleife(name, welt, n, 20)
        assert np.array_equal(v.y, naiv_normal.y), name
    for name in ("em", "pd", "weglassen"):
        v = L.lauf_schleife(name, welt, n, 20)
        assert np.array_equal(v.y[2:], naiv_normal.y[2:]), name              # die ersten Abfahrten: weniger als zwei Werte


@pytest.mark.parametrize("name", [n for n in L.REGELN if n not in ("naiv_emp", "naiv_normal")])
def test_jede_regel_weicht_irgendwo_von_der_naiven_ab(name):
    welt = baue_welt(30, 40, 10, 0.3)
    n = ziehe_nachfrage(welt, 60, 40, 5)
    v = L.lauf_schleife(name, welt, n, 4)
    for naiv in ("naiv_emp", "naiv_normal"):
        assert not np.array_equal(v.y, L.lauf_schleife(naiv, welt, n, 4).y), (name, naiv)


def test_faktor_und_schritt_varianten_unterscheiden_sich():
    welt = baue_welt(30, 40, 10, 0.3)
    n = ziehe_nachfrage(welt, 60, 40, 5)
    for a, b in (("faktor125", "faktor150"), ("nach_c10", "nach_c2"), ("km", "km_probe"), ("em", "pd"), ("naiv_emp", "naiv_normal")):
        assert not np.array_equal(L.lauf_schleife(a, welt, n, 4).y, L.lauf_schleife(b, welt, n, 4).y), (a, b)


def test_em_wenige_schritte_je_abfahrt_genuegen_am_basisfall():
    welt = baue_welt(30, 40, 10, 0.3)
    n = ziehe_nachfrage(welt, 100, 40, 1)
    for y0 in (4, 18):
        warm = L.kennzahlen(L.lauf_regel(L.Entzensieren(40, y0, welt, "em"), welt, n, y0)).mittel.mean()
        voll = L.kennzahlen(L.lauf_regel(L.Entzensieren(40, y0, welt, "em", 200), welt, n, y0)).mittel.mean()
        assert abs(warm - voll) < 0.05, y0


def test_alle_laeufe_sind_gepaart():
    welt = baue_welt(30, 40, 10, 0.3)
    n = ziehe_nachfrage(welt, 30, 10, 6)
    a, b = L.lauf_schleife("naiv_emp", welt, n, 18), L.lauf_schleife("em", welt, n, 18)
    assert np.array_equal(a.y[0], b.y[0]) and np.array_equal(a.verkauft[0], b.verkauft[0])


def test_nachfrage_in_der_blockfassung_des_em_ist_dieselbe_wie_einzeln():
    # Die Histogramm-Fassung (viele Läufe) rechnet je Zeile dasselbe wie die Einzelfassung.
    hu = np.zeros((2, 9))
    hz = np.zeros((2, 9))
    hu[0, [2, 5]] = [3, 2]
    hz[0, 4] = 2
    hu[1, [1, 3]] = [1, 4]
    hz[1, 6] = 3
    mu, sd = bez_em.em_normal(hu, hz, np.array([3.0, 3.0]), np.array([1.0, 1.0]), 50)
    for i in range(2):
        m, s = bez_em.em_normal(hu[i], hz[i], 3.0, 1.0, 50)
        assert (float(mu[i]), float(sd[i])) == pytest.approx((float(m), float(s)), rel=1e-12)
    assert E.schutz_normal(mu, sd, 0.3, 30).shape == (2,)
