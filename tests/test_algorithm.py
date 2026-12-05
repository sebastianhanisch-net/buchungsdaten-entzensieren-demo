"""Jede Einheit an der Mini-Instanz (Handrechnung, siehe conftest.py)."""

from fractions import Fraction as F

import numpy as np
import pytest

import bez_em
import bez_estimators as E
import bez_loop as L
from bez_nachfuehren import schritt_konstant
from bez_regeln import littlewood, littlewood_stichprobe
from bez_world import abfahrt, baue_welt, erloes_exakt, verteilung, ziehe_nachfrage
from conftest import D_MINI


def test_abfahrt_verkaeufe_und_ausgebucht_mit_gleichstand():
    # C = 10, y = 4: billig höchstens 6
    b, s, voll = abfahrt(4, np.array([9, 3, 9, 9]), np.array([2, 2, 4, 6]), 10)
    assert list(b) == [6, 3, 6, 6]
    assert list(s) == [2, 2, 4, 4]
    assert list(voll) == [False, False, True, True]          # 4 = 4 frei: Gleichstand zählt als ausgebucht


def test_abfahrt_ohne_freie_slots_ist_ausgebucht_bei_null():
    _, s, voll = abfahrt(0, np.array([20]), np.array([3]), 10)
    assert s[0] == 0 and voll[0]


def test_erloes_exakt_gegen_aufzaehlung_von_hand():
    # billig: 0 oder 3 je 1/2, teuer: 1 oder 2 je 1/2, C = 3, r = 0,5, y = 1
    pl = np.array([0.5, 0, 0, 0.5])
    ph = np.array([0, 0.5, 0.5, 0])
    # billig 0 -> 0 + teuer (1 oder 2) = 1,5; billig 3 -> verkauft 2 (r*2 = 1), frei 1, teuer 1: gesamt 2
    erwartet = 0.5 * 1.5 + 0.5 * 2.0
    assert erloes_exakt(3, 0.5, [1.0], [pl], [ph])[1] == pytest.approx(erwartet)


def test_verteilung_poisson_und_negativ_binomial_haben_mittel_und_streuung():
    for streuung in (1.0, 4.0):
        p = verteilung(10, streuung)
        k = np.arange(len(p))
        mittel = k @ p
        assert mittel == pytest.approx(10, rel=1e-9)
        assert ((k - mittel) ** 2) @ p == pytest.approx(10 * streuung, rel=1e-7)


def test_mini_naiv_empirisch_geht_nach_unten(mini_welt, mini_nachfrage):
    regel = L.Naiv(1, 4, mini_welt, True)
    verlauf, neue = [], []
    for t in range(6):
        y = regel.benutze(mini_nachfrage.los[t])
        _, s, voll = abfahrt(y, mini_nachfrage.billig[t], mini_nachfrage.teuer[t], 10)
        verlauf.append((int(s[0]), bool(voll[0])))
        regel.lerne(y, s, voll, mini_nachfrage.teuer[t])
        neue.append(int(regel.y[0]))
    assert verlauf == [(4, True), (2, False), (1, False), (3, False), (3, True), (3, True)]
    assert neue == [4, 4, 4, 3, 3, 3]


def test_mini_unzensiert_waere_acht(mini_welt, mini_nachfrage):
    regel = L.Kontrolle(1, 4, mini_welt, True)
    for t in range(6):
        regel.lerne(4, None, None, mini_nachfrage.teuer[t])
    assert int(regel.y[0]) == 8
    assert littlewood_stichprobe(D_MINI, 1.0, 0.3) == 8


def test_schutz_empirisch_gleichstand_am_schwellenwert():
    # 10 Beobachtungen, genau 3 mit Wert >= 5: P(D >= 5) = 0,3 ist nicht > 0,3
    zaehler = np.zeros((1, 11))
    zaehler[0, 2], zaehler[0, 5] = 7, 3
    assert E.schutz_empirisch(zaehler, 0.3, 10)[0] == 2
    zaehler[0, 2], zaehler[0, 5] = 6, 4
    assert E.schutz_empirisch(zaehler, 0.3, 10)[0] == 5
    assert littlewood_stichprobe([2] * 7 + [5] * 3, 1.0, 0.3) == 2


def test_littlewood_basisfall_zwoelf():
    p = verteilung(10)
    assert p[12:].sum() == pytest.approx(0.3032, abs=5e-5)
    assert littlewood(p, 1.0, 0.3) == 12


def test_schutz_normal_rundet_halbe_aufwaerts_und_begrenzt():
    assert E.schutz_normal(4.5, 0.0, 0.5, 30) == 5
    assert E.schutz_normal(-3.0, 1.0, 0.5, 30) == 0
    assert E.schutz_normal(80.0, 1.0, 0.5, 30) == 30


def test_faktor_wert_verteilt_auf_nachbarwerte():
    unten, oben = E.faktor_wert(np.array([3, 3, 20]), np.array([True, False, True]), 1.25, 22)
    assert list(unten) == [3, 3, 22]
    assert list(oben) == pytest.approx([0.75, 0.0, 0.0])     # 3 * 1,25 = 3,75; 20 * 1,25 = 25 -> Kapazität 22


def test_kaplan_meier_der_sechs_verkaeufe():
    hu, hz = bez_em.histogramme([4, 2, 1, 3, 3, 3], [True, False, False, False, True, True], 11)
    s, identifiziert = E.kaplan_meier(hu[None], hz[None])
    assert s[0, 2] == pytest.approx(F(5, 6)) and s[0, 3] == pytest.approx(F(2, 3)) and s[0, 4] == pytest.approx(F(1, 3))
    assert identifiziert[0, :5].all() and not identifiziert[0, 5:].any()
    y, ende = E.schutz_km(hu[None], hz[None], 0.3, 10)
    assert (y[0], ende[0]) == (4, 4)
    assert E.km_probe(y, ende, 10)[0] == 5
    assert E.km_probe(np.array([3]), np.array([4]), 10)[0] == 3      # unter dem Datenende wird nicht probiert


def test_nachfuehren_handfolge_mit_festem_schritt_zwei_und_los_halb(mini_welt):
    regel = L.Nachfuehren(1, 4, mini_welt, 0.5)
    regel.folge = schritt_konstant(2.0)
    werte, benutzt = [4.0], []
    for d in D_MINI:
        y = regel.benutze(np.array([0.5]))
        benutzt.append(int(y[0]))
        _, s, voll = abfahrt(y, np.array([1000]), np.array([d]), 10)
        regel.lerne(y, s, voll, np.array([d]))
        werte.append(float(regel.theta[0, 0]))
    assert werte == pytest.approx([4, 5.4, 4.8, 4.2, 3.6, 5.0, 6.4])
    assert benutzt == [4, 5, 5, 4, 4, 5]                      # steigt wieder, anders als die naive Rechnung


def test_nachfuehren_schrittfolge_heisst_nach_ihrer_form(mini_welt):
    regel = L.Nachfuehren(1, 4, mini_welt, 0.1)
    assert regel.folge(1) == pytest.approx(1.0) and regel.folge(32) == pytest.approx(32 ** -0.6)


def test_em_schritt_von_hand_ohne_zensur_ist_momentenrechnung():
    hu, hz = bez_em.histogramme([2, 4, 6], [False] * 3, 11)
    mu, sd = bez_em.em_schritt(hu, hz, 1.0, 1.0)
    assert mu == pytest.approx(4.0) and sd == pytest.approx((8 / 3) ** 0.5)


def test_em_schritt_mit_zensur_von_hand():
    # ein vollständiger Wert 2, ein zensierter bei 3 (X > 2,5); Start mu = 2,5, sd = 1: a = 0, lambda = phi(0)/0,5
    hu, hz = bez_em.histogramme([2, 3], [False, True], 11)
    lam = (1 / np.sqrt(2 * np.pi)) / 0.5
    e1 = 2.5 + lam
    e2 = e1 ** 2 + (1 - lam ** 2)
    mu = (2 + e1) / 2
    sd = np.sqrt((4 + e2) / 2 - mu ** 2)
    neu_mu, neu_sd = bez_em.em_schritt(hu, hz, 2.5, 1.0)
    assert (float(neu_mu), float(neu_sd)) == pytest.approx((mu, max(sd, 0.5)))


def test_projection_detruncation_ein_schritt_von_hand():
    # zensiert bei 3 (X > 2,5), mu = 2,5, sd = 1: bedingter Median ist das 0,75-Quantil
    from statistics import NormalDist
    ersatz = 2.5 + NormalDist().inv_cdf(0.75)
    hu, hz = bez_em.histogramme([2, 3], [False, True], 11)
    mu, sd = bez_em.pd_schritt(hu, hz, 2.5, 1.0, 0.5)
    erwartet_mu = (2 + max(ersatz, 3)) / 2
    assert float(mu) == pytest.approx(erwartet_mu)
    assert float(sd) == pytest.approx(max(np.sqrt((4 + max(ersatz, 3) ** 2) / 2 - erwartet_mu ** 2), 0.5))


def test_ohne_vollstaendige_beobachtung_schuetzt_em_einen_slot_mehr():
    welt = baue_welt(10, 100, 5, 0.3)
    regel = L.Entzensieren(1, 4, welt, "em")
    regel.lerne(np.array([4]), np.array([4]), np.array([True]), None)
    assert regel.y[0] == 5
    w = L.Weglassen(1, 4, welt)
    w.lerne(np.array([4]), np.array([4]), np.array([True]), None)
    assert w.y[0] == 5


def test_kontrolle_konvergiert_zum_besten_y():
    welt = baue_welt(30, 40, 10, 0.3)
    n = ziehe_nachfrage(welt, 400, 50, 3)
    for name in ("kontrolle_emp", "kontrolle_normal"):
        v = L.lauf_schleife(name, welt, n, 4)
        assert abs(v.y[-1].mean() - welt.y_best) < 0.8, name
        assert v.anteil[-100:].mean() > 99.8, name


def test_abbildung_ohne_stichprobenfehler_basisfall():
    welt = baue_welt(30, 40, 10, 0.3)
    assert welt.y_best == 12
    assert L.fixpunkte(welt, True) == list(range(13))
    assert all(L.abbildung_ohne_stichprobenfehler(welt, y, True) == 12 for y in range(12, 31))
    assert L.pfad_ohne_stichprobenfehler(welt, 18, True) == [18, 12]


def test_nachfrage_ist_beim_verlaengern_dieselbe():
    welt = baue_welt(30, 40, 10, 0.3)
    kurz = ziehe_nachfrage(welt, 50, 20, 7)
    lang = ziehe_nachfrage(welt, 120, 20, 7)
    assert np.array_equal(kurz.teuer, lang.teuer[:50]) and np.array_equal(kurz.billig, lang.billig[:50])
    assert np.array_equal(kurz.los, lang.los[:50])


def test_worst_case_der_regler_laeuft_durch():
    welt = baue_welt(30, 60, 10, 0.05, streuung_teuer=4.0, abhaengigkeit="gegenlaeufig")
    n = ziehe_nachfrage(welt, 400, 200, 1)
    for name in L.REGELN:
        v = L.lauf_schleife(name, welt, n, 30)
        assert np.isfinite(v.anteil).all() and v.y.min() >= 0 and v.y.max() <= 30, name
