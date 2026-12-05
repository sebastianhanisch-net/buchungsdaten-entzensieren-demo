"""Orakel: jede Kernroutine gegen einen anderen Rechenweg (Aufzählung, Simulation einzelner Anfragen, Likelihood-Raster, Schleifenrechnung)."""

import math
from fractions import Fraction as F
from statistics import NormalDist

import numpy as np
import pytest

import bez_em
import bez_estimators as E
import bez_loop as L
import bez_rng
from bez_regeln import littlewood, littlewood_stichprobe
from bez_world import ABHAENGIGKEITEN, baue_welt, erloes_exakt, ziehe_nachfrage


def _simuliere_anfragen(C, y, d_billig, d_teuer, r):
    """Definition: Anfragen einzeln. Billig wird angenommen, solange weniger als C - y billige gebucht sind; dann teuer, solange Slots frei."""
    billig = teuer = 0
    for _ in range(d_billig):
        if billig < C - y:
            billig += 1
    for _ in range(d_teuer):
        if billig + teuer < C:
            teuer += 1
    return r * billig + teuer


def test_erloes_exakt_gegen_aufzaehlung_aller_nachfragepaare():
    rng = np.random.default_rng(1)
    for _ in range(60):
        C = int(rng.integers(1, 8))
        r = float(rng.uniform(0.05, 0.95))
        pl, ph = rng.random(9), rng.random(7)
        pl, ph = pl / pl.sum(), ph / ph.sum()
        erwartet = [
            sum(pl[a] * ph[b] * _simuliere_anfragen(C, y, a, b, r) for a in range(len(pl)) for b in range(len(ph)))
            for y in range(C + 1)
        ]
        assert erloes_exakt(C, r, [1.0], [pl], [ph]) == pytest.approx(erwartet, rel=1e-12)


@pytest.mark.parametrize("art", list(ABHAENGIGKEITEN))
def test_welt_erloes_gegen_simulation_einzelner_anfragen(art):
    welt = baue_welt(12, 15, 5, 0.4, abhaengigkeit=art)
    n = ziehe_nachfrage(welt, 400, 100, 9)
    for y in (0, 4, 12):
        werte = np.array([_simuliere_anfragen(12, y, int(a), int(b), 0.4) for a, b in zip(n.billig.ravel(), n.teuer.ravel())])
        assert abs(werte.mean() - welt.erloes[y]) < 4 * werte.std() / math.sqrt(werte.size) + 1e-12


def test_bestes_y_ist_littlewood_bei_unabhaengigkeit_aber_nicht_gegenlaeufig():
    for m_billig, m_teuer, r, streuung in [(40, 10, 0.3, 1.0), (25, 8, 0.5, 1.0), (60, 12, 0.2, 2.5), (30, 10, 0.15, 4.0)]:
        welt = baue_welt(30, 200, m_teuer, r, streuung_teuer=streuung)   # billige Klasse füllt praktisch immer
        assert welt.y_best == littlewood(welt.pmf_teuer[0], 1.0, r, 30)
    gegen = baue_welt(30, 30, 10, 0.3, abhaengigkeit="gegenlaeufig")
    rand = gegen.gewichte @ gegen.pmf_teuer
    assert littlewood(rand, 1.0, 0.3, 30) != gegen.y_best              # Gegenprobe: ohne Unabhängigkeit gilt es nicht
    assert (gegen.y_best, littlewood(rand, 1.0, 0.3, 30)) == (10, 13)


def test_block_littlewood_gegen_original_der_linie():
    rng = np.random.default_rng(2)
    for _ in range(400):
        C = int(rng.integers(1, 25))
        n = int(rng.integers(1, 30))
        werte = rng.integers(0, C + 1, n)
        r = float(rng.choice([0.1, 0.25, 0.3, 0.5, 0.75]))
        zaehler = np.bincount(werte, minlength=C + 1).astype(float)[None]
        assert E.schutz_empirisch(zaehler, r, C)[0] == littlewood_stichprobe(werte, 1.0, r, C)
        exakt = max((v for v in range(0, int(werte.max()) + 1) if F(int((werte >= v).sum()), n) > F(str(r))), default=0)
        assert E.schutz_empirisch(zaehler, r, C)[0] == min(exakt, C)


def _km_schleife(werte, zensiert):
    """Kaplan-Meier nach der Definition: Risikogruppe und Ereignisse je Wert, exakt mit Brüchen."""
    s = {0: F(1)}
    v = 0
    while True:
        risiko = sum((not z) and w >= v for w, z in zip(werte, zensiert)) + sum(z and w > v for w, z in zip(werte, zensiert))
        if risiko == 0:
            return s
        ereignisse = sum((not z) and w == v for w, z in zip(werte, zensiert))
        s[v + 1] = s[v] * (1 - F(int(ereignisse), int(risiko)))
        v += 1


def test_kaplan_meier_gegen_schleife_und_ohne_zensur_gegen_anteile():
    rng = np.random.default_rng(3)
    for _ in range(300):
        n = int(rng.integers(1, 25))
        werte = rng.integers(0, 10, n)
        zensiert = rng.random(n) < rng.uniform(0, 0.9)
        erwartet = _km_schleife(list(werte), list(zensiert))
        hu, hz = bez_em.histogramme(werte, zensiert, 12)
        s, ident = E.kaplan_meier(hu[None], hz[None])
        assert [v for v in range(12) if ident[0, v]] == [v for v in sorted(erwartet) if v < 12]
        for v, wert in erwartet.items():
            if v < 12:
                assert s[0, v] == pytest.approx(float(wert), abs=1e-12)
        hu, hz = bez_em.histogramme(werte, np.zeros(n, bool), 12)
        s, ident = E.kaplan_meier(hu[None], hz[None])
        for v in range(12):
            if ident[0, v]:
                assert s[0, v] == pytest.approx((werte >= v).mean(), abs=1e-12)


def _log_likelihood(mu, sd, werte, zensiert):
    dist = NormalDist()
    summe = 0.0
    for w, z in zip(werte, zensiert):
        if z:
            summe += math.log(max(0.5 * math.erfc((w - 0.5 - mu) / sd / math.sqrt(2)), 1e-300))
        else:
            summe += math.log(max(dist.pdf((w - mu) / sd) / sd, 1e-300))
    return summe


def test_em_gegen_rastersuche_der_likelihood():
    rng = np.random.default_rng(4)
    for fall in range(4):
        x = np.maximum(np.round(rng.normal(12, 4, 60)), 0).astype(int)
        grenze = rng.integers(8, 18, 60)
        zensiert = x >= grenze
        werte = np.where(zensiert, grenze, x)
        mu, sd = bez_em.em_normal_stichprobe(werte, zensiert, iterationen=3000)
        # Rastersuche mit schrittweiser Verfeinerung (ohne Ableitungen, ohne EM)
        m0, s0, weite = 12.0, 5.0, 8.0
        for _ in range(14):
            ms = np.linspace(m0 - weite, m0 + weite, 9)
            ss = np.linspace(max(s0 - weite, 0.5), s0 + weite, 9)
            _, m0, s0 = max((_log_likelihood(a, b, werte, zensiert), a, b) for a in ms for b in ss)
            weite *= 0.45
        assert (mu, sd) == pytest.approx((m0, s0), abs=5e-3), fall


def test_em_ohne_zensur_ist_mittel_und_streuung():
    werte = np.array([3, 7, 7, 9, 12, 15])
    mu, sd = bez_em.em_normal_stichprobe(werte, np.zeros(6, bool), iterationen=3)
    assert (mu, sd) == pytest.approx((werte.mean(), werte.std()))


def test_phi_oben_gegen_erfc_und_quantil_gegen_normaldist():
    x = np.linspace(-12, 36, 20001)
    ref = np.array([0.5 * math.erfc(v / math.sqrt(2)) for v in x])
    assert np.abs(bez_em.phi_oben(x) - ref).max() < 1e-12
    p = np.concatenate([np.linspace(1e-9, 1 - 1e-9, 4001), [1e-30, 1e-12, 1 - 1e-12]])
    inv = NormalDist().inv_cdf
    assert bez_em.phi_quantil(p) == pytest.approx([inv(v) for v in p], abs=1e-9)


def test_blockfassung_des_zufalls_ist_derselbe_bitstrom():
    for seed in (0, 1, 35, 2**63 + 5, 999999 * 8 + 3):
        rng = bez_rng.SplitMix64(seed)
        assert list(bez_rng.uniform_block(seed, 200)) == [rng.random() for _ in range(200)]


def test_nachfrage_verteilungen_der_ziehung_passen():
    welt = baue_welt(30, 25, 10, 0.3, streuung_teuer=3.0)
    n = ziehe_nachfrage(welt, 500, 200, 5)
    assert n.billig.mean() == pytest.approx(25, abs=0.1) and n.billig.var() == pytest.approx(25, rel=0.03)
    assert n.teuer.mean() == pytest.approx(10, abs=0.1) and n.teuer.var() == pytest.approx(30, rel=0.04)
    assert 0 <= n.los.min() and n.los.max() < 1 and n.los.mean() == pytest.approx(0.5, abs=0.005)


def test_abbildung_ohne_stichprobenfehler_gegen_grosse_stichprobe():
    for art in ("unabhaengig", "gegenlaeufig"):
        welt = baue_welt(30, 30, 10, 0.3, abhaengigkeit=art)
        n = ziehe_nachfrage(welt, 1000, 200, 8)
        for y in (4, 11, 18):
            s = np.minimum(n.teuer, 30 - np.minimum(n.billig, 30 - y)).ravel()
            zaehler = np.bincount(s, minlength=31).astype(float)[None]
            assert abs(int(E.schutz_empirisch(zaehler, 0.3, 30)[0]) - L.abbildung_ohne_stichprobenfehler(welt, y, True)) <= 0
            _, mu, sd = E.momente_hist(zaehler)
            assert E.schutz_normal(mu, sd, 0.3, 30)[0] == L.abbildung_ohne_stichprobenfehler(welt, y, False)
