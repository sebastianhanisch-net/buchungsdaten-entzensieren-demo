"""Die Welt der Demo: eine Abfahrt mit C Slots, billige Klasse bucht zuerst, teure Klasse bekommt alles, was frei bleibt.

Preise: teuer = 1, billig = r. y = Schutzniveau (so viele Slots hält die Buchungsgrenze der billigen Klasse frei). Die Nachfragen sind je
Tageslage unabhängig voneinander und unabhängig von der Steuerung; ein gemeinsamer Tagesfaktor kann sie koppeln. Der erwartete Erlös jedes y
ist exakt berechenbar (Summation über die Verteilungen), nur der Lernweg ist zufällig."""

import math
from dataclasses import dataclass

import numpy as np

import bez_rng

NMAX = 400                                     # Verteilungen werden bei NMAX abgeschnitten und renormiert

# Abhängigkeit der beiden Nachfragen: (Gewicht, Faktor billig, Faktor teuer) je Tageslage
ABHAENGIGKEITEN = {
    "unabhaengig": ((1.0, 1.0, 1.0),),
    "gleichlaeufig": ((1 / 3, 0.5, 0.5), (1 / 3, 1.0, 1.0), (1 / 3, 1.5, 1.5)),
    "gegenlaeufig": ((1 / 3, 1.5, 0.5), (1 / 3, 1.0, 1.0), (1 / 3, 0.5, 1.5)),
    "teure_schwankt": ((1 / 3, 1.0, 0.5), (1 / 3, 1.0, 1.0), (1 / 3, 1.0, 1.5)),
}


def verteilung(mittel: float, streuung: float = 1.0, n_max: int = NMAX) -> np.ndarray:
    """Wahrscheinlichkeiten auf 0..n_max: Poisson (streuung = Varianz/Mittel = 1) oder negativ binomial (streuung > 1)."""
    if mittel <= 0:
        p = np.zeros(n_max + 1)
        p[0] = 1.0
        return p
    logs = np.empty(n_max + 1)
    k = np.arange(1, n_max + 1, dtype=float)
    if streuung <= 1.0 + 1e-9:
        logs[0] = -mittel
        schritte = np.log(mittel / k)
    else:
        q = 1.0 - 1.0 / streuung
        form = mittel * (1.0 - q) / q
        logs[0] = form * math.log(1.0 - q)
        schritte = np.log((k - 1.0 + form) / k * q)
    logs[1:] = logs[0] + np.cumsum(schritte)
    p = np.exp(logs)
    return p / p.sum()


@dataclass(frozen=True)
class Welt:
    C: int
    r: float
    gewichte: np.ndarray        # (Lagen,)
    pmf_billig: np.ndarray      # (Lagen, NMAX+1)
    pmf_teuer: np.ndarray       # (Lagen, NMAX+1)
    erloes: np.ndarray          # (C+1,) erwarteter Erlös je Abfahrt für jedes y
    y_best: int

    def anteil(self) -> np.ndarray:
        """Erwarteter Erlös je y in Prozent des besten festen y."""
        return 100.0 * self.erloes / self.erloes.max()


def erloes_exakt(C: int, r: float, gewichte, pmf_billig, pmf_teuer) -> np.ndarray:
    """E[r * verkauft billig + verkauft teuer] je y = 0..C: billig bis C - y, teuer bis zum Rest."""
    erloes = np.zeros(C + 1)
    for w, pl, ph in zip(gewichte, pmf_billig, pmf_teuer):
        k = np.arange(len(ph))
        kappung = np.array([np.minimum(k, a) @ ph for a in range(C + 1)])      # E min(D1, a)
        for y in range(C + 1):
            s = np.minimum(np.arange(len(pl)), C - y)
            erloes[y] += w * (pl @ (r * s + kappung[C - s]))
    return erloes


def baue_welt(C: int, m_billig: float, m_teuer: float, r: float, streuung_teuer: float = 1.0, streuung_billig: float = 1.0,
              abhaengigkeit: str = "unabhaengig") -> Welt:
    lagen = ABHAENGIGKEITEN[abhaengigkeit]
    gewichte = np.array([lage[0] for lage in lagen])
    pl = np.array([verteilung(m_billig * lage[1], streuung_billig) for lage in lagen])
    ph = np.array([verteilung(m_teuer * lage[2], streuung_teuer) for lage in lagen])
    erloes = erloes_exakt(C, r, gewichte, pl, ph)
    return Welt(C, float(r), gewichte, pl, ph, erloes, int(np.argmax(erloes)))


@dataclass(frozen=True)
class Nachfrage:
    """Nachfragefolgen: alle Felder (Abfahrten, Läufe)."""
    billig: np.ndarray
    teuer: np.ndarray
    los: np.ndarray             # Gleichverteilung in [0, 1) für die Rundung per Los beim Nachführen


def _ziehe(pmf: np.ndarray, lage: np.ndarray, u: np.ndarray) -> np.ndarray:
    werte = np.zeros(u.shape, dtype=np.int64)
    for i in range(len(pmf)):
        maske = lage == i
        werte[maske] = np.minimum(np.searchsorted(np.cumsum(pmf[i]), u[maske], side="right"), pmf.shape[1] - 1)
    return werte


def ziehe_nachfrage(welt: Welt, abfahrten: int, laeufe: int, seed: int) -> Nachfrage:
    """Gleicher Zufalls-Seed und gleiche Laufzahl: die ersten Abfahrten bleiben beim Verlängern der Reihe dieselben."""
    def strom(nr):
        return bez_rng.uniform_block(seed * 8 + nr, abfahrten * laeufe).reshape(abfahrten, laeufe)
    lage = np.minimum(np.searchsorted(np.cumsum(welt.gewichte), strom(0), side="right"), len(welt.gewichte) - 1)
    return Nachfrage(_ziehe(welt.pmf_billig, lage, strom(1)), _ziehe(welt.pmf_teuer, lage, strom(2)), strom(3))


def abfahrt(y, d_billig, d_teuer, C):
    """Eine Abfahrt: (verkauft billig, verkauft teuer, ausgebucht). Ausgebucht: die teure Klasse hat alle freien Slots genommen
    (Gleichstand Nachfrage = frei zählt dazu); dann ist von der Nachfrage nur bekannt, dass sie mindestens so groß war."""
    billig = np.minimum(d_billig, C - y)
    frei = C - billig
    teuer = np.minimum(d_teuer, frei)
    return billig, teuer, teuer >= frei
