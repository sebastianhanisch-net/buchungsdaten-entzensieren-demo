"""Messreihen: Zufallsaufgaben, Abstimmaufgaben und die Auswertung je Aufgabe (genutzt vom Erzeuger der Tabellen und von den Tests)."""

from dataclasses import dataclass

import numpy as np

import bez_loop as L
import bez_rng
from bez_world import baue_welt, ziehe_nachfrage

SEED_RASTER, SEED_ABSTIMMEN = 4101, 4201           # getrennte Zufalls-Seeds: Messaufgaben und Abstimmaufgaben
N_RASTER, N_ABSTIMMEN = 150, 40
ABFAHRTEN, LAEUFE_RASTER, LAEUFE_ABSTIMMEN = 150, 200, 100
FAKTOREN = (1.1, 1.25, 1.5, 1.75, 2.0)             # Abstimmraster Faktor
SCHRITTE = (1.0, 3.0, 6.0, 12.0, 24.0, 48.0)        # Abstimmraster Nachführen: A = Wert * C / 30


@dataclass(frozen=True)
class Aufgabe:
    C: int
    m_billig: float
    m_teuer: float
    streuung_billig: float
    streuung_teuer: float
    r: float
    y0: int

    def welt(self):
        return baue_welt(self.C, self.m_billig, self.m_teuer, self.r, self.streuung_teuer, self.streuung_billig)


def aufgaben(seed: int, n: int) -> list:
    """C 15..60, teure Nachfrage 0,15..0,55 C, billige 0,5..1,6 C, Streuung/Mittel 1..3, r 0,2..0,7, Start 0..1,5 x teures Mittel."""
    rng = bez_rng.SplitMix64(seed)

    def gleich(lo, hi):
        return lo + (hi - lo) * rng.random()

    liste = []
    for _ in range(n):
        C = 15 + rng.below(46)
        m_teuer = gleich(0.15, 0.55) * C
        m_billig = gleich(0.5, 1.6) * C
        s_billig, s_teuer = gleich(1.0, 3.0), gleich(1.0, 3.0)
        r = gleich(0.2, 0.7)
        y0 = min(C, int(gleich(0.0, 1.5) * m_teuer + 0.5))
        liste.append(Aufgabe(C, m_billig, m_teuer, s_billig, s_teuer, r, y0))
    return liste


def aufgabe_rechnen(aufgabe: Aufgabe, nummer: int, regeln, laeufe: int = LAEUFE_RASTER, abfahrten: int = ABFAHRTEN, seed: int = SEED_RASTER):
    """{regel: (Verlust über alle Abfahrten, Verlust im letzten Viertel)} in Prozentpunkten, Mittel über die Läufe."""
    welt = aufgabe.welt()
    nachfrage = ziehe_nachfrage(welt, abfahrten, laeufe, seed * 1000 + nummer)
    aus = {}
    for name in regeln:
        k = L.kennzahlen(L.lauf_schleife(name, welt, nachfrage, aufgabe.y0))
        aus[name] = (100.0 - float(k.mittel.mean()), 100.0 - float(k.spaet.mean()))
    return aus


def abstimmen_aufgabe(aufgabe: Aufgabe, nummer: int, laeufe: int = LAEUFE_ABSTIMMEN, abfahrten: int = ABFAHRTEN):
    """Mittlerer Erlös (% des Besten) je Einstellung auf einer Abstimmaufgabe: {"faktor": [...], "schritt": [...]}."""
    welt = aufgabe.welt()
    nachfrage = ziehe_nachfrage(welt, abfahrten, laeufe, SEED_ABSTIMMEN * 1000 + nummer)
    faktor = [float(L.lauf_regel(L.Faktor(laeufe, aufgabe.y0, welt, f), welt, nachfrage, aufgabe.y0).anteil.mean()) for f in FAKTOREN]
    schritt = [float(L.lauf_regel(L.Nachfuehren(laeufe, aufgabe.y0, welt, a / 30.0), welt, nachfrage, aufgabe.y0).anteil.mean())
               for a in SCHRITTE]
    return {"faktor": faktor, "schritt": schritt}


def zusammenfassung(verluste) -> dict:
    """Median, Mittel, 90-%-Quantil, Maximum und Anteil über 1 Punkt einer Verlustliste."""
    v = np.asarray(verluste, dtype=float)
    return {"median": float(np.median(v)), "mittel": float(v.mean()), "q90": float(np.quantile(v, 0.9)), "max": float(v.max()),
            "ueber1": float(100.0 * (v > 1.0).mean())}
