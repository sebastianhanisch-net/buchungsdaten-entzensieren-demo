"""Die Schutzniveau-Regeln der Schleife, blockweise über viele Läufe (erste Achse: Läufe).

Littlewood in dieser Linie: größtes y mit P(D1 >= y) > Preisverhältnis r, auch bei empirischer Verteilung. Die Einzelfassung steht in
`bez_regeln.py` (Kopie des Originals aus der Linie); die Blockfassung hier wird gegen sie geprüft."""

from statistics import NormalDist

import numpy as np

from bez_regeln import TOLERANZ

VAR_MIN = 0.25          # kleinste Varianz beim Normalfit (Streuung mindestens 0,5)


def letzte_wahre_spalte(maske: np.ndarray) -> np.ndarray:
    """Je Zeile der größte Index mit True, 0 wenn keiner."""
    n = maske.shape[-1]
    return np.where(maske.any(axis=-1), n - 1 - np.argmax(maske[..., ::-1], axis=-1), 0)


def schutz_empirisch(zaehler: np.ndarray, r: float, C: int) -> np.ndarray:
    """Littlewood auf der empirischen Verteilung: `zaehler[..., v]` = Zahl der Beobachtungen mit Wert v (v = 0..C)."""
    n = zaehler.sum(axis=-1, keepdims=True)
    mindestens = np.cumsum(zaehler[..., ::-1], axis=-1)[..., ::-1] / np.maximum(n, 1e-300)
    return np.minimum(letzte_wahre_spalte(mindestens > r + TOLERANZ), C)


def schutz_normal(mu, sd, r: float, C: int) -> np.ndarray:
    """Normalformel mu + sd * Phi^-1(1 - r), auf ganze Slots gerundet (halbe aufwärts) und auf 0..C begrenzt."""
    z = NormalDist().inv_cdf(1.0 - r)
    return np.clip(np.floor(np.asarray(mu) + np.asarray(sd) * z + 0.5), 0, C).astype(np.int64)


def momente_aus_summen(n, summe, quadrate):
    """(Mittel, Streuung) aus Anzahl, Summe und Quadratsumme; Streuung mindestens 0,5."""
    teiler = np.maximum(n, 1e-300)
    mu = summe / teiler
    return mu, np.sqrt(np.maximum(quadrate / teiler - mu * mu, VAR_MIN))


def momente_hist(zaehler: np.ndarray):
    """(Anzahl, Mittel, Streuung) aus Histogrammen."""
    v = np.arange(zaehler.shape[-1], dtype=float)
    n = zaehler.sum(axis=-1)
    mu, sd = momente_aus_summen(n, zaehler @ v, zaehler @ (v * v))
    return n, mu, sd


def faktor_wert(s, ausgebucht, faktor: float, C: int):
    """Zensierte Verkäufe mal `faktor` (höchstens C), auf die beiden Nachbarwerte verteilt: (unterer Wert, Anteil oben)."""
    h = np.where(ausgebucht, np.minimum(s * faktor, C), s).astype(float)
    unten = np.floor(h).astype(np.int64)
    return unten, h - unten


def kaplan_meier(hu: np.ndarray, hz: np.ndarray):
    """Kaplan-Meier für P(D >= v), v = 0..V-1. Ein bei c zensierter Wert heißt D >= c (im Risiko nur für v < c).

    Rückgabe (S, identifiziert): S[..., v] ist nur dort belegt, wo identifiziert[..., v] wahr ist (bei v - 1 war noch jemand im Risiko)."""
    hu = np.asarray(hu, dtype=float)
    hz = np.asarray(hz, dtype=float)
    ab_u = np.cumsum(hu[..., ::-1], axis=-1)[..., ::-1]
    ueber_z = np.cumsum(hz[..., ::-1], axis=-1)[..., ::-1] - hz
    risiko = ab_u + ueber_z
    rate = np.where(risiko > 0, hu / np.maximum(risiko, 1e-300), 0.0)
    s = np.ones_like(hu)
    s[..., 1:] = np.cumprod(1.0 - rate[..., :-1], axis=-1)
    identifiziert = np.ones(hu.shape, dtype=bool)
    identifiziert[..., 1:] = risiko[..., :-1] > 0
    return s, identifiziert


def schutz_km(hu, hz, r: float, C: int):
    """(y, Ende der Daten): größtes identifiziertes y mit S(y) > r, und der größte identifizierte Wert."""
    s, identifiziert = kaplan_meier(hu, hz)
    y = letzte_wahre_spalte((s > r + TOLERANZ) & identifiziert)
    ende = letzte_wahre_spalte(identifiziert)
    return np.minimum(y, C), np.minimum(ende, C)


def km_probe(y, ende, C: int):
    """Reicht S bis ans Ende der Daten noch nicht unter r, wird ein Slot mehr probiert."""
    return np.where((y == ende) & (y < C), y + 1, y)
