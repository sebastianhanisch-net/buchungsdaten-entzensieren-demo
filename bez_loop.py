"""Die Schleife: Abfahrt für Abfahrt steuern, beobachten, Schutzniveau neu bestimmen.

Jede Regel ist eine kleine Klasse mit `benutze(los)` (welches y steuert diese Abfahrt) und `lerne(...)` (nächstes y aus den Beobachtungen).
Alle Regeln sehen dieselben Nachfragefolgen (gepaart). Beobachtet werden nur Verkäufe und das Zeichen „ausgebucht“; die beiden Kontrollen
sehen die Nachfrage selbst und sind aus Verkäufen allein nicht verfügbar."""

from dataclasses import dataclass

import numpy as np

import bez_em
import bez_estimators as E
from bez_nachfuehren import ereignisse, lernschritt, runde_los, schritt_potenz
from bez_world import Nachfrage, Welt, abfahrt

EM_SCHRITTE_ANFANG, EM_SCHRITTE, EM_ANFANG = 40, 10, 20     # EM-Schritte je Abfahrt (warm gestartet); in den ersten 21 Abfahrten mehr
EXPONENT = 0.6                                              # Nachführen: Schritt A * k^(-0,6)


class _Regel:
    def __init__(self, laeufe: int, y0: int, welt: Welt):
        self.welt = welt
        self.C = welt.C
        self.r = welt.r
        self.zeilen = np.arange(laeufe)
        self.y = np.full(laeufe, int(y0), dtype=np.int64)
        self.k = 0                                          # abgeschlossene Abfahrten

    def benutze(self, los):
        return self.y

    def lerne(self, benutzt, verkauft, ausgebucht, nachfrage):
        raise NotImplementedError


class Kontrolle(_Regel):
    """Sieht die Nachfrage der teuren Klasse unzensiert (nur als Vergleich)."""

    def __init__(self, laeufe, y0, welt, empirisch: bool):
        super().__init__(laeufe, y0, welt)
        self.empirisch = empirisch
        self.zaehler = np.zeros((laeufe, welt.C + 1))
        self.summe = np.zeros(laeufe)
        self.quadrate = np.zeros(laeufe)

    def lerne(self, benutzt, verkauft, ausgebucht, nachfrage):
        self.k += 1
        if self.empirisch:
            self.zaehler[self.zeilen, np.minimum(nachfrage, self.C)] += 1      # y <= C: Werte über C zählen wie C
            self.y = E.schutz_empirisch(self.zaehler, self.r, self.C)
        else:
            self.summe += nachfrage
            self.quadrate += nachfrage.astype(float) ** 2
            mu, sd = E.momente_aus_summen(self.k, self.summe, self.quadrate)
            self.y = E.schutz_normal(mu, sd, self.r, self.C)


class Naiv(_Regel):
    """Verkäufe als Nachfrage: empirisches Quantil oder Normalfit über die ganze Historie."""

    def __init__(self, laeufe, y0, welt, empirisch: bool):
        super().__init__(laeufe, y0, welt)
        self.empirisch = empirisch
        self.zaehler = np.zeros((laeufe, welt.C + 1))

    def lerne(self, benutzt, verkauft, ausgebucht, nachfrage):
        self.zaehler[self.zeilen, verkauft] += 1
        if self.empirisch:
            self.y = E.schutz_empirisch(self.zaehler, self.r, self.C)
        else:
            _, mu, sd = E.momente_hist(self.zaehler)
            self.y = E.schutz_normal(mu, sd, self.r, self.C)


class Weglassen(_Regel):
    """Ausgebuchte Abfahrten weglassen, Normalfit auf dem Rest; mit weniger als zwei übrigen Abfahrten einen Slot mehr schützen."""

    def __init__(self, laeufe, y0, welt):
        super().__init__(laeufe, y0, welt)
        self.zaehler = np.zeros((laeufe, welt.C + 1))

    def lerne(self, benutzt, verkauft, ausgebucht, nachfrage):
        frei = ~ausgebucht
        self.zaehler[self.zeilen[frei], verkauft[frei]] += 1
        n, mu, sd = E.momente_hist(self.zaehler)
        self.y = np.where(n >= 2, E.schutz_normal(mu, sd, self.r, self.C), np.minimum(self.y + 1, self.C))


class Faktor(_Regel):
    """Ausgebuchte Verkäufe mit einem Faktor hochrechnen, dann Normalfit."""

    def __init__(self, laeufe, y0, welt, faktor: float):
        super().__init__(laeufe, y0, welt)
        self.faktor = faktor
        self.zaehler = np.zeros((laeufe, welt.C + 1))

    def lerne(self, benutzt, verkauft, ausgebucht, nachfrage):
        unten, oben = E.faktor_wert(verkauft, ausgebucht, self.faktor, self.C)
        np.add.at(self.zaehler, (self.zeilen, unten), 1.0 - oben)
        np.add.at(self.zaehler, (self.zeilen, np.minimum(unten + 1, self.C)), oben)
        _, mu, sd = E.momente_hist(self.zaehler)
        self.y = E.schutz_normal(mu, sd, self.r, self.C)


class Entzensieren(_Regel):
    """EM (zensierte Normalverteilung) oder Projection Detruncation; mit weniger als zwei vollständig beobachteten Werten ein Slot mehr."""

    def __init__(self, laeufe, y0, welt, art: str = "em", schritte: int | None = None):
        super().__init__(laeufe, y0, welt)
        self.art = art
        self.schritte = schritte
        self.hu = np.zeros((laeufe, welt.C + 1))
        self.hz = np.zeros((laeufe, welt.C + 1))
        self.mu = np.full(laeufe, float(max(y0, 1)))
        self.sd = np.full(laeufe, float(max(np.sqrt(max(y0, 1)), 1.0)))

    def lerne(self, benutzt, verkauft, ausgebucht, nachfrage):
        offen, voll = ~ausgebucht, ausgebucht
        self.hu[self.zeilen[offen], verkauft[offen]] += 1
        self.hz[self.zeilen[voll], verkauft[voll]] += 1
        self.k += 1
        schritte = self.schritte or (EM_SCHRITTE_ANFANG if self.k <= EM_ANFANG + 1 else EM_SCHRITTE)
        if self.art == "em":
            self.mu, self.sd = bez_em.em_normal(self.hu, self.hz, self.mu, self.sd, schritte)
        else:
            self.mu, self.sd = bez_em.projection_detruncation(self.hu, self.hz, self.mu, self.sd, schritte)
        n = self.hu.sum(axis=1)
        self.y = np.where(n >= 2, E.schutz_normal(self.mu, self.sd, self.r, self.C), np.minimum(self.y + 1, self.C))


class KaplanMeier(_Regel):
    """Empirisches Quantil aus der Kaplan-Meier-Schätzung; mit `probe` wird am Ende der Daten ein Slot mehr probiert."""

    def __init__(self, laeufe, y0, welt, probe: bool):
        super().__init__(laeufe, y0, welt)
        self.probe = probe
        self.hu = np.zeros((laeufe, welt.C + 1))
        self.hz = np.zeros((laeufe, welt.C + 1))

    def lerne(self, benutzt, verkauft, ausgebucht, nachfrage):
        offen, voll = ~ausgebucht, ausgebucht
        self.hu[self.zeilen[offen], verkauft[offen]] += 1
        self.hz[self.zeilen[voll], verkauft[voll]] += 1
        y, ende = E.schutz_km(self.hu, self.hz, self.r, self.C)
        self.y = E.km_probe(y, ende, self.C) if self.probe else y


class Nachfuehren(_Regel):
    """Schutzniveau direkt nachführen (Original der Linie): theta + gamma_k * (1[s >= y] - r), ganze Slots per Los, gamma_k = A * k^(-0,6)."""

    def __init__(self, laeufe, y0, welt, teiler: float):
        super().__init__(laeufe, y0, welt)
        self.theta = self.y.astype(float)[:, None]
        self.folge = schritt_potenz(welt.C * teiler, EXPONENT)

    def benutze(self, los):
        self.y = runde_los(self.theta, np.asarray(los)[:, None])[:, 0]
        return self.y

    def lerne(self, benutzt, verkauft, ausgebucht, nachfrage):
        self.k += 1
        # Für die teure Klasse sind mindestens `benutzt` Slots frei: Verkauf >= benutzt genau dann, wenn Nachfrage >= benutzt.
        erreicht = ereignisse(benutzt[:, None], verkauft[:, None])
        self.theta = lernschritt(self.theta, self.r, erreicht, self.folge(self.k), self.C)


# Schlüssel -> (Fabrik, Anzeigename). Reihenfolge = Reihenfolge der Tabellen.
REGELN = {
    "kontrolle_normal": (lambda n, y, w: Kontrolle(n, y, w, False), "Kontrolle: Nachfrage unzensiert (Normalfit)"),
    "kontrolle_emp": (lambda n, y, w: Kontrolle(n, y, w, True), "Kontrolle: Nachfrage unzensiert (empirisch)"),
    "naiv_normal": (lambda n, y, w: Naiv(n, y, w, False), "naiv: Verkäufe als Nachfrage (Normalfit)"),
    "naiv_emp": (lambda n, y, w: Naiv(n, y, w, True), "naiv: Verkäufe als Nachfrage (empirisch)"),
    "weglassen": (lambda n, y, w: Weglassen(n, y, w), "ausgebuchte Abfahrten weglassen"),
    "faktor125": (lambda n, y, w: Faktor(n, y, w, 1.25), "ausgebuchte Verkäufe mal 1,25"),
    "faktor150": (lambda n, y, w: Faktor(n, y, w, 1.5), "ausgebuchte Verkäufe mal 1,5"),
    "em": (lambda n, y, w: Entzensieren(n, y, w, "em"), "EM (zensierte Normalverteilung)"),
    "pd": (lambda n, y, w: Entzensieren(n, y, w, "pd"), "Projection Detruncation (τ = 0,5)"),
    "km": (lambda n, y, w: KaplanMeier(n, y, w, False), "Kaplan-Meier"),
    "km_probe": (lambda n, y, w: KaplanMeier(n, y, w, True), "Kaplan-Meier + 1 Slot probieren"),
    "nach_c10": (lambda n, y, w: Nachfuehren(n, y, w, 1 / 10), "Nachführen, Schritt C/10 · k^(−0,6)"),
    "nach_c2": (lambda n, y, w: Nachfuehren(n, y, w, 1 / 2), "Nachführen, Schritt C/2 · k^(−0,6)"),
}
NAMEN = {schluessel: wert[1] for schluessel, wert in REGELN.items()}
KONTROLLEN = ("kontrolle_normal", "kontrolle_emp")


@dataclass(frozen=True)
class Verlauf:
    """Ergebnis eines Schleifenlaufs, alle Felder (Abfahrten, Läufe)."""
    y: np.ndarray               # benutztes Schutzniveau
    verkauft_billig: np.ndarray
    verkauft: np.ndarray        # teure Klasse
    ausgebucht: np.ndarray
    anteil: np.ndarray          # erwarteter Erlös des benutzten y in % des besten festen y (exakt)


def lauf_regel(regel: _Regel, welt: Welt, nachfrage: Nachfrage, y_start: int) -> Verlauf:
    abfahrten, laeufe = nachfrage.teuer.shape
    y = np.empty((abfahrten, laeufe), dtype=np.int64)
    vb = np.empty_like(y)
    s = np.empty_like(y)
    voll = np.empty((abfahrten, laeufe), dtype=bool)
    for t in range(abfahrten):
        benutzt = regel.benutze(nachfrage.los[t])
        y[t] = benutzt
        vb[t], s[t], voll[t] = abfahrt(benutzt, nachfrage.billig[t], nachfrage.teuer[t], welt.C)
        regel.lerne(benutzt, s[t], voll[t], nachfrage.teuer[t])
    return Verlauf(y, vb, s, voll, welt.anteil()[y])


def lauf_schleife(schluessel: str, welt: Welt, nachfrage: Nachfrage, y_start: int) -> Verlauf:
    fabrik = REGELN[schluessel][0]
    return lauf_regel(fabrik(nachfrage.teuer.shape[1], y_start, welt), welt, nachfrage, y_start)


@dataclass(frozen=True)
class Kennzahlen:
    """Je Lauf ein Wert (Länge = Läufe)."""
    mittel: np.ndarray          # Mittel über alle Abfahrten, % des besten festen y
    spaet: np.ndarray           # Mittel über das letzte Viertel
    y_ende: np.ndarray          # y der letzten Abfahrt
    ausgebucht: np.ndarray      # Anteil ausgebuchter Abfahrten


def kennzahlen(v: Verlauf) -> Kennzahlen:
    viertel = max(1, v.anteil.shape[0] // 4)
    return Kennzahlen(v.anteil.mean(axis=0), v.anteil[-viertel:].mean(axis=0), v.y[-1].astype(float), v.ausgebucht.mean(axis=0))


def abbildung_ohne_stichprobenfehler(welt: Welt, y: int, empirisch: bool) -> int:
    """Das nächste y, wenn die Verteilung der Verkäufe unter y genau bekannt wäre (kein Zufall, keine endliche Historie).

    Verkauf s = min(D1, frei), frei = max(y, C - D2); je Tageslage sind D1 und D2 unabhängig, also P(s >= v) = P(D1 >= v) * P(frei >= v)."""
    C = welt.C
    p = np.zeros(C + 1)                                       # p[v] = P(s >= v)
    for w, pl, ph in zip(welt.gewichte, welt.pmf_billig, welt.pmf_teuer):
        ueber = np.cumsum(ph[::-1])[::-1]
        unter = np.cumsum(pl)
        frei_ok = np.array([1.0 if v <= y else unter[C - v] for v in range(C + 1)])
        p += w * ueber[: C + 1] * frei_ok
    p[0] = 1.0
    if empirisch:
        return int(E.letzte_wahre_spalte(p > welt.r + E.TOLERANZ))
    pmf = p - np.append(p[1:], 0.0)
    v = np.arange(C + 1, dtype=float)
    mu = float(pmf @ v)
    var = float(pmf @ (v - mu) ** 2)
    return int(E.schutz_normal(mu, np.sqrt(max(var, E.VAR_MIN)), welt.r, C))


def fixpunkte(welt: Welt, empirisch: bool) -> list:
    return [y for y in range(welt.C + 1) if abbildung_ohne_stichprobenfehler(welt, y, empirisch) == y]


def pfad_ohne_stichprobenfehler(welt: Welt, y0: int, empirisch: bool, schritte: int = 60) -> list:
    """Folge y0, f(y0), f(f(y0)), ... bis zu einem Fixpunkt oder Zyklus."""
    pfad = [int(y0)]
    for _ in range(schritte):
        neu = abbildung_ohne_stichprobenfehler(welt, pfad[-1], empirisch)
        if neu == pfad[-1]:
            break
        pfad.append(neu)
        if neu in pfad[:-1]:
            break
    return pfad
