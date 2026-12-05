"""Auswertung für die App: Einstellungen, Rechnung je Regel, Historie, Verdikte (reine Funktionen)."""

from dataclasses import dataclass

import numpy as np

import bez_constants as C
import bez_loop as L
from bez_world import baue_welt, ziehe_nachfrage

SCHWELLE_PUNKTE = 0.1                 # Unterschiede darunter (oder unter 2 Standardfehlern) heißen „kein Unterschied“
SCHAETZENDE = ("faktor125", "faktor150", "em", "pd", "km", "km_probe")
NAIV_KURZ = {"naiv_emp": "empirisches Quantil", "naiv_normal": "Normalfit"}    # Fassung der naiven Rechnung im Satz


@dataclass(frozen=True)
class Settings:
    y0: int = C.DEFAULT_Y0
    m: int = C.DEFAULT_M
    r: float = C.DEFAULT_R
    fassung: str = C.DEFAULT_FASSUNG
    abfahrten: int = C.DEFAULT_K
    abh: str = C.DEFAULT_ART
    streuung: float = C.DEFAULT_STREUUNG
    seed: int = C.DEFAULT_SEED


def welt_von(s: Settings):
    return baue_welt(C.CAPACITY, s.m, C.M_TEUER, s.r, streuung_teuer=s.streuung, abhaengigkeit=s.abh)


def nachfrage_von(s: Settings, welt, laeufe: int = C.LAEUFE):
    return ziehe_nachfrage(welt, s.abfahrten, laeufe, s.seed)


def naiv_schluessel(s: Settings) -> str:
    return "naiv_emp" if s.fassung == "empirisch" else "naiv_normal"


def kontrolle_schluessel(s: Settings) -> str:
    return "kontrolle_emp" if s.fassung == "empirisch" else "kontrolle_normal"


def vergleichs_naiv(regel: str, s: Settings) -> str:
    """Gegner mit derselben Verteilungsfassung: Normalfit-Regeln gegen naiv (Normalfit), Kaplan-Meier gegen naiv (empirisch)."""
    if regel in ("weglassen", "faktor125", "faktor150", "em", "pd"):
        return "naiv_normal"
    if regel in ("km", "km_probe"):
        return "naiv_emp"
    return naiv_schluessel(s)


@dataclass(frozen=True)
class Ergebnis:
    """Ein Schleifenlauf einer Regel über alle Läufe, zusammengefasst."""
    mittel_lauf: np.ndarray        # je Lauf: Mittel über alle Abfahrten (% des besten festen y)
    spaet: float
    y_ende: float
    ausgebucht: float              # Anteil 0..1
    y_verlauf: np.ndarray          # Mittel von y je Abfahrt

    @property
    def mittel(self) -> float:
        return float(self.mittel_lauf.mean())

    @property
    def se(self) -> float:
        return float(self.mittel_lauf.std() / np.sqrt(self.mittel_lauf.size))


def rechne_regel(s: Settings, name: str, welt=None, nachfrage=None) -> Ergebnis:
    welt = welt or welt_von(s)
    nachfrage = nachfrage or nachfrage_von(s, welt)
    v = L.lauf_schleife(name, welt, nachfrage, s.y0)
    k = L.kennzahlen(v)
    return Ergebnis(k.mittel, float(k.spaet.mean()), float(k.y_ende.mean()), float(k.ausgebucht.mean()), v.y.mean(axis=1))


def alle_regeln(s: Settings) -> dict:
    """Alle Regeln auf denselben Nachfragefolgen (gepaart)."""
    welt = welt_von(s)
    nachfrage = nachfrage_von(s, welt)
    return {name: rechne_regel(s, name, welt, nachfrage) for name in L.REGELN}


@dataclass(frozen=True)
class Historie:
    """Die erste der Wiederholungen unter der naiven Regel, Abfahrt für Abfahrt."""
    y: np.ndarray
    teuer: np.ndarray
    billig: np.ndarray
    verkauft: np.ndarray
    ausgebucht: np.ndarray
    anteil: float                  # Mittel über alle Abfahrten, % des besten
    y_best: int
    start_fest: float              # Start-y über alle Abfahrten festgehalten, % des besten
    billig_nicht_gefuellt: int     # Abfahrten, in denen die billige Klasse ihre Grenze C - y verfehlte
    anstiege: int                  # Abfahrten, nach denen y stieg
    y_ende_laeufe: tuple           # (10-%-Quantil, Median, 90-%-Quantil) von y der letzten Abfahrt über alle Wiederholungen


def historie(s: Settings) -> Historie:
    welt = welt_von(s)
    nachfrage = nachfrage_von(s, welt)
    v = L.lauf_schleife(naiv_schluessel(s), welt, nachfrage, s.y0)
    y = v.y[:, 0]
    nicht_voll = nachfrage.billig[:, 0] < welt.C - y
    return Historie(y, nachfrage.teuer[:, 0], nachfrage.billig[:, 0], v.verkauft[:, 0], v.ausgebucht[:, 0], float(v.anteil[:, 0].mean()),
                    welt.y_best, float(welt.anteil()[s.y0]), int(nicht_voll.sum()), int((np.diff(y) > 0).sum()),
                    tuple(int(q) for q in np.quantile(v.y[-1], (0.1, 0.5, 0.9), method="nearest")))


def de(x: float, stellen: int = 1) -> str:
    """Zahl mit Dezimalkomma; -0,0 wird zu 0,0."""
    text = f"{x:.{stellen}f}"
    if float(text) == 0.0:
        text = text.lstrip("-")
    return text.replace(".", ",")


def verdict_klinke(y_ende: float, y_best: int, anteil: float, ausgebucht: float, abfahrten: int) -> tuple:
    """Verdikt zum Experiment „Sperrklinke“: y_ende = mittleres y der letzten Abfahrt, anteil = % des besten über alle Abfahrten."""
    verlust = 100.0 - anteil
    z = de(100.0 * ausgebucht, 0)
    if verlust < 1.0:
        return "info", f"Hier kostet die naive Rechnung weniger als einen Punkt (ausgebucht in {z} % der Abfahrten)."
    if y_ende <= y_best - 0.5:
        return "warning", (f"Nach {abfahrten} Abfahrten steht y im Mittel bei {de(y_ende)} statt {y_best}; im Mittel über alle Abfahrten sind es "
                           f"{de(anteil)} % des besten festen Niveaus.")
    if y_ende >= y_best + 0.5:
        return "info", (f"y liegt am Ende über dem besten ({de(y_ende)} statt {y_best}); im Mittel über alle Abfahrten sind es {de(anteil)} % "
                        "des besten festen Niveaus.")
    return "info", (f"Am Ende steht y beim besten Niveau ({de(y_ende)} gegen {y_best}); im Mittel über alle Abfahrten sind es {de(anteil)} % "
                    "des besten festen Niveaus, der Rückstand stammt aus dem Weg dorthin.")


def verdict_wann(anteil: float, ausgebucht: float, kontrolle: float) -> tuple:
    """anteil = naive Rechnung, kontrolle = dieselbe Regel auf unzensierter Nachfrage (beide % des besten festen y)."""
    verlust = 100.0 - anteil
    verlust_kontrolle = 100.0 - kontrolle
    z = de(100.0 * ausgebucht, 0)
    if verlust < 0.1:
        vor = "Selten ausverkauft: " if ausgebucht <= C.SELTEN_AUSGEBUCHT else ""
        return "success", f"{vor}Hier verliert die naive Rechnung unter 0,1 Punkte (ausgebucht in {z} % der Abfahrten)."
    kind = "warning" if verlust >= 1.0 else "info"
    return kind, (f"Ausgebucht in {z} % der Abfahrten: Die naive Rechnung verliert {de(verlust, 2 if verlust < 1 else 1)} Punkte "
                  f"(die Kontrolle, die die Nachfrage sieht: {de(verlust_kontrolle, 2 if verlust_kontrolle < 1 else 1)}).")


def verdict_gegenmittel(name: str, x: float, fassung_naiv: str, y: float, se_diff: float, laeufe: int) -> tuple:
    """x = Regel, y = naive Regel (fassung_naiv: Wortlaut aus NAIV_KURZ) (beide % des besten, gleiche Nachfragefolgen); se_diff = Standardfehler der gepaarten Differenz."""
    schwelle = max(SCHWELLE_PUNKTE, 2.0 * se_diff)
    if abs(x - y) < schwelle:
        return "info", (f"Kein Unterschied über {de(schwelle, 2)} Punkte ({laeufe} Läufe, gleiche Nachfrage): {name} {de(x, 2)} %, "
                        f"naive Rechnung ({fassung_naiv}) {de(y, 2)} %.")
    if x > y:
        return "success", f"Hier liegt {name} bei {de(x, 2)} %, die naive Rechnung ({fassung_naiv}) bei {de(y, 2)} %."
    return "warning", f"Hier schadet die Korrektur {name} ({de(x, 2)} % gegen {de(y, 2)} % bei der naiven Rechnung, {fassung_naiv})."


def _gleichauf(ergebnisse: dict, bester: str) -> list:
    """Alle Regeln, deren gepaarter Abstand zum besten unter max(0,1; 2 Standardfehlern) liegt (den besten eingeschlossen)."""
    spitze = ergebnisse[bester].mittel_lauf
    gruppe = []
    for name, e in ergebnisse.items():
        diff = spitze - e.mittel_lauf
        if diff.mean() < max(SCHWELLE_PUNKTE, 2.0 * diff.std() / np.sqrt(diff.size)):
            gruppe.append(name)
    return gruppe


def verdict_abhaengig(ergebnisse: dict, naiv: str, abh: str) -> tuple:
    """Verdikt aus allen verfügbaren Regeln (ohne die Kontrollen, die die Nachfrage sehen)."""
    verfuegbar = {n: e for n, e in ergebnisse.items() if n not in L.KONTROLLEN}
    bester = max(verfuegbar, key=lambda n: verfuegbar[n].mittel)
    gruppe = _gleichauf(verfuegbar, bester)
    x_naiv = verfuegbar[naiv].mittel
    if len(gruppe) == 1:
        text = f"Am besten ist hier {L.NAMEN[bester]} ({de(verfuegbar[bester].mittel, 2)} %)"
    else:
        namen = ", ".join(L.NAMEN[n] for n in gruppe)
        text = (f"An der Spitze liegen {len(gruppe)} Regeln gleichauf (Abstand unter 0,1 Punkten oder 2 Standardfehlern): {namen} "
                f"(bester Wert {de(verfuegbar[bester].mittel, 2)} %)")
    text += f"; die naive Rechnung ({NAIV_KURZ[naiv]}) liegt bei {de(x_naiv, 2)} %."
    vorn = all(x_naiv > verfuegbar[n].mittel + SCHWELLE_PUNKTE for n in SCHAETZENDE if n in verfuegbar)
    if abh != "unabhaengig" and vorn:
        text += (" Die naive Rechnung liegt hier vor jeder schätzenden Korrektur (Faktor, EM, Projection Detruncation, Kaplan-Meier). "
                 "Dass die Verzerrung hier in die richtige Richtung geht, ist eine Deutung, keine Empfehlung.")
    return "info", text


def verdict_verkehrt(streuung: float, em: float, nach_c10: float, nach_c2: float) -> tuple:
    return "info", (f"Bei Streuung/Mittel {de(streuung)} liegt EM bei {de(em, 2)} %, Nachführen (ohne Annahme über die Verteilungsform) "
                    f"mit Schritt C/10 bei {de(nach_c10, 2)} % und mit Schritt C/2 bei {de(nach_c2, 2)} % des besten festen Niveaus.")
