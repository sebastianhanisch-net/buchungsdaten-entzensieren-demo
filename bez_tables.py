"""Eingefrorene Messreihen: Definition der Teile (Rechnung) und Laden der Datei `bez_tabellen.json`.

Erzeugt und geprüft mit `tools/bez_make_tables.py` (`--check`). Alle Zahlen sind Prozent des erwarteten Erlöses des besten festen y bzw.
Verluste in Prozentpunkten dagegen; der Erlös je y ist exakt gerechnet, zufällig ist nur der Lernweg."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import bez_loop as L
import bez_raster as R
from bez_world import baue_welt, ziehe_nachfrage

DATEI = Path(__file__).resolve().parent / "bez_tabellen.json"

SEED_BASIS, SEED_STARTS, SEED_LANG, SEED_ABHAENGIG, SEED_VERKEHRT, SEED_KURVE = 11, 12, 13, 14, 15, 16
C_BASIS, M_TEUER, R_BASIS = 30, 10, 0.3
SPALTEN_BASIS = ((15, 4), (15, 18), (25, 4), (40, 4), (40, 18))     # (billige Nachfrage m, Start y)
ABFAHRTEN_BASIS, LAEUFE_BASIS = 200, 1000
STARTS = (0, 4, 12, 18, 30)
ABFAHRTEN_LANG, LAEUFE_LANG = 1000, 300
PUNKTE_LANG = (10, 50, 200, 1000)
M_ABHAENGIG, ABFAHRTEN_ABHAENGIG, LAEUFE_ABHAENGIG = 30, 400, 600
ARTEN = ("unabhaengig", "gleichlaeufig", "gegenlaeufig", "teure_schwankt")
STARTS_ABHAENGIG = {"unabhaengig": (4, 18), "gleichlaeufig": (4, 18), "gegenlaeufig": (4, 10, 18, 30), "teure_schwankt": (4, 18)}
M_VERKEHRT, ABFAHRTEN_VERKEHRT, LAEUFE_VERKEHRT = 40, 200, 1000
FAELLE_VERKEHRT = ((4.0, 0.15, 4), (4.0, 0.15, 18), (4.0, 0.5, 4), (1.0, 0.15, 4), (2.0, 0.15, 4), (3.0, 0.15, 4))   # (Streuung, r, Start)
M_KURVE = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60)
STARTS_KURVE = (4, 18)
REGELN_KURVE = ("kontrolle_emp", "naiv_emp", "naiv_normal", "em", "nach_c10")
ABFAHRTEN_KURVE, LAEUFE_KURVE = 200, 400
ALLE = tuple(L.REGELN)


def _zeile(k: L.Kennzahlen) -> dict:
    # Sechs Stellen beim Mittel, damit die Anzeige mit zwei Stellen nicht ein zweites Mal rundet.
    return {"mittel": round(float(k.mittel.mean()), 6), "se": round(float(k.mittel.std() / np.sqrt(k.mittel.size)), 4),
            "spaet": round(float(k.spaet.mean()), 4), "y_ende": round(float(k.y_ende.mean()), 4),
            "voll": round(float(100.0 * k.ausgebucht.mean()), 3)}


def _alle_regeln(welt, nachfrage, y0, regeln=ALLE) -> dict:
    return {name: _zeile(L.kennzahlen(L.lauf_schleife(name, welt, nachfrage, y0))) for name in regeln}


def teil_raster(fortschritt=lambda t: None) -> dict:
    aus = []
    for i, a in enumerate(R.aufgaben(R.SEED_RASTER, R.N_RASTER)):
        welt = a.welt()
        werte = R.aufgabe_rechnen(a, i, ALLE)
        aus.append({"C": a.C, "y0": a.y0, "y_best": welt.y_best, "r": round(a.r, 4),
                    "verlust": {n: [round(werte[n][0], 4), round(werte[n][1], 4)] for n in ALLE}})
        if i % 25 == 24:
            fortschritt(f"Raster {i + 1}/{R.N_RASTER}")
    return {"aufgaben": aus}


def teil_abstimmen(fortschritt=lambda t: None) -> dict:
    zeilen = [R.abstimmen_aufgabe(a, i) for i, a in enumerate(R.aufgaben(R.SEED_ABSTIMMEN, R.N_ABSTIMMEN))]
    return {"faktoren": list(R.FAKTOREN), "schritte": list(R.SCHRITTE),
            "faktor": [round(float(x), 4) for x in np.mean([z["faktor"] for z in zeilen], axis=0)],
            "schritt": [round(float(x), 4) for x in np.mean([z["schritt"] for z in zeilen], axis=0)]}


def teil_basis(fortschritt=lambda t: None) -> dict:
    aus = []
    for m, y0 in SPALTEN_BASIS:
        welt = baue_welt(C_BASIS, m, M_TEUER, R_BASIS)
        n = ziehe_nachfrage(welt, ABFAHRTEN_BASIS, LAEUFE_BASIS, SEED_BASIS)
        anteil = welt.anteil()
        aus.append({"m": m, "y0": y0, "y_best": welt.y_best, "start_fest": round(float(anteil[y0]), 4),
                    "ohne_schutz": round(float(anteil[0]), 4), "regeln": _alle_regeln(welt, n, y0)})
        fortschritt(f"Basis m={m}, Start {y0}")
    return {"spalten": aus}


def teil_starts(fortschritt=lambda t: None) -> dict:
    welt = baue_welt(C_BASIS, 40, M_TEUER, R_BASIS)
    n = ziehe_nachfrage(welt, ABFAHRTEN_BASIS, LAEUFE_BASIS, SEED_STARTS)
    aus = {}
    for y0 in STARTS:
        aus[str(y0)] = {"start_fest": round(float(welt.anteil()[y0]), 4), "regeln": _alle_regeln(welt, n, y0, ("naiv_emp", "naiv_normal"))}
    return aus


def teil_lang(fortschritt=lambda t: None) -> dict:
    welt = baue_welt(C_BASIS, 40, M_TEUER, R_BASIS)
    n = ziehe_nachfrage(welt, ABFAHRTEN_LANG, LAEUFE_LANG, SEED_LANG)
    aus = {}
    for name in ALLE:
        v = L.lauf_schleife(name, welt, n, 4)
        verlauf = v.anteil.mean(axis=1)
        aus[name] = {"punkte": [round(float(verlauf[p - 1]), 4) for p in PUNKTE_LANG], "y_ende": round(float(v.y[-1].mean()), 4)}
        fortschritt(f"lang {name}")
    return aus


def teil_abhaengig(fortschritt=lambda t: None) -> dict:
    aus = {}
    for art in ARTEN:
        welt = baue_welt(C_BASIS, M_ABHAENGIG, M_TEUER, R_BASIS, abhaengigkeit=art)
        n = ziehe_nachfrage(welt, ABFAHRTEN_ABHAENGIG, LAEUFE_ABHAENGIG, SEED_ABHAENGIG)
        ueber = sum(w * np.cumsum(p[::-1])[::-1] for w, p in zip(welt.gewichte, welt.pmf_teuer))
        y_rand = int(max(y for y in range(C_BASIS + 1) if ueber[y] > R_BASIS))
        eintrag = {"y_best": welt.y_best, "y_rand": y_rand, "anteil_y_rand": round(float(welt.anteil()[y_rand]), 4), "starts": {}}
        for y0 in STARTS_ABHAENGIG[art]:
            eintrag["starts"][str(y0)] = {"start_fest": round(float(welt.anteil()[y0]), 4), "regeln": _alle_regeln(welt, n, y0)}
            fortschritt(f"abhängig {art}, Start {y0}")
        aus[art] = eintrag
    return aus


def teil_verkehrt(fortschritt=lambda t: None) -> dict:
    aus = []
    for streuung, r, y0 in FAELLE_VERKEHRT:
        welt = baue_welt(C_BASIS, M_VERKEHRT, M_TEUER, r, streuung_teuer=streuung)
        n = ziehe_nachfrage(welt, ABFAHRTEN_VERKEHRT, LAEUFE_VERKEHRT, SEED_VERKEHRT)
        aus.append({"streuung": streuung, "r": r, "y0": y0, "y_best": welt.y_best, "regeln": _alle_regeln(welt, n, y0)})
        fortschritt(f"verkehrt Streuung {streuung}, r {r}, Start {y0}")
    return {"faelle": aus}


def teil_kurve(fortschritt=lambda t: None) -> dict:
    aus = []
    for y0 in STARTS_KURVE:
        for m in M_KURVE:
            welt = baue_welt(C_BASIS, m, M_TEUER, R_BASIS)
            n = ziehe_nachfrage(welt, ABFAHRTEN_KURVE, LAEUFE_KURVE, SEED_KURVE)
            aus.append({"m": m, "y0": y0, "regeln": _alle_regeln(welt, n, y0, REGELN_KURVE)})
        fortschritt(f"Kurve Start {y0}")
    return {"punkte": aus}


TEILE = {"abstimmen": teil_abstimmen, "basis": teil_basis, "starts": teil_starts, "lang": teil_lang, "abhaengig": teil_abhaengig,
         "verkehrt": teil_verkehrt, "kurve": teil_kurve, "raster": teil_raster}


@lru_cache(maxsize=1)
def lade() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def raster_statistik(daten: dict, regel: str, spalte: int = 0, nur=None) -> dict:
    """Median, Mittel, 90-%-Quantil, Maximum, Anteil > 1 Punkt über die Aufgaben; spalte 0 = alle Abfahrten, 1 = letztes Viertel."""
    aufgaben = daten["raster"]["aufgaben"]
    if nur is not None:
        aufgaben = [a for a in aufgaben if nur(a)]
    return R.zusammenfassung([a["verlust"][regel][spalte] for a in aufgaben])
