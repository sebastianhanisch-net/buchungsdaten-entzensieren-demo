"""Erzeugt `bez_tabellen.json` (eingefrorene Messreihen) oder prüft die Datei gegen eine Neurechnung.

    python tools/bez_make_tables.py                 # alle Teile neu rechnen und schreiben
    python tools/bez_make_tables.py --nur basis     # nur einen Teil neu rechnen (die übrigen bleiben)
    python tools/bez_make_tables.py --check         # neu rechnen und vergleichen (Toleranz wegen Gleitkomma je Plattform)

Rechenzeit: einige Minuten (EM über viele Läufe). Ohne Streamlit."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bez_tables as T  # noqa: E402

TOLERANZ_ABS = 0.05       # Prozentpunkte bzw. Slots; Zahlen aus Rundungen von y können je Plattform in einzelnen Läufen kippen


def vergleiche(alt, neu, pfad=""):
    """Liste der Abweichungen zwischen zwei verschachtelten Strukturen."""
    if isinstance(neu, dict):
        if not isinstance(alt, dict) or set(alt) != set(neu):
            return [f"{pfad}: Schlüssel verschieden"]
        return [f for k in neu for f in vergleiche(alt[k], neu[k], f"{pfad}.{k}")]
    if isinstance(neu, list):
        if not isinstance(alt, list) or len(alt) != len(neu):
            return [f"{pfad}: Länge verschieden"]
        return [f for i, (a, n) in enumerate(zip(alt, neu)) for f in vergleiche(a, n, f"{pfad}[{i}]")]
    if isinstance(neu, float) or isinstance(alt, float):
        return [] if abs(alt - neu) <= TOLERANZ_ABS else [f"{pfad}: {alt} statt {neu}"]
    return [] if alt == neu else [f"{pfad}: {alt} statt {neu}"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--nur", choices=list(T.TEILE))
    args = parser.parse_args()
    teile = [args.nur] if args.nur else list(T.TEILE)
    daten = json.loads(T.DATEI.read_text(encoding="utf-8")) if T.DATEI.exists() else {}
    fehler = []
    for name in teile:
        beginn = time.time()
        neu = json.loads(json.dumps(T.TEILE[name](lambda t: print(f"  {t}", flush=True))))
        print(f"{name}: {time.time() - beginn:.0f} s", flush=True)
        if args.check:
            fehler += vergleiche(daten.get(name), neu, name)
        else:
            daten[name] = neu
            T.DATEI.write_text(json.dumps(daten, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    if args.check:
        print(f"{len(fehler)} Abweichungen")
        for f in fehler[:40]:
            print("  " + f)
        return 1 if fehler else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
