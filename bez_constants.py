"""Konstanten: feste Annahmen, Regler-Grenzen, Farben und Presets."""

CAPACITY = 30                     # Slots je Abfahrt
M_TEUER = 10                      # mittlere Nachfrage der teuren Klasse (Slots je Abfahrt)
LAEUFE = 200                      # Wiederholungen je Live-Rechnung; die Historie oben ist die erste davon

Y0_MIN, Y0_MAX, DEFAULT_Y0 = 0, CAPACITY, 18
M_MIN, M_MAX, DEFAULT_M = 5, 60, 40
R_OPTIONEN = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DEFAULT_R = 0.3
FASSUNGEN = ("empirisch", "normal")
DEFAULT_FASSUNG = "empirisch"
K_MIN, K_MAX, DEFAULT_K = 50, 400, 200            # Rechenzeit der Regeln wächst mit den Abfahrten (EM: einige Sekunden bei 400)
ARTEN = ("unabhaengig", "gleichlaeufig", "gegenlaeufig")
DEFAULT_ART = "unabhaengig"
STREUUNGEN = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
DEFAULT_STREUUNG = 1.0
SEED_MAX, DEFAULT_SEED = 999999, 1

FASSUNG_TEXT = {"empirisch": "empirisches Quantil", "normal": "Normalfit (Mittel und Streuung)"}
ART_TEXT = {"unabhaengig": "unabhängig", "gleichlaeufig": "gleichläufig", "gegenlaeufig": "gegenläufig", "teure_schwankt": "nur die teure schwankt"}

SELTEN_AUSGEBUCHT = 0.20          # „Selten ausverkauft“ wird nur genannt, wenn höchstens dieser Anteil ausgebucht ist (gemessener Fall: 14 %)

COLOR_DEMAND = "rgba(140,140,140,0.75)"
COLOR_SALE = "#4c78a8"
COLOR_SOLDOUT = "#e4572e"
COLOR_Y = "#2F6B65"
COLOR_BEST = "#b279a2"
COLOR_NAIV = "#e4572e"
COLOR_REGEL = "#2F6B65"
COLOR_KONTROLLE = "rgba(140,140,140,0.9)"

PRESETS = {
    "Oft ausverkauft (Voreinstellung)": {},
    "Zu niedrig gestartet: bleibt unten": {"y0": 4},
    "Selten ausverkauft": {"m": 15},
    "Gegenläufige Nachfrage": {"abh": "gegenlaeufig", "m": 30, "y0": 4, "fassung": "normal", "abfahrten": 400},
    "Streuung verkehrt": {"streuung": 4.0, "r": 0.15, "y0": 4},
}
PRESET_HELP = {
    "Oft ausverkauft (Voreinstellung)": "Billige Nachfrage im Mittel 40, 30 Slots, Start bei y = 18 (höher als das beste Niveau 12): die naive Schleife sinkt.",
    "Zu niedrig gestartet: bleibt unten": "Wie die Voreinstellung, aber Start bei y = 4: Die eigene Buchungsgrenze schneidet die Daten ab, mit denen sie neu gesetzt wird.",
    "Selten ausverkauft": "Billige Nachfrage im Mittel 15: die Abfahrten sind selten ausgebucht, hier ist der Fall ohne nennenswerten Effekt.",
    "Gegenläufige Nachfrage": "Ist die billige Nachfrage hoch, ist die teure niedrig (billig im Mittel 30, Start y = 4, Normalfit, 400 Abfahrten).",
    "Streuung verkehrt": "Teure Nachfrage viel breiter als Poisson (Varianz = 4 x Mittel), r = 0,15, Start y = 4: EM nimmt eine Normalverteilung an.",
}
