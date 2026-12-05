"""Ausverkauft ist nicht Nachfrage - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Eine Abfahrt mit Slots, zwei Buchungsklassen, die billige bucht zuerst. Wer das Schutzniveau nach jeder Abfahrt aus den Verkäufen neu schätzt,
liest ausgebuchte Abfahrten falsch. Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import bez_constants as C
import bez_evaluation as ev
import bez_loop as L
import bez_tables as T
from bez_evaluation import Settings, de
from bez_layout import dunkles_design, kopf_css
from bez_presets import (
    K_SCHRITT,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from bez_visualization import build_historie, build_kurve, build_y_verlauf

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Ausverkauft ist nicht Nachfrage – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False, max_entries=40)
def _historie(settings):
    return ev.historie(settings)


@st.cache_data(show_spinner=False, max_entries=40)
def _alle(settings):
    return ev.alle_regeln(settings)


@st.cache_data(show_spinner=False, max_entries=60)
def _welt_info(settings, empirisch):
    welt = ev.welt_von(settings)
    return welt.y_best, L.fixpunkte(welt, empirisch), L.pfad_ohne_stichprobenfehler(welt, settings.y0, empirisch)


def _tabelle(zeilen):
    st.dataframe(zeilen, width="stretch", hide_index=True)


def _bereiche(werte):
    """[0, 1, 2, 5] -> '0 bis 2, 5'."""
    gruppen = []
    for w in werte:
        if gruppen and w == gruppen[-1][1] + 1:
            gruppen[-1][1] = w
        else:
            gruppen.append([w, w])
    return ", ".join(str(a) if a == b else f"{a} bis {b}" for a, b in gruppen) if gruppen else "keines"


DATEN = T.lade()


def _raster(regel, spalte=0, nur=None):
    return T.raster_statistik(DATEN, regel, spalte, nur)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in bez_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("📦 Ausverkauft ist nicht Nachfrage")

_naiv = _raster("naiv_normal")
_gegen = DATEN["abhaengig"]["gegenlaeufig"]["starts"]["4"]["regeln"]
st.markdown(
    f"""
Eine Reederei hält auf jeder Abfahrt Slots für spät buchende, **teure** Fracht frei: das **Schutzniveau**. Wer es nach jeder Abfahrt **naiv** aus den **Verkäufen** neu schätzt, liest **ausgebuchte** Abfahrten
als Nachfrage, obwohl dort nur „mindestens so viel“ bekannt ist, und die eigene Buchungsgrenze erzeugt genau diese Daten. Auf 150 Zufallsaufgaben (zwei Klassen, billig bucht zuerst, Nachfragen
unabhängig, 150 Abfahrten) verlor die naive Rechnung (Normalfit) im Mittel **{de(_naiv['mittel'], 2)} Punkte**, im Median **{de(_naiv['median'], 2)}**, EM im Mittel {de(_raster('em')['mittel'], 2)},
direktes Nachführen (Schrittweite auf 40 getrennten Aufgaben gewählt) {de(_raster('nach_c10')['mittel'], 2)}; selbst die Kontrolle, die die Nachfrage sieht, verlor {de(_raster('kontrolle_normal')['mittel'], 2)}. **Gegenfall** (eine gemessene Aufgabe mit gegenläufiger Nachfrage der Klassen, Start y = 4): Dort lag die naive Rechnung (Normalfit,
{de(_gegen['naiv_normal']['mittel'])} %) vor EM, Kaplan-Meier, Faktor, Projection Detruncation und Nachführen und auch vor der Kontrolle, die die Nachfrage sieht ({de(_gegen['kontrolle_normal']['mittel'])} %); ausgebuchte Abfahrten **wegzulassen** war mit {de(_gegen['weglassen']['mittel'])} % noch besser.
Alle Daten sind erfunden; Anwendungsbeispiel, keine Beratung.
"""
)

with st.expander("So funktioniert die Schleife", expanded=True):
    st.markdown(
        f"""
1. **Steuern:** Die billige Klasse bucht zuerst und darf höchstens {C.CAPACITY} − y Slots nehmen; die teure Klasse bekommt danach alles, was frei ist.
2. **Beobachten:** Sichtbar sind nur die Verkäufe der teuren Klasse und ob die Abfahrt **ausgebucht** war (dann ist nur „Nachfrage mindestens so groß“ bekannt).
3. **Neu schätzen:** Aus der ganzen Historie folgt das nächste y nach **Littlewood**: das größte y mit P(teure Nachfrage ≥ y) **>** r, wobei r = billiger Preis / teurer Preis.
4. **Messen:** Der erwartete Erlös jedes y ist hier **exakt** berechenbar. Angezeigt wird der Erlös des gerade benutzten y in Prozent des **besten festen y**; zufällig ist nur der Lernweg.

Die Schätzregeln heißen unten **naiv** (Verkäufe als Nachfrage, empirisches Quantil oder Normalfit), **weglassen**, **Faktor**, **EM**, **Projection Detruncation**, **Kaplan-Meier** und **Nachführen**.
"""
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Schleife**")
    y0 = st.slider("Start-Schutzniveau y", *bounds("y0_slider"), key="y0_slider", help="Schutzniveau der ersten Abfahrt.")
    fassung = st.radio("Naive Rechnung", C.FASSUNGEN, format_func=C.FASSUNG_TEXT.get, key="fassung_radio",
                       help="Wie die naive Regel aus den Verkäufen schätzt. Die Sperrklinke ist nur für das empirische Quantil bewiesen.")
    abfahrten = st.slider("Abfahrten", *bounds("k_slider"), step=K_SCHRITT, key="k_slider")
    st.markdown("**Nachfrage und Preise**")
    m = st.slider("Billige Nachfrage (Mittel m)", *bounds("m_slider"), key="m_slider",
                  help=f"Mittlere Buchungsanfragen der billigen Klasse je Abfahrt (Poisson). Die teure hat im Mittel {C.M_TEUER}.")
    r = st.select_slider("Preisverhältnis r", options=C.R_OPTIONEN, format_func=lambda v: de(v, 2), key="r_slider", help="Billiger Preis geteilt durch teuren Preis.")
    abh = st.selectbox("Abhängigkeit der Klassen", C.ARTEN, format_func=C.ART_TEXT.get, key="abh_select",
                       help="Gemeinsamer Tagesfaktor 0,5 / 1 / 1,5 (je ein Drittel): gleichläufig wirkt er auf beide Klassen gleich, gegenläufig entgegengesetzt.")
    streuung = st.select_slider("Streuung der teuren Klasse (Varianz/Mittel)", options=C.STREUUNGEN, format_func=de, key="streu_slider",
                                help="1 = Poisson, größer = negativ binomial.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Nachfragefolgen", width="stretch", on_click=randomize_seed)

sync_query_params({
    "y0_slider": int(y0), "m_slider": int(m), "r_slider": r, "fassung_radio": fassung, "k_slider": int(abfahrten), "abh_select": abh,
    "streu_slider": streuung, "seed_input": int(seed),
})

s = Settings(int(y0), int(m), float(r), fassung, int(abfahrten), abh, float(streuung), int(seed))
naiv = ev.naiv_schluessel(s)
kontrolle = ev.kontrolle_schluessel(s)
empirisch = s.fassung == "empirisch"

# --- Eine Historie ------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Eine Historie, Abfahrt für Abfahrt")
h = _historie(s)
st.caption(f"Die naive Rechnung läuft: **{C.FASSUNG_TEXT[s.fassung]}**. {C.CAPACITY} Slots, teure Klasse im Mittel {C.M_TEUER}, {s.abfahrten} Abfahrten; gezeigt ist die erste von {C.LAEUFE} Wiederholungen.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Erlös dieser Historie", f"{de(h.anteil)} %", delta="% des besten festen y", delta_color="off")
m2.metric("y der letzten Abfahrt", f"{int(h.y[-1])}", delta=f"bestes festes y: {h.y_best}", delta_color="off")
m3.metric(f"Start-y = {s.y0} festgehalten", f"{de(h.start_fest)} %", delta="ohne Lernen, erwartet", delta_color="off")
m4.metric("ausgebucht", f"{de(100 * h.ausgebucht.mean(), 0)} %", delta="Anteil der Abfahrten", delta_color="off")
st.plotly_chart(build_historie(h), width="stretch", key="historie_chart")
st.caption(
    f"Grau: die Nachfrage, die niemand sieht. Rote Kreuze: ausgebucht. In dieser Historie verfehlte die billige Klasse ihre Grenze in {h.billig_nicht_gefuellt} "
    f"Abfahrten; y stieg {h.anstiege}-mal. Eine Historie ist ein Zufallsweg: Über alle {C.LAEUFE} Wiederholungen steht y am Ende im Median bei {h.y_ende_laeufe[1]} "
    f"(10-%-Quantil {h.y_ende_laeufe[0]}, 90-%-Quantil {h.y_ende_laeufe[2]})."
)

st.markdown("---")

# --- Experimente --------------------------------------------------------------------------------------------------------------------------

with st.spinner(f"Alle Regeln mit {C.LAEUFE} Wiederholungen rechnen (am längsten brauchen Projection Detruncation und EM; wenige Sekunden) ..."):
    alle = _alle(s)
n_res = alle[naiv]
k_res = alle[kontrolle]
y_best, fix, pfad = _welt_info(s, empirisch)

st.subheader("🔬 Experiment: Die Sperrklinke")
st.markdown(
    """
**Beim empirischen Quantil über die ganze Historie gilt (eigene Herleitung):** Füllt die billige Klasse in jeder Abfahrt ihre Grenze, ist jeder Verkauf höchstens y, und y **kann nie steigen**.
Wer unter dem besten Niveau startet, erreicht es dann nicht. Für den Normalfit gilt das nicht: Dort kann y auch dann steigen, wenn die billige Klasse ihre Grenze füllt.
"""
)
fix_text = _bereiche(fix)
pfad_text = " → ".join(str(p) for p in pfad)
st.markdown(
    f"**Ohne Stichprobenfehler** (die Verteilung der Verkäufe wäre genau bekannt, {C.FASSUNG_TEXT[s.fassung]}) bleiben diese y stehen: **{fix_text}**; das beste feste y ist {y_best}. "
    f"Vom Start {s.y0} aus: {pfad_text}."
)
kind, text = ev.verdict_klinke(n_res.y_ende, y_best, n_res.mittel, n_res.ausgebucht, s.abfahrten)
getattr(st, kind)(text)
st.plotly_chart(
    build_y_verlauf([(L.NAMEN[naiv], C.COLOR_NAIV, n_res.y_verlauf), (L.NAMEN[kontrolle], C.COLOR_KONTROLLE, k_res.y_verlauf)], y_best),
    width="stretch", key="klinke_chart",
)
st.caption(f"Mittleres y über {C.LAEUFE} Wiederholungen. Die Kontrolle sieht die Nachfrage selbst; wer nur die Verkäufe sieht, hat diese Vergleichsgröße nicht.")

st.markdown(f"**Lange Historie** (billige Nachfrage 40, Start 4, {T.LAEUFE_LANG} Läufe, Erlös in der jeweiligen Abfahrt, eingefroren):")
_lang = DATEN["lang"]
_tabelle([
    {"Regel": L.NAMEN[n], **{f"Abfahrt {p}": f"{de(_lang[n]['punkte'][i], 2)} %" for i, p in enumerate(T.PUNKTE_LANG)}, "y am Ende": de(_lang[n]["y_ende"])}
    for n in ("kontrolle_emp", "naiv_emp", "naiv_normal", "weglassen", "em", "km", "km_probe", "nach_c10")
])

_starts = DATEN["starts"]
st.markdown(f"**Wo man startet** (billige Nachfrage 40, {T.ABFAHRTEN_BASIS} Abfahrten, {T.LAEUFE_BASIS} Läufe, eingefroren):")
_tabelle([
    {"Start y": int(y), "Start-y festgehalten": f"{de(v['start_fest'], 2)} %",
     "naiv empirisch": f"{de(v['regeln']['naiv_emp']['mittel'], 2)} % (y am Ende {de(v['regeln']['naiv_emp']['y_ende'])})",
     "naiv Normalfit": f"{de(v['regeln']['naiv_normal']['mittel'], 2)} % (y am Ende {de(v['regeln']['naiv_normal']['y_ende'])})"}
    for y, v in _starts.items()
])

st.markdown("---")

st.subheader("🔬 Experiment: Wann zählt es?")
st.caption(f"Live mit Ihren Einstellungen ({C.LAEUFE} Wiederholungen, {s.abfahrten} Abfahrten, {C.FASSUNG_TEXT[s.fassung]}).")
kind, text = ev.verdict_wann(n_res.mittel, n_res.ausgebucht, k_res.mittel)
getattr(st, kind)(text)
kurve_start = st.radio("Start-y der eingefrorenen Kurve", T.STARTS_KURVE, index=1, horizontal=True, key="kurve_start")
st.plotly_chart(build_kurve(DATEN["kurve"]["punkte"], kurve_start), width="stretch", key="kurve_chart")
st.caption(
    f"Eingefroren: {C.CAPACITY} Slots, teure Nachfrage Poisson({C.M_TEUER}), r = {de(T.R_BASIS, 1)}, unabhängige Klassen, {T.ABFAHRTEN_KURVE} Abfahrten, "
    f"{T.LAEUFE_KURVE} Läufe je Punkt. Diese eine Aufgabenfamilie belegt nichts über andere."
)

st.markdown("---")

st.subheader("🔬 Experiment: Die Gegenmittel")
WAHL = tuple(n for n in L.REGELN if n not in L.KONTROLLEN and n not in ("naiv_emp", "naiv_normal"))
regel = st.selectbox("Rechenregel", WAHL, index=WAHL.index("em"), format_func=L.NAMEN.get, key="regel_wahl")
gegner = ev.vergleichs_naiv(regel, s)
r_res, g_res = alle[regel], alle[gegner]
diff = r_res.mittel_lauf - g_res.mittel_lauf
_kon = "kontrolle_emp" if gegner == "naiv_emp" else "kontrolle_normal"
_tabelle([
    {"Regel": L.NAMEN[n], "alle Abfahrten": f"{de(alle[n].mittel, 2)} %", "letztes Viertel": f"{de(alle[n].spaet, 2)} %",
     "y am Ende": de(alle[n].y_ende), "ausgebucht": f"{de(100 * alle[n].ausgebucht, 0)} %"}
    for n in (regel, gegner, _kon)
])
kind, text = ev.verdict_gegenmittel(L.NAMEN[regel], r_res.mittel, ev.NAIV_KURZ[gegner], g_res.mittel, float(diff.std() / len(diff) ** 0.5), C.LAEUFE)
getattr(st, kind)(text)
st.caption(
    "Der Gegner ist die naive Rechnung mit derselben Verteilungsfassung: Normalfit-Regeln gegen Normalfit, Kaplan-Meier gegen das empirische Quantil, "
    "Nachführen gegen die Fassung aus der Seitenleiste. Alle Regeln sehen dieselben Nachfragefolgen."
)

with st.expander("Was die Regeln tun (mit Vor- und Nachteil)"):
    st.markdown(
        r"""
| Regel | Was sie tut | Voraussetzung | Nachteil |
|---|---|---|---|
| naiv | Verkäufe gelten als Nachfrage; empirisches Quantil oder Normalfit | nichts ausgebucht | liest Zensur als niedrige Nachfrage |
| weglassen | ausgebuchte Abfahrten fallen aus der Schätzung (Normalfit) | ob ausverkauft ist, hängt nicht von der Höhe der Nachfrage ab (bei einer Grenze nicht erfüllt: hohe Nachfrage stößt häufiger an) | gerade die hohe Nachfrage fehlt |
| Faktor | ausgebuchte Verkäufe mal 1,25 bzw. 1,5, dann Normalfit | der Faktor passt | der Faktor ist geraten bzw. abgestimmt |
| EM | zensierte Normalverteilung: Erwartungswert der zensierten Werte schätzen, Mittel und Streuung neu rechnen, wiederholen | unabhängige Klassen, Normalform | hängt an der Verteilungsannahme |
| Projection Detruncation | wie EM, aber der bedingte Median (τ = 0,5) ersetzt den zensierten Wert | dieselben | im Basisfall (m = 25 und 40) und auf den 150 Aufgaben hinter EM |
| Kaplan-Meier | Anteile aus den Risikogruppen, ohne Verteilungsannahme; „+ 1 Slot probieren“ schützt am Ende der Daten einen Slot mehr | unabhängige Zensur | über der höchsten Grenze gibt es keine Daten |
| Nachführen | y nach jeder Abfahrt hoch (Nachfrage erreichte y) oder runter, ohne Schätzung | stationäre Nachfrage, billig zuerst | Schrittweite wählen |

**Warum Nachführen nicht zensiert ist:** Für die teure Klasse sind immer mindestens y Slots frei, also ist „Nachfrage ≥ y“ stets ablesbar. EM, Projection Detruncation und Weglassen schützen mit weniger als zwei vollständig
beobachteten Werten einen Slot mehr (eine eingebaute Probierregel).
"""
    )

st.markdown(f"**Basisfall** ({C.CAPACITY} Slots, teure Nachfrage {C.M_TEUER}, r = {de(T.R_BASIS, 1)}, {T.ABFAHRTEN_BASIS} Abfahrten, {T.LAEUFE_BASIS} Läufe, eingefroren; Erlös in % des besten festen y):")
_basis = DATEN["basis"]["spalten"]
_tabelle([
    {"Regel": L.NAMEN[n], **{f"m = {sp['m']}, Start {sp['y0']}": de(sp["regeln"][n]["mittel"], 2) for sp in _basis}}
    for n in L.REGELN
])

st.markdown(
    f"**150 Zufallsaufgaben** (Slots 15 bis 60, teure Nachfrage 0,15 bis 0,55 × Slots, billige 0,5 bis 1,6 × Slots, Streuung/Mittel 1 bis 3, r 0,2 bis 0,7, Start 0 bis 1,5 × teures Mittel; "
    f"{T.R.ABFAHRTEN} Abfahrten, {T.R.LAEUFE_RASTER} Läufe, eingefroren; Verlust in Punkten, Faktor und Schrittweite auf {T.R.N_ABSTIMMEN} getrennten Aufgaben gewählt):"
)
_tabelle([
    {"Regel": L.NAMEN[n] + (" (abgestimmt)" if n in ("faktor150", "nach_c10") else ""),
     "Median": de(_raster(n)["median"], 2), "Mittel": de(_raster(n)["mittel"], 2), "90 %-Quantil": de(_raster(n)["q90"], 2), "Maximum": de(_raster(n)["max"], 1),
     "letztes Viertel: Mittel": de(_raster(n, 1)["mittel"], 2), "letztes Viertel: > 1 Punkt": f"{de(_raster(n, 1)['ueber1'], 0)} %"}
    for n in L.REGELN
])

_w, _n = _raster("weglassen"), _raster("naiv_normal")
_s25, _s4, _s18 = _basis[2]["regeln"], _basis[3]["regeln"], _basis[4]["regeln"]
st.markdown(
    f"""
**Benannte Falle: „Ausgebuchte Abfahrten einfach weglassen.“** Das klingt vorsichtig. Auf den 150 Aufgaben war es **im Median** schlechter als die naive Rechnung ({de(_w['median'], 2)} gegen {de(_n['median'], 2)}
Punkte), auch im Mittel ({de(_w['mittel'], 2)} gegen {de(_n['mittel'], 2)}). Dagegen steht: im 90-%-Quantil ({de(_w['q90'], 2)} gegen {de(_n['q90'], 2)}) und im Maximum ({de(_w['max'])} gegen {de(_n['max'])}) war es besser.
Im Basisfall hängt es von der Zelle ab: mit billiger Nachfrage m = 40 war es bei Start 18 schlechter ({de(_s18['weglassen']['mittel'])} gegen {de(_s18['naiv_normal']['mittel'])} %) und bei Start 4 besser
({de(_s4['weglassen']['mittel'])} gegen {de(_s4['naiv_normal']['mittel'])} %), mit m = 25 und Start 4 schlechter ({de(_s25['weglassen']['mittel'])} gegen {de(_s25['naiv_normal']['mittel'])} %), mit m = 15 lagen beide
weniger als 0,1 Punkte auseinander. In der gegenläufigen Aufgabe war es die beste Regel. Verglichen ist jeweils der Normalfit.
"""
)

st.markdown("---")

st.subheader("🔬 Experiment: Wenn die Annahme fällt: abhängige Klassen")
st.markdown(
    f"EM, Kaplan-Meier und die übrigen Schätzer setzen voraus, dass die Nachfragen der Klassen unabhängig sind. Eingestellt ist **{C.ART_TEXT[s.abh]}** "
    "(Seitenleiste). Verglichen werden alle Regeln, auch weglassen."
)
kind, text = ev.verdict_abhaengig(alle, naiv, s.abh)
getattr(st, kind)(text)
_tabelle([
    {"Regel": L.NAMEN[n], "alle Abfahrten": f"{de(alle[n].mittel, 2)} %", "letztes Viertel": f"{de(alle[n].spaet, 2)} %", "y am Ende": de(alle[n].y_ende)}
    for n in L.REGELN
])
st.markdown(
    f"**Eingefroren** (billige Nachfrage {T.M_ABHAENGIG}, teure {C.M_TEUER}, r = {de(T.R_BASIS, 1)}, Start 4, {T.ABFAHRTEN_ABHAENGIG} Abfahrten, {T.LAEUFE_ABHAENGIG} Läufe, Erlös aller Abfahrten in % des besten festen y):"
)
_abh = DATEN["abhaengig"]
_tabelle([
    {"Regel": L.NAMEN[n], **{C.ART_TEXT[a]: de(_abh[a]["starts"]["4"]["regeln"][n]["mittel"], 2) for a in T.ARTEN}}
    for n in L.REGELN
])
st.markdown("**Dieselbe gegenläufige Aufgabe von anderen Startwerten** (Erlös aller Abfahrten in %):")
_g = _abh["gegenlaeufig"]["starts"]
_tabelle([
    {"Regel": L.NAMEN[n], **{f"Start {y}": de(_g[y]["regeln"][n]["mittel"], 2) for y in _g}}
    for n in ("naiv_normal", "naiv_emp", "weglassen", "faktor150", "em", "km", "nach_c10", "kontrolle_normal")
])

st.markdown("---")

st.subheader("🔬 Experiment: Verkehrte Verteilung")
st.markdown("EM, Faktor und Projection Detruncation rechnen mit einer **Normalverteilung**. Die Streuung der teuren Klasse stellen Sie links ein (1 = Poisson).")
kind, text = ev.verdict_verkehrt(s.streuung, alle["em"].mittel, alle["nach_c10"].mittel, alle["nach_c2"].mittel)
getattr(st, kind)(text)
_tabelle([
    {"Regel": L.NAMEN[n], "alle Abfahrten": f"{de(alle[n].mittel, 2)} %", "letztes Viertel": f"{de(alle[n].spaet, 2)} %"}
    for n in (naiv, "em", "km", "km_probe", "nach_c10", "nach_c2")
])
st.markdown(
    f"**Eingefroren** (billige Nachfrage {T.M_VERKEHRT}, teure {C.M_TEUER}, {T.ABFAHRTEN_VERKEHRT} Abfahrten, {T.LAEUFE_VERKEHRT} Läufe, Erlös aller Abfahrten in %):"
)
_vk = DATEN["verkehrt"]["faelle"]
_tabelle([
    {"Streuung/Mittel": de(f["streuung"]), "r": de(f["r"], 2), "Start": f["y0"],
     **{kurz: de(f["regeln"][n]["mittel"], 1) for kurz, n in (("naiv emp.", "naiv_emp"), ("naiv Normal", "naiv_normal"), ("EM", "em"), ("KM", "km"), ("KM probieren", "km_probe"),
                                                              ("Faktor 1,5", "faktor150"), ("Nachführen C/10", "nach_c10"), ("Nachführen C/2", "nach_c2"))}}
    for f in _vk
])
st.caption(
    "Die Schrittweite C/10 wurde auf getrennten Aufgaben gewählt und ist nicht überall die bessere: Bei r = 0,15, Start 4 und Streuung/Mittel 2 bis 4 lag C/2 darüber; "
    "bei Start 18 und bei r = 0,5 (Streuung/Mittel 4) lag C/10 darüber."
)

st.markdown("---")

# --- Grenzen ------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| zwei Klassen, die billige bucht zuerst | mehr Klassen oder gemischte Ankünfte sind hier nicht gemessen | `schutzniveau-demo` (Klassen), `revenue-management-demo` (gemischte Ankünfte) |
| kein Buy-down (wer den teuren Preis zahlen würde, greift nicht zum offenen billigen) | dann hängen die Verkäufe auch ohne Zensur an der Steuerung | `spiral-down-demo` |
| Nachfragen der Klassen unabhängig | gemessene Gegenfälle im Experiment oben; die Schätzer setzen die Annahme voraus | hier nicht behandelt |
| Nachfrage über die Abfahrten gleich verteilt, kein Trend, keine Saison, kein gleitendes Fenster | nicht gemessen | hier nicht behandelt |
| keine Stornos, alle erscheinen, Preise fest | nicht modelliert | Überbuchung: `ueberbuchung-demo` |
"""
)
st.markdown(
    "Einen Vergleich auf **festen** zensierten Daten (Verkäufe als Nachfrage, Kaplan-Meier, zensiertes Lognormal, am Bestellproblem) zeigt die [Demo zur zensierten Nachfrage](https://sebastianhanisch-zensierte-nachfrage-demo.streamlit.app/); "
    "hier geht es um den **geschlossenen Kreis**: Die Entscheidung erzeugt die Zensur der nächsten Schätzung. Littlewood mit bekannter Verteilung ist die Voraussetzung (`schutzniveau-demo`)."
)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        f"""
**Annahmen:** eine Abfahrt, {C.CAPACITY} Slots, zwei Klassen, billig zuerst, teure Nachfrage im Mittel {C.M_TEUER} (die Zufallsaufgaben variieren das), Nachfragen je Tageslage unabhängig, kein Buy-down, keine Stornos.

**Grenzen:** Alle Zahlen sind simuliert und gelten für die genannten Zellen. Gegenläufige Nachfrage und seltener Ausverkauf sind je eine Aufgabenfamilie. Das EM rechnet mit einer Normalverteilung; ein EM mit der
Zählverteilung der Wahrheit ist nicht gemessen. Die Konvergenz des Nachführens setzt Bedingungen voraus, die hier nicht geprüft sind. Kosten der Probierregel jenseits des Erlöses werden nicht betrachtet.

**Bekannte Probleme und Unsicherheiten:** Das EM läuft in der Schleife mit wenigen Schritten je Abfahrt (warm gestartet). Nur an erfundenen Beispielen geprüft; keine echten Buchungsdaten.
"""
    )

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben:** Kapazität $C$, Preise 1 (teuer) und $r<1$ (billig), unabhängige ganzzahlige Nachfragen $D_1$ (teuer) und $D_2$ (billig) je Abfahrt (bei gemeinsamem Tagesfaktor: je Tageslage unabhängig). **Gesucht:** Schutzniveau $y\in\{0,\dots,C\}$.

**Eine Abfahrt:** billig verkauft $b=\min(D_2, C-y)$, frei $f=C-b\ge y$, teuer verkauft $s=\min(D_1,f)$, ausgebucht, wenn $s\ge f$.

**Erlös:**
        """
    )
    st.latex(r"E(y)=\mathbb{E}\big[r\min(D_2,C-y)+\min\big(D_1,\;C-\min(D_2,C-y)\big)\big]")
    st.markdown(r"**Littlewood:** das größte $y$ mit")
    st.latex(r"P(D_1\ge y)>r")
    st.markdown(
        r"""
(bei Gleichheit sind beide Entscheidungen gleich viel wert). **Naiv** setzt für $D_1$ die beobachteten Verkäufe $s$ ein.

**Sperrklinke (eigene Herleitung):** Ist $D_2\ge C-y$ in jeder Abfahrt, so ist $s\le y$. Für $v>y$ war der Anteil der Beobachtungen $\ge v$ höchstens $r$; eine weitere Beobachtung unter $v$ senkt ihn. Also steigt $y$ nie.

**Nachführen (nach van Ryzin/McGill 2000):**
        """
    )
    st.latex(r"\theta_{k+1}=\min\big(C,\max(0,\;\theta_k+\gamma_k(\mathbf{1}[s_k\ge y_k]-r))\big),\qquad\gamma_k=A\,k^{-0{,}6}")
    st.markdown(
        r"""
mit $y_k$ aus $\theta_k$ per Los gerundet, $A=C/10$ (abgestimmt) bzw. $C/2$. Weil $f_k\ge y_k$, ist $\mathbf{1}[s_k\ge y_k]=\mathbf{1}[D_1\ge y_k]$: dieses Ereignis ist nie zensiert.

**EM:** $X\sim N(\mu,\sigma^2)$, zensiert bei $c$ heißt $X>c-0{,}5$. E-Schritt: $a=(c-0{,}5-\mu)/\sigma$, $\lambda=\varphi(a)/(1-\Phi(a))$, $\mathbb{E}[X\mid X>c-0{,}5]=\mu+\sigma\lambda$, $\operatorname{Var}=\sigma^2(1+a\lambda-\lambda^2)$; M-Schritt: Mittel und Streuung aus allen Werten.

**Literatur:** Littlewood 1972 (Original nicht gelesen); van Ryzin und McGill, Management Science 46, 2000 (Nachführen, in Teilen gelesen); Guo, Xiao und Li, Advances in Operations Research, 2012 (Übersicht zum Entzensieren, in Teilen gelesen).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
