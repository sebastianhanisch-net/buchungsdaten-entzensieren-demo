"""Plotly-Abbildungen (alle Achsen gesperrt, damit Touch-Scrollen nicht am Diagramm hängen bleibt)."""

import numpy as np
import plotly.graph_objects as go

import bez_constants as C


def _fertig(fig, x_titel, y_titel, hoehe=380):
    fig.update_xaxes(title_text=x_titel, fixedrange=True)
    fig.update_yaxes(title_text=y_titel, fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.22, x=0))
    return fig


def build_historie(h):
    """Nachfrage (grau), Verkäufe (Kreis, ausgebucht als Kreuz), benutztes y als Treppe, bestes y als Linie."""
    k = np.arange(1, len(h.y) + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=k, y=h.teuer, mode="markers", name="Nachfrage teure Klasse (unsichtbar)",
                             marker=dict(color=C.COLOR_DEMAND, size=5, symbol="circle-open")))
    offen = ~h.ausgebucht
    fig.add_trace(go.Scatter(x=k[offen], y=h.verkauft[offen], mode="markers", name="Verkauf (nicht ausgebucht)",
                             marker=dict(color=C.COLOR_SALE, size=5)))
    fig.add_trace(go.Scatter(x=k[h.ausgebucht], y=h.verkauft[h.ausgebucht], mode="markers", name="Verkauf (ausgebucht: Nachfrage mindestens so groß)",
                             marker=dict(color=C.COLOR_SOLDOUT, size=7, symbol="x")))
    fig.add_trace(go.Scatter(x=k, y=h.y, mode="lines", name="benutztes Schutzniveau y", line=dict(color=C.COLOR_Y, width=2, shape="hv")))
    fig.add_hline(y=h.y_best, line=dict(color=C.COLOR_BEST, dash="dash"), annotation_text=f"bestes festes y = {h.y_best}",
                  annotation_position="top right")
    return _fertig(fig, "Abfahrt", "Slots", 430)


def build_y_verlauf(reihen, y_best):
    """`reihen`: Liste (Name, Farbe, Mittelwerte von y je Abfahrt)."""
    fig = go.Figure()
    for name, farbe, werte in reihen:
        fig.add_trace(go.Scatter(x=np.arange(1, len(werte) + 1), y=np.round(werte, 3), mode="lines", name=name, line=dict(color=farbe, width=2)))
    fig.add_hline(y=y_best, line=dict(color=C.COLOR_BEST, dash="dash"), annotation_text=f"bestes y = {y_best}", annotation_position="top right")
    return _fertig(fig, "Abfahrt", "mittleres y über die Läufe", 340)


def build_kurve(punkte, y0):
    """Eingefrorene Kurve: Verlust der naiven Rechnung und Anteil ausgebuchter Abfahrten über der billigen Nachfrage m (Start y0)."""
    zeilen = [p for p in punkte if p["y0"] == y0]
    m = [p["m"] for p in zeilen]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=m, y=[100 - p["regeln"]["naiv_emp"]["mittel"] for p in zeilen], mode="lines+markers",
                             name="Verlust naiv (empirisch)", line=dict(color=C.COLOR_NAIV, width=2)))
    fig.add_trace(go.Scatter(x=m, y=[100 - p["regeln"]["naiv_normal"]["mittel"] for p in zeilen], mode="lines+markers",
                             name="Verlust naiv (Normalfit)", line=dict(color=C.COLOR_NAIV, width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=m, y=[100 - p["regeln"]["kontrolle_emp"]["mittel"] for p in zeilen], mode="lines+markers",
                             name="Verlust Kontrolle (unzensiert, empirisch)", line=dict(color=C.COLOR_KONTROLLE, width=2)))
    fig.add_trace(go.Scatter(x=m, y=[p["regeln"]["naiv_emp"]["voll"] for p in zeilen], mode="lines", name="ausgebucht in % (naiv empirisch, rechte Achse)",
                             line=dict(color=C.COLOR_Y, dash="dash"), yaxis="y2"))
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="ausgebucht in %", range=[0, 100], fixedrange=True, showgrid=False))
    return _fertig(fig, "mittlere billige Nachfrage m", "Verlust in Punkten", 380)
