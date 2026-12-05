"""AppTest: Standard, jedes Preset, jede Auswahl und die Reglerränder ohne Ausnahme."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import bez_constants as C
import bez_loop as L
import bez_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _ok(at):
    assert not at.exception, [str(e) for e in at.exception]


def _texte(at):
    return [e.value for art in ("success", "info", "warning") for e in getattr(at, art)]


def test_standardansicht_mit_verdikten():
    at = _app()
    texte = _texte(at)
    assert any("statt 12" in t for t in texte)
    assert len(texte) >= 5
    assert not [t for t in at.error]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    _ok(at)
    assert len(_texte(at)) >= 5


def test_jede_regel_in_der_auswahl():
    at = _app()
    for name in [n for n in L.REGELN if n not in L.KONTROLLEN and n not in ("naiv_emp", "naiv_normal")]:
        at.selectbox(key="regel_wahl").set_value(name).run()
        _ok(at)


def test_kurve_beide_startwerte():
    at = _app()
    for wert in (4, 18):
        at.radio(key="kurve_start").set_value(wert).run()
        _ok(at)


def test_neue_nachfragefolgen_knopf():
    at = _app()
    next(b for b in at.sidebar.button if b.label.startswith("🎲")).click().run()
    _ok(at)


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jeder_regler_an_beiden_raendern(state_key):
    spec = P.SETTING_SPECS[state_key]
    at = _app()
    for wert in (spec.lo, spec.hi):
        for art in ("slider", "select_slider", "radio", "selectbox", "number_input"):
            treffer = [w for w in getattr(at.sidebar, art) if w.key == state_key]
            if treffer:
                treffer[0].set_value(wert).run()
                break
        _ok(at)


@pytest.mark.parametrize("extrem", [0, 1])
def test_alle_regler_gleichzeitig_am_rand(extrem):
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    for state_key, spec in P.SETTING_SPECS.items():
        at.session_state[state_key] = spec.lo if extrem == 0 else spec.hi
    at.run()
    _ok(at)


def test_gegenlaeufig_mit_hohem_preis_und_normalfit():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.session_state["abh_select"] = "gegenlaeufig"
    at.session_state["r_slider"] = 0.9
    at.session_state["fassung_radio"] = "normal"
    at.session_state["y0_slider"] = 0
    at.run()
    _ok(at)


def test_permalink_wird_gelesen():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.query_params["y"] = "7"
    at.query_params["n"] = "130"
    at.query_params["abh"] = "gleichlaeufig"
    at.query_params["r"] = "0.33"
    at.run()
    _ok(at)
    assert at.sidebar.slider(key="y0_slider").value == 7
    assert at.sidebar.slider(key="k_slider").value == 150
    assert at.sidebar.selectbox(key="abh_select").value == "gleichlaeufig"
