"""Presets: gültige Werte, Standard-Preset gleich Standardeinstellung, Einrasten aus dem Permalink, jedes Preset zeigt, was sein Name sagt."""

import pytest

import bez_constants as C
import bez_evaluation as ev
import bez_presets as P


def _settings(name):
    p = C.PRESETS[name]
    return ev.Settings(**{k: v for k, v in p.items()})


def test_every_preset_has_help():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    assert all(C.PRESET_HELP[name] for name in C.PRESETS)


def test_preset_values_are_valid_for_their_widgets():
    for name, preset in C.PRESETS.items():
        for key, value in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            assert P.einrasten(P.PRESET_KEYS[key], value) == value, (name, key)
            if spec.optionen is None:
                assert spec.lo <= value <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    assert _settings(next(iter(C.PRESETS))) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_permalink_werte_werden_eingerastet():
    assert P.einrasten("y0_slider", 99) == 30 and P.einrasten("y0_slider", -3) == 0
    assert P.einrasten("r_slider", 0.33) == 0.35 and P.einrasten("r_slider", 5.0) == 0.9
    assert P.einrasten("k_slider", 120) == 100 and P.einrasten("k_slider", 9999) == 400
    assert P.einrasten("fassung_radio", "quatsch") == "empirisch" and P.einrasten("abh_select", "x") == "unabhaengig"
    assert P.einrasten("streu_slider", 3.8) == 4.0


def _ergebnisse(name):
    s = _settings(name)
    return s, ev.alle_regeln(s), ev.welt_von(s)


def test_oft_ausverkauft_sinkt_von_oben():
    s, alle, welt = _ergebnisse("Oft ausverkauft (Voreinstellung)")
    naiv = alle["naiv_emp"]
    assert naiv.ausgebucht > 0.5 and naiv.y_ende < welt.y_best - 1 and naiv.mittel < 99
    kind, text = ev.verdict_klinke(naiv.y_ende, welt.y_best, naiv.mittel, naiv.ausgebucht, s.abfahrten)
    assert kind == "warning" and "statt 12" in text


def test_zu_niedrig_gestartet_bleibt_unten():
    s, alle, welt = _ergebnisse("Zu niedrig gestartet: bleibt unten")
    naiv = alle["naiv_emp"]
    assert naiv.y_ende < 5 and naiv.y_verlauf.max() < 5 and naiv.mittel < 81
    v = ev.L.lauf_schleife("naiv_emp", welt, ev.nachfrage_von(s, welt), s.y0)
    assert (v.y < welt.y_best).all()                                     # in keiner Wiederholung das beste Niveau erreicht


def test_selten_ausverkauft_ist_der_fall_ohne_effekt():
    s, alle, welt = _ergebnisse("Selten ausverkauft")
    naiv = alle["naiv_emp"]
    assert naiv.mittel > 99.8 and naiv.ausgebucht <= C.SELTEN_AUSGEBUCHT
    kind, text = ev.verdict_wann(naiv.mittel, naiv.ausgebucht, ev.rechne_regel(s, ev.kontrolle_schluessel(s)).mittel)
    assert kind == "success" and text.startswith("Selten ausverkauft")
    assert ev.verdict_klinke(naiv.y_ende, welt.y_best, naiv.mittel, naiv.ausgebucht, s.abfahrten)[0] == "info"


def test_gegenlaeufig_liegt_die_naive_rechnung_vorn_weglassen_noch_davor():
    s, alle, _ = _ergebnisse("Gegenläufige Nachfrage")
    naiv = alle[ev.naiv_schluessel(s)]
    assert ev.naiv_schluessel(s) == "naiv_normal"
    assert alle["weglassen"].mittel > naiv.mittel
    for name in ev.SCHAETZENDE + ("nach_c10", "nach_c2"):
        assert naiv.mittel > alle[name].mittel + 0.1, name
    text = ev.verdict_abhaengig(alle, "naiv_normal", s.abh)[1]
    assert "Deutung" in text and "weglassen" in text.split(";")[0]


def test_streuung_verkehrt_kostet_die_naive_rechnung_viel():
    s, alle, welt = _ergebnisse("Streuung verkehrt")
    assert welt.y_best == 16
    assert alle["naiv_emp"].mittel < 70 and alle["naiv_normal"].mittel < 82
    assert alle["km"].mittel < 80 < alle["em"].mittel
    assert alle["nach_c10"].mittel > alle["em"].mittel > 97


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_verdikte_sind_fuer_jedes_preset_bildbar(name):
    s, alle, welt = _ergebnisse(name)
    naiv = alle[ev.naiv_schluessel(s)]
    assert ev.verdict_klinke(naiv.y_ende, welt.y_best, naiv.mittel, naiv.ausgebucht, s.abfahrten)[1]
    assert ev.verdict_abhaengig(alle, ev.naiv_schluessel(s), s.abh)[1]
