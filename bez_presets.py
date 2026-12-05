"""Permalink (Begrenzen und Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import bez_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object = None
    hi: object = None
    optionen: tuple | None = None


def _zahl(url_param, default, lo, hi, caster=int):
    return SettingSpec(url_param, caster, default, lo, hi)


def _wahl(url_param, default, optionen, caster=str):
    return SettingSpec(url_param, caster, default, optionen[0], optionen[-1], tuple(optionen))


SETTING_SPECS = {
    "y0_slider": _zahl("y", C.DEFAULT_Y0, C.Y0_MIN, C.Y0_MAX),
    "m_slider": _zahl("m", C.DEFAULT_M, C.M_MIN, C.M_MAX),
    "r_slider": _wahl("r", C.DEFAULT_R, C.R_OPTIONEN, float),
    "fassung_radio": _wahl("f", C.DEFAULT_FASSUNG, C.FASSUNGEN),
    "k_slider": _zahl("n", C.DEFAULT_K, C.K_MIN, C.K_MAX),
    "abh_select": _wahl("abh", C.DEFAULT_ART, C.ARTEN),
    "streu_slider": _wahl("s", C.DEFAULT_STREUUNG, C.STREUUNGEN, float),
    "seed_input": _zahl("seed", C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {
    "y0": "y0_slider", "m": "m_slider", "r": "r_slider", "fassung": "fassung_radio", "abfahrten": "k_slider", "abh": "abh_select",
    "streuung": "streu_slider", "seed": "seed_input",
}
K_SCHRITT = 50


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def einrasten(state_key, wert):
    """Auf die Grenzen bzw. die nächste erlaubte Option des Reglers bringen."""
    spec = SETTING_SPECS[state_key]
    if spec.optionen is not None:
        if isinstance(spec.default, str):
            return wert if wert in spec.optionen else spec.default
        return min(spec.optionen, key=lambda o: abs(o - wert))
    wert = min(max(wert, spec.lo), spec.hi)
    if state_key == "k_slider":
        wert = int(spec.lo + K_SCHRITT * int((wert - spec.lo) / K_SCHRITT + 0.5))
    return wert


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglerwerte gebracht."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
                if isinstance(value, float) and value != value:          # nan
                    continue
                st.session_state[state_key] = einrasten(state_key, value)
            except (ValueError, TypeError, OverflowError):
                continue
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Alle Regler setzen: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert; der Zufalls-Seed gehört dazu."""
    preset = C.PRESETS[name]
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = preset.get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
