"""Kopien der Originale aus `schutzniveau-demo`: Quelltext gleich (liegt der Nachbarordner daneben) und gleich dem gespeicherten Hash."""

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ORIGINAL = ROOT.parent / "schutzniveau-demo"
KOPIEN = {
    "bez_regeln.py": ("snv_regeln.py", "b5df71b53e86f643b42db3d73bb7f92e4e058db9b6c0fbc5e03ceedacd452b22"),
    "bez_nachfuehren.py": ("snv_nachfuehren.py", "271f3892f3c9395f72849b945e9be81d32c3a871c0a16df8f5f3c34623aec12c"),
}


def _text(pfad: Path) -> str:
    return pfad.read_text(encoding="utf-8")            # Zeilenenden werden dabei vereinheitlicht


@pytest.mark.parametrize("kopie", list(KOPIEN))
def test_kopie_hat_den_gespeicherten_stand(kopie):
    assert hashlib.sha256(_text(ROOT / kopie).encode("utf-8")).hexdigest() == KOPIEN[kopie][1]


@pytest.mark.parametrize("kopie", list(KOPIEN))
def test_kopie_stimmt_mit_der_quelle_ueberein_falls_vorhanden(kopie):
    quelle = ORIGINAL / KOPIEN[kopie][0]
    if not quelle.exists():
        pytest.skip("schutzniveau-demo liegt nicht daneben")
    assert _text(ROOT / kopie) == _text(quelle)
