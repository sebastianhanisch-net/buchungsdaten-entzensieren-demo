"""Gemeinsame Fixtures: die Mini-Instanz des Handbeispiels (DEMO-PLAYBOOK §1b).

C = 10, r = 0,3, Start y = 4, die billige Klasse füllt immer. Teure Nachfrage über sechs Abfahrten: 6, 2, 1, 3, 9, 8.
Sichtbar sind die Verkäufe 4+, 2, 1, 3, 3+, 3+ (+ = ausgebucht); die naive empirische Regel geht auf y = 3, unzensiert wäre es 8."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bez_world import Nachfrage, baue_welt  # noqa: E402

D_MINI = (6, 2, 1, 3, 9, 8)


@pytest.fixture
def mini_welt():
    return baue_welt(10, 100, 5, 0.3)


@pytest.fixture
def mini_nachfrage():
    teuer = np.array(D_MINI)[:, None]
    return Nachfrage(billig=np.full((6, 1), 1000), teuer=teuer, los=np.full((6, 1), 0.5))
