import numpy as np
import pytest
from vlad_claude.config import AgentConfig
from vlad_claude.leg_enumerator import LegEnumerator
from vlad_claude.models import Leg
from tests.conftest import FixedEnergyModel


@pytest.fixture
def default_enumerator():
    cfg = AgentConfig()
    energy = FixedEnergyModel(delta=-5.0)
    return LegEnumerator(cfg, energy, start_z=0.0)


def test_combo_count(default_enumerator):
    # 12 directions × 11 powers × 3 dzs = 396
    assert default_enumerator.num_combos == 396


def test_combos_dtype(default_enumerator):
    assert default_enumerator.combos.dtype == np.float64


def test_combos_shape(default_enumerator):
    assert default_enumerator.combos.shape == (396, 3)


def test_all_directions_present(default_enumerator):
    dirs = set(default_enumerator.combos[:, 0].astype(int))
    assert dirs == {30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360}


def test_all_powers_present(default_enumerator):
    powers = set(default_enumerator.combos[:, 1].astype(int))
    assert powers == {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100}


def test_all_dzs_present(default_enumerator):
    dzs = set(default_enumerator.combos[:, 2])
    assert dzs == {-100.0, 0.0, 100.0}


def test_energy_deltas_shape(default_enumerator):
    assert default_enumerator.energy_deltas.shape == (396,)


def test_energy_deltas_value(default_enumerator):
    # All -5.0 because FixedEnergyModel returns -5 for every leg
    assert np.all(default_enumerator.energy_deltas == -5.0)


def test_energy_called_once_per_unique_leg():
    call_count = {"n": 0}
    class CountingEnergyModel(FixedEnergyModel):
        def calculate_energy(self, leg: Leg) -> float:
            call_count["n"] += 1
            return -1.0
    cfg = AgentConfig()
    LegEnumerator(cfg, CountingEnergyModel(), start_z=0.0)
    # 12 directions × 11 powers = 132 unique legs
    assert call_count["n"] == 132
