import math
import numpy as np
import pytest
from vlad_claude.config import AgentConfig
from vlad_claude.leg_enumerator import LegEnumerator
from vlad_claude.state_expander import StateExpander
from tests.conftest import (
    HeadingMovementModel, ZeroWindModel, ConstantWindModel, FixedEnergyModel
)

_LEG_SECONDS = 1800.0


@pytest.fixture
def cfg():
    # Minimal config: 1 direction, 2 powers (0,100) → 6 combos (2 powers × 3 dzs)
    cfg = AgentConfig(
        directions=[90],          # east only
        power_step=100,           # only 0 and 100
        altitude_step=100.0,
        z_window=1000.0,
        initial_energy=100.0,
    )
    return cfg


def make_expander(cfg, wind_model=None, energy_delta=-5.0):
    energy = FixedEnergyModel(delta=energy_delta)
    enum = LegEnumerator(cfg, energy, start_z=0.0)
    movement = HeadingMovementModel()
    wind = wind_model or ZeroWindModel()
    return StateExpander(cfg, movement, wind, enum, start_z=0.0), enum


def test_output_shape_with_single_state(cfg):
    expander, enum = make_expander(cfg)
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([100.0])
    new_pos, new_energy, parent_idx, combo_idx, valid = expander.expand(positions, energies, 0)
    # 1 state × enum.num_combos candidates
    assert len(new_pos) == enum.num_combos
    assert len(new_energy) == enum.num_combos
    assert len(parent_idx) == enum.num_combos
    assert len(combo_idx) == enum.num_combos
    assert len(valid) == enum.num_combos


def test_parent_indices_correct(cfg):
    expander, enum = make_expander(cfg)
    positions = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    energies = np.array([100.0, 100.0])
    _, _, parent_idx, _, _ = expander.expand(positions, energies, 0)
    B = enum.num_combos
    # First B parents are 0, next B parents are 1
    assert list(parent_idx[:B]) == [0] * B
    assert list(parent_idx[B:2*B]) == [1] * B


def test_east_movement_with_zero_wind(cfg):
    expander, enum = make_expander(cfg)
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([100.0])
    new_pos, _, _, combo_idx, _ = expander.expand(positions, energies, 0)
    # power=100, angle=90 (east): dist = 100 * 1800 = 180000 m east
    power_100_combos = np.where(enum.combos[combo_idx, 1] == 100.0)[0]
    for i in power_100_combos:
        assert abs(new_pos[i, 0] - 180000.0) < 1.0  # x shifted east
        assert abs(new_pos[i, 1]) < 1.0               # y unchanged


def test_wind_adds_to_position():
    full_cfg = AgentConfig(directions=[90], power_step=100)
    wind = ConstantWindModel(wx=10.0, wy=0.0)  # 10 m/s east wind
    energy = FixedEnergyModel(delta=-5.0)
    enum = LegEnumerator(full_cfg, energy, start_z=0.0)
    expander = StateExpander(full_cfg, HeadingMovementModel(), wind, enum, start_z=0.0)
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([100.0])
    new_pos, _, _, combo_idx, _ = expander.expand(positions, energies, 0)
    power_100 = np.where(enum.combos[combo_idx, 1] == 100.0)[0][0]
    # engine: 180000 east + wind: 10*1800=18000 east = 198000
    assert abs(new_pos[power_100, 0] - 198000.0) < 1.0


def test_energy_decreases_by_delta(cfg):
    expander, enum = make_expander(cfg, energy_delta=-5.0)
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([100.0])
    _, new_energy, _, _, _ = expander.expand(positions, energies, 0)
    assert np.all(np.isclose(new_energy, 95.0))


def test_energy_capped_at_100(cfg):
    expander, enum = make_expander(cfg, energy_delta=+50.0)  # recharges
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([80.0])
    _, new_energy, _, _, _ = expander.expand(positions, energies, 0)
    assert np.all(new_energy <= 100.0)


def test_low_energy_candidates_marked_invalid(cfg):
    expander, enum = make_expander(cfg, energy_delta=-5.0)
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([3.0])  # 3 - 5 = -2 → invalid
    _, _, _, _, valid = expander.expand(positions, energies, 0)
    assert not np.any(valid)


def test_altitude_out_of_window_marked_invalid():
    cfg = AgentConfig(directions=[90], power_step=100, altitude_step=100.0, z_window=50.0)
    energy = FixedEnergyModel(delta=0.0)
    enum = LegEnumerator(cfg, energy, start_z=0.0)
    expander = StateExpander(cfg, HeadingMovementModel(), ZeroWindModel(), enum, start_z=0.0)
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([100.0])
    new_pos, _, _, combo_idx, valid = expander.expand(positions, energies, 0)
    # dz=+100 → z=100 > z_max=50 → invalid
    # dz=-100 → z=-100 < z_min=-50 → invalid
    # dz=0 → z=0, within [-50, 50] → valid
    for i in range(len(combo_idx)):
        dz = enum.combos[combo_idx[i], 2]
        if dz == 100.0:
            assert not valid[i]
        elif dz == -100.0:
            assert not valid[i]
        else:  # dz=0 → z=0, within [-50, 50]
            assert valid[i]
