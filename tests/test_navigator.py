import pytest
from vlad_claude.navigator import navigate
from vlad_claude.config import AgentConfig, SearchConfig, make_default_score_fn
from vlad_claude.models import PathResult
from tests.conftest import HeadingMovementModel, ZeroWindModel, FixedEnergyModel


def test_navigate_finds_arrived_path():
    """
    Agent at origin, target 90 km east.
    Power=50, angle=90: dist = 50 * 1800 = 90000 m east → arrives in 1 step.
    """
    start  = (0.0, 0.0, 0.0)
    target = (90000.0, 0.0, 0.0)
    cfg    = AgentConfig(
        directions=[90],
        power_step=50,
        altitude_step=100.0,
        z_window=1000.0,
        initial_energy=100.0,
        max_steps=5,
        arrival_distance_km=1.0,
    )
    results = navigate(
        start=start,
        target=target,
        movement_model=HeadingMovementModel(),
        wind_model=ZeroWindModel(),
        energy_model=FixedEnergyModel(delta=-5.0),
        agent_config=cfg,
        search_config=SearchConfig(beam_width=3),
    )
    assert len(results) > 0
    assert any(r.arrived for r in results)


def test_navigate_returns_path_result_type():
    start  = (0.0, 0.0, 0.0)
    target = (90000.0, 0.0, 0.0)
    results = navigate(
        start=start,
        target=target,
        movement_model=HeadingMovementModel(),
        wind_model=ZeroWindModel(),
        energy_model=FixedEnergyModel(delta=-5.0),
    )
    assert all(isinstance(r, PathResult) for r in results)


def test_navigate_default_score_fn_used_when_not_provided():
    start  = (0.0, 0.0, 0.0)
    target = (90000.0, 0.0, 0.0)
    results = navigate(
        start=start,
        target=target,
        movement_model=HeadingMovementModel(),
        wind_model=ZeroWindModel(),
        energy_model=FixedEnergyModel(delta=-5.0),
    )
    assert len(results) > 0


def test_navigate_respects_beam_width():
    start  = (0.0, 0.0, 0.0)
    target = (90000.0, 0.0, 0.0)
    results = navigate(
        start=start,
        target=target,
        movement_model=HeadingMovementModel(),
        wind_model=ZeroWindModel(),
        energy_model=FixedEnergyModel(delta=-5.0),
        search_config=SearchConfig(beam_width=2),
    )
    assert len(results) <= 2
