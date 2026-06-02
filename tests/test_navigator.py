from vlad_claude.navigator import navigate
from vlad_claude.config import AgentConfig, SearchConfig
from vlad_claude.models import PathResult
from tests.conftest import HeadingMovementModel, ZeroWindModel, FixedEnergyModel, ConstantWindModel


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
    """Results should be sorted by score consistent with default score_fn (closer + more energy = higher)."""
    start  = (0.0, 0.0, 0.0)
    target = (90000.0, 0.0, 0.0)
    results = navigate(
        start=start,
        target=target,
        movement_model=HeadingMovementModel(),
        wind_model=ZeroWindModel(),
        energy_model=FixedEnergyModel(delta=-5.0),
        agent_config=AgentConfig(
            directions=[90, 180],  # 90=east (toward target), 180=south (away)
            power_step=50,
            max_steps=3,
            arrival_distance_km=1.0,
        ),
        search_config=SearchConfig(beam_width=4),
    )
    assert len(results) > 0
    # Arrived paths (closer to target) should score higher than paths going south
    arrived = [r for r in results if r.arrived]
    not_arrived = [r for r in results if not r.arrived]
    if arrived and not_arrived:
        assert arrived[0].cumulative_score >= not_arrived[0].cumulative_score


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


def test_navigate_wind_shifts_position():
    """Wind displacement should affect path — agent heading east with southward wind ends up southeast."""
    start  = (0.0, 0.0, 0.0)
    target = (90000.0, -18000.0, 0.0)  # 90km east + 18km south (= wind displacement in 1 step)
    # Wind: 10 m/s south (wy = -10), over 1800s = -18000m south
    cfg = AgentConfig(
        directions=[90],      # east only
        power_step=50,        # power=50 → 50*1800=90000m east
        max_steps=3,
        arrival_distance_km=1.0,
    )
    results = navigate(
        start=start,
        target=target,
        movement_model=HeadingMovementModel(),
        wind_model=ConstantWindModel(wx=0.0, wy=-10.0),
        energy_model=FixedEnergyModel(delta=-5.0),
        agent_config=cfg,
        search_config=SearchConfig(beam_width=3),
    )
    assert any(r.arrived for r in results), "Agent should arrive at wind-shifted target"
