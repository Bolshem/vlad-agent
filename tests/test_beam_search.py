import numpy as np
import pytest
from vlad_claude.beam_search import BeamSearch
from vlad_claude.config import AgentConfig, SearchConfig, make_default_score_fn
from vlad_claude.models import Leg, PathResult
from tests.conftest import (
    HeadingMovementModel, ZeroWindModel, FixedEnergyModel, ConstantWindModel
)


def make_beam(
    start=(0.0, 0.0, 0.0),
    target=(90000.0, 0.0, 0.0),
    beam_width=5,
    max_steps=10,
    arrival_km=5.0,
    energy_delta=-5.0,
    directions=None,
    power_step=100,
):
    directions = directions or [90]
    cfg = AgentConfig(
        directions=directions,
        power_step=power_step,
        altitude_step=100.0,
        z_window=1000.0,
        initial_energy=100.0,
        max_steps=max_steps,
        arrival_distance_km=arrival_km,
    )
    search = SearchConfig(beam_width=beam_width)
    score_fn = make_default_score_fn(start, target)
    return BeamSearch(
        agent_config=cfg,
        search_config=search,
        movement_model=HeadingMovementModel(),
        wind_model=ZeroWindModel(),
        energy_model=FixedEnergyModel(delta=energy_delta),
        score_fn=score_fn,
        start=start,
        target=target,
    )


def test_arrived_path_has_arrived_true():
    # power=50, angle=90: x = 50*1800 = 90000. Target=(90000,0,0). dist=0 < 5km.
    bs = make_beam(target=(90000.0, 0.0, 0.0), directions=[90], power_step=50)
    results = bs.run()
    arrived = [r for r in results if r.arrived]
    assert len(arrived) >= 1


def test_results_sorted_by_cumulative_score_descending():
    bs = make_beam(directions=[90, 180], power_step=50, beam_width=10)
    results = bs.run()
    scores = [r.cumulative_score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_no_result_exceeds_beam_width():
    bs = make_beam(beam_width=3)
    results = bs.run()
    assert len(results) <= 3


def test_all_paths_have_positive_energy():
    bs = make_beam(beam_width=5, energy_delta=-5.0)
    results = bs.run()
    for path in results:
        assert all(e >= 0 for e in path.energies)


def test_path_legs_match_steps():
    bs = make_beam(beam_width=5, max_steps=3)
    results = bs.run()
    for path in results:
        assert len(path.legs) == path.steps
        assert len(path.positions) == path.steps
        assert len(path.energies) == path.steps


def test_empty_beam_when_energy_depletes_fast():
    # Energy delta so large all paths die in 1 step
    bs = make_beam(beam_width=5, energy_delta=-200.0, max_steps=5)
    results = bs.run()
    # All paths should be non-arrived survivors (none arrive) and possibly empty
    assert results == []


def test_single_step_arrival():
    # Exactly reaches target in one step; no other direction
    bs = make_beam(
        start=(0.0, 0.0, 0.0),
        target=(90000.0, 0.0, 0.0),
        directions=[90],
        power_step=50,
        beam_width=2,
        max_steps=1,
        arrival_km=1.0,
    )
    results = bs.run()
    arrived = [r for r in results if r.arrived]
    assert len(arrived) >= 1
    assert arrived[0].steps == 1
    assert arrived[0].legs[0] == Leg(direction=90, power=50)


def test_output_globally_sorted_arrived_and_survivors():
    """Output must be sorted by cumulative_score even when mixing arrived and survivor paths."""
    bs = make_beam(
        start=(0.0, 0.0, 0.0),
        target=(90000.0, 0.0, 0.0),
        directions=[90, 180],  # 90=east (towards target), 180=south (away)
        power_step=50,
        beam_width=10,
        max_steps=5,
        arrival_km=5.0,
    )
    results = bs.run()
    scores = [r.cumulative_score for r in results]
    assert scores == sorted(scores, reverse=True)
