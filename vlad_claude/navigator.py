"""
Top-level entry point for the flying-agent navigator.

This module provides a single function, navigate(), which wires together all
the internal components and returns a ranked list of flight paths.

Typical usage:

    from vlad_claude import navigate, AgentConfig, SearchConfig
    from my_models import MyMovementModel, MyWindModel, MyEnergyModel

    results = navigate(
        start=(0.0, 0.0, 500.0),          # (x, y, z) in metres
        target=(200_000.0, 0.0, 500.0),   # 200 km east, same altitude
        movement_model=MyMovementModel(),
        wind_model=MyWindModel(),
        energy_model=MyEnergyModel(),
        search_config=SearchConfig(beam_width=1000),
    )

    best = results[0]
    print(f"Arrived: {best.arrived}, steps: {best.steps}")

See vlad_claude/defaults.py for ready-to-use default implementations of the
three model interfaces if you just want to experiment.
"""

from typing import List, Optional

from .beam_search import BeamSearch
from .config import (
    AgentConfig, SearchConfig, ScoreFn, ScoreFnBatch,
    make_default_score_fn, make_default_score_fn_batch,
)
from .interfaces import EnergyModel, MovementModel, WindModel
from .models import PathResult


def navigate(
    start: tuple,
    target: tuple,
    movement_model: MovementModel,
    wind_model: WindModel,
    energy_model: EnergyModel,
    agent_config: Optional[AgentConfig] = None,
    search_config: Optional[SearchConfig] = None,
    score_fn: Optional[ScoreFn] = None,
    score_fn_batch: Optional[ScoreFnBatch] = None,
) -> List[PathResult]:
    """
    Find the top-N flight paths from start to target using beam search.

    Parameters
    ----------
    start, target
        (x, y, z) positions in metres.  All three models must use the same
        coordinate system.

    movement_model
        Implements MovementModel.next_pos() — engine-only movement, no wind.
        For production scale override next_pos_batch() with a vectorised
        implementation.

    wind_model
        Implements WindModel.get_wind() — returns (wind_x, wind_y) in m/s at
        a given position and 30-minute step index.  Override get_wind_batch()
        for vectorised lookups.

    energy_model
        Implements EnergyModel.calculate_energy() — returns the energy delta
        (% of battery) for a given Leg.  Called only 132 times at startup.

    agent_config
        Flight envelope parameters.  Uses AgentConfig() defaults if None.

    search_config
        Beam width.  Uses SearchConfig() (beam_width=100) if None.

    score_fn
        Custom scalar score function (pos, energy, target) → float.
        If None, the default weighted distance+energy function is used.
        When using the default, score_fn_batch is also auto-wired.

    score_fn_batch
        Vectorised counterpart to score_fn.  Auto-wired when using the
        default score function.  Supply this alongside a custom score_fn
        for best performance at large beam widths.

    Returns
    -------
    List of PathResult, sorted by cumulative_score descending.
    Length ≤ search_config.beam_width.
    Arrived paths (reached within arrival_distance_km of target) appear first.
    """
    if agent_config is None:
        agent_config = AgentConfig()
    if search_config is None:
        search_config = SearchConfig()

    # Auto-wire the vectorised batch scorer when using the default score function.
    # This avoids a Python loop over millions of candidates per step.
    if score_fn is None:
        score_fn = make_default_score_fn(start, target)
        if score_fn_batch is None:
            score_fn_batch = make_default_score_fn_batch(start, target)

    search = BeamSearch(
        agent_config=agent_config,
        search_config=search_config,
        movement_model=movement_model,
        wind_model=wind_model,
        energy_model=energy_model,
        score_fn=score_fn,
        start=start,
        target=target,
        score_fn_batch=score_fn_batch,
    )
    return search.run()
