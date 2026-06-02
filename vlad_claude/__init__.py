"""
vlad_claude — Flying-Agent Beam-Search Navigator

Public API:

    navigate()                     — run the beam search, returns List[PathResult]

    AgentConfig                    — flight envelope parameters
    SearchConfig                   — beam width
    ScoreFn / ScoreFnBatch         — type aliases for score functions
    make_default_score_fn()        — build the default scalar scorer
    make_default_score_fn_batch()  — build the default vectorised scorer

    Leg / PathResult               — core data types

    MovementModel                  — ABC: implement next_pos() + optionally next_pos_batch()
    WindModel                      — ABC: implement get_wind() + optionally get_wind_batch()
    EnergyModel                    — ABC: implement calculate_energy()

Quick start:

    from vlad_claude import navigate, AgentConfig, SearchConfig
    from vlad_claude.defaults import SimpleMovementModel, ZeroWind, ConstantEnergyModel

    results = navigate(
        start=(0.0, 0.0, 500.0),
        target=(100_000.0, 0.0, 500.0),
        movement_model=SimpleMovementModel(max_speed_ms=50.0),
        wind_model=ZeroWind(),
        energy_model=ConstantEnergyModel(delta_per_leg=-5.0),
        search_config=SearchConfig(beam_width=500),
    )
    print(results[0])
"""

from .navigator import navigate
from .config import (
    AgentConfig, SearchConfig,
    ScoreFn, ScoreFnBatch,
    make_default_score_fn, make_default_score_fn_batch,
)
from .models import Leg, PathResult
from .interfaces import MovementModel, WindModel, EnergyModel

__all__ = [
    "navigate",
    "AgentConfig", "SearchConfig", "ScoreFn", "ScoreFnBatch",
    "make_default_score_fn", "make_default_score_fn_batch",
    "Leg", "PathResult",
    "MovementModel", "WindModel", "EnergyModel",
]
