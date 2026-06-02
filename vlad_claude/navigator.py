from typing import List, Optional

from .beam_search import BeamSearch
from .config import AgentConfig, SearchConfig, ScoreFn, ScoreFnBatch, make_default_score_fn, make_default_score_fn_batch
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
    Find the top-N paths from start to target.

    Parameters
    ----------
    start, target : (x, y, z) in metres
    movement_model : engine-only movement (no wind)
    wind_model     : wind at a given position and step
    energy_model   : energy delta per leg
    agent_config   : flight constraints and step parameters (uses defaults if None)
    search_config  : beam width (uses default of 100 if None)
    score_fn       : callable(new_pos, energy, target) -> float  (uses default if None)

    Returns
    -------
    List[PathResult] sorted by cumulative_score descending, length <= beam_width
    """
    if agent_config is None:
        agent_config = AgentConfig()
    if search_config is None:
        search_config = SearchConfig()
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
