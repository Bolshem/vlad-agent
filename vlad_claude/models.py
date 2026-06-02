"""
Core data types shared across the entire navigator.

These are the only types that cross module boundaries — every component
either produces or consumes Leg and PathResult, so keeping them here
avoids circular imports.
"""

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Leg:
    """
    A single flight control decision: which direction to fly and at what engine power.

    frozen=True makes Leg immutable AND hashable, which matters because
    LegEnumerator uses (direction, power) pairs as dict keys when caching
    energy deltas.  Two Leg objects with the same values are considered equal
    and hash to the same bucket — that is the intended behaviour.

    direction : compass heading in degrees, must be a multiple of 30
                (30=NNE, 60=ENE, 90=E, 180=S, 270=W, 360=N)
    power     : engine power as a percentage 0–100, must be a multiple of
                AgentConfig.power_step (default 10)
                0% = engine off, 100% = full thrust
    """
    direction: int
    power: int


@dataclass
class PathResult:
    """
    A complete flight path returned by the beam search.

    Each list has one entry per leg flown, in chronological order.
    If the agent arrived at the target, `arrived` is True and the final
    position in `positions` is within arrival_distance_km of the target.
    If the search exhausted max_steps or ran out of energy before arriving,
    `arrived` is False and the path represents the best trajectory found.

    legs             : sequence of (direction, power) decisions taken
    positions        : (x, y, z) in metres after each leg
    energies         : remaining battery percentage after each leg
    leg_scores       : score contribution of each individual leg (0–1)
    cumulative_score : sum of all leg_scores — used to rank paths
    arrived          : True if the agent reached within arrival_distance of target
    steps            : total number of legs flown  (== len(legs))
    """
    legs: List[Leg]
    positions: List[Tuple[float, float, float]]
    energies: List[float]
    leg_scores: List[float]
    cumulative_score: float
    arrived: bool
    steps: int
