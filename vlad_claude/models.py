from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Leg:
    direction: int
    power: int


@dataclass
class PathResult:
    legs: List[Leg]
    positions: List[Tuple[float, float, float]]
    energies: List[float]
    leg_scores: List[float]
    cumulative_score: float
    arrived: bool
    steps: int
