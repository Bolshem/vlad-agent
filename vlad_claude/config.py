import math
from dataclasses import dataclass, field
from typing import Callable, List, Tuple

ScoreFn = Callable[[Tuple, float, Tuple], float]


@dataclass
class AgentConfig:
    directions: List[int] = field(
        default_factory=lambda: [30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360]
    )
    power_step: int = 10
    altitude_step: float = 100.0
    z_window: float = 1000.0
    initial_energy: float = 100.0
    max_steps: int = 1440
    arrival_distance_km: float = 5.0


@dataclass
class SearchConfig:
    beam_width: int = 100


def make_default_score_fn(start: tuple, target: tuple) -> ScoreFn:
    initial_distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(start, target)))
    if initial_distance == 0.0:
        initial_distance = 1.0

    def score_fn(new_pos: tuple, energy: float, target: tuple) -> float:
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(new_pos, target)))
        dist_score = max(0.0, 1.0 - dist / initial_distance)
        energy_score = energy / 100.0
        return 0.7 * dist_score + 0.3 * energy_score

    return score_fn
