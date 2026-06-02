import math
from dataclasses import dataclass, field
from typing import Callable, List, Tuple

import numpy as np

ScoreFn = Callable[[Tuple, float, Tuple], float]
ScoreFnBatch = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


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


def make_default_score_fn_batch(start: tuple, target: tuple) -> ScoreFnBatch:
    """Vectorised version of the default score function for production use."""
    initial_distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(start, target)))
    if initial_distance == 0.0:
        initial_distance = 1.0
    target_arr = np.array(target, dtype=np.float64)

    def score_fn_batch(positions: np.ndarray, energies: np.ndarray, _target: np.ndarray) -> np.ndarray:
        dists = np.sqrt(np.sum((positions - target_arr) ** 2, axis=1))
        dist_scores = np.maximum(0.0, 1.0 - dists / initial_distance)
        energy_scores = energies / 100.0
        return 0.7 * dist_scores + 0.3 * energy_scores

    return score_fn_batch
