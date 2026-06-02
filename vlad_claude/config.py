"""
Configuration dataclasses and scoring functions.

AgentConfig controls what moves are legal (which directions, how much power,
altitude window).  SearchConfig controls how wide the beam search is.
The score functions map a candidate position + energy onto a single float
that the beam search uses to decide which paths to keep.
"""

import math
from dataclasses import dataclass, field
from typing import Callable, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Type aliases for score functions
# ---------------------------------------------------------------------------

# Scalar score function: called once per candidate.
# Arguments: (new_position, energy_percent, target_position) -> score in [0, 1]
# Useful for custom logic that is hard to vectorise.
ScoreFn = Callable[[Tuple, float, Tuple], float]

# Batch score function: called once per step with all candidates at once.
# Arguments: (positions[M,3], energies[M], target[3]) -> scores[M]
# Much faster than ScoreFn at production scale (N=10,000 beam width).
ScoreFnBatch = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Flight and search configuration
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    """
    All parameters that control the agent's flight envelope.

    directions        : allowed compass headings in degrees.
                        Default: every 30° around the compass (12 headings).
                        Finer resolution = larger branching factor = slower search.

    power_step        : power is always a multiple of this value.
                        Allowed powers = range(0, 101, power_step).
                        Default 10 gives powers [0, 10, 20, ..., 100] (11 levels).

    altitude_step     : at each leg the agent may go up, stay level, or go down
                        by this many metres.  This is the only altitude control.

    z_window          : the agent is not allowed to fly more than this many metres
                        above or below its *starting* altitude.
                        Candidates outside this window are pruned before scoring.

    initial_energy    : starting battery level in percent (0–100).
                        The battery is capped at 100% (it cannot be overcharged).
                        The search terminates a path when energy < 0%.

    max_steps         : hard upper limit on leg count.
                        Default 1440 = 30 days × 48 half-hour legs.
                        The search stops automatically if the beam empties first.

    arrival_distance_km : how close (in km) the agent must get to the target
                          before the path is marked as arrived.
                          Euclidean distance in 3D (metres) is compared against
                          this value converted to metres (× 1000).
    """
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
    """
    Controls beam width — the only search parameter.

    beam_width : how many candidate paths to keep alive after each step.
                 Higher values find better paths but use more memory and CPU.
                 Rule of thumb:
                   10–100   : fast exploration / debugging
                   1 000    : good quality for moderate problems
                   10 000   : production quality, requires a native batch
                              movement model for acceptable speed
    """
    beam_width: int = 100


# ---------------------------------------------------------------------------
# Default score functions
# ---------------------------------------------------------------------------

def make_default_score_fn(start: tuple, target: tuple) -> ScoreFn:
    """
    Build the default scalar score function.

    The score for a candidate is a weighted blend of two normalised sub-scores:
      - distance score  : 1 − (dist_to_target / initial_A_to_B_distance), clamped to [0, 1]
      - energy score    : remaining_energy / 100

    Combined: 0.7 × dist_score + 0.3 × energy_score

    Binding `initial_distance` at construction time (closure) means the returned
    callable has the simple (pos, energy, target) → float signature required by
    BeamSearch, without needing to recompute the A→B baseline on every call.

    Use make_default_score_fn_batch for production runs — this scalar version
    is called in a Python loop over all valid candidates which is slow at scale.
    """
    # Compute A→B distance once; used to normalise all future distance readings
    initial_distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(start, target)))
    if initial_distance == 0.0:
        # Degenerate case: start == target.  Any position scores 1.0 on distance.
        initial_distance = 1.0

    def score_fn(new_pos: tuple, energy: float, target: tuple) -> float:
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(new_pos, target)))
        dist_score = max(0.0, 1.0 - dist / initial_distance)
        energy_score = energy / 100.0
        return 0.7 * dist_score + 0.3 * energy_score

    return score_fn


def make_default_score_fn_batch(start: tuple, target: tuple) -> ScoreFnBatch:
    """
    Build the vectorised (NumPy) version of the default score function.

    Identical maths to make_default_score_fn but operates on entire arrays
    of candidates at once instead of one-at-a-time.  This is automatically
    used by navigate() when no custom score_fn is provided, making the
    scoring step O(M) NumPy operations instead of a Python loop over M items.

    At beam_width=10,000 and branching_factor=396 this processes ~4M candidates
    per step in a handful of vectorised calls instead of 4M Python iterations.
    """
    initial_distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(start, target)))
    if initial_distance == 0.0:
        initial_distance = 1.0
    # Convert target to a NumPy array once so subtraction is fully vectorised
    target_arr = np.array(target, dtype=np.float64)

    def score_fn_batch(positions: np.ndarray, energies: np.ndarray, _target: np.ndarray) -> np.ndarray:
        # Euclidean distance from each candidate position to the target
        dists = np.sqrt(np.sum((positions - target_arr) ** 2, axis=1))
        dist_scores = np.maximum(0.0, 1.0 - dists / initial_distance)
        energy_scores = energies / 100.0
        return 0.7 * dist_scores + 0.3 * energy_scores

    return score_fn_batch
