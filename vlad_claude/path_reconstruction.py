from typing import List

import numpy as np

from .models import Leg, PathResult


def reconstruct_survivor(
    final_step: int,
    final_idx: int,
    cum_score: float,
    pos_table: List[np.ndarray],
    energy_table: List[np.ndarray],
    leg_table: List[np.ndarray],
    score_table: List[np.ndarray],
    parent_table: List[np.ndarray],
) -> PathResult:
    """Reconstruct a surviving (non-arrived) beam path by walking parent pointers."""
    legs, positions, energies, leg_scores = [], [], [], []
    idx = final_idx
    for t in range(final_step, -1, -1):
        d, p = int(leg_table[t][idx, 0]), int(leg_table[t][idx, 1])
        legs.append(Leg(direction=d, power=p))
        positions.append(tuple(pos_table[t][idx]))
        energies.append(float(energy_table[t][idx]))
        leg_scores.append(float(score_table[t][idx]))
        if t > 0:
            idx = int(parent_table[t][idx])
    legs.reverse()
    positions.reverse()
    energies.reverse()
    leg_scores.reverse()
    return PathResult(
        legs=legs,
        positions=positions,
        energies=energies,
        leg_scores=leg_scores,
        cumulative_score=cum_score,
        arrived=False,
        steps=final_step + 1,
    )


def reconstruct_arrived(
    step: int,
    direct_pos: np.ndarray,
    direct_energy: float,
    direct_direction: int,
    direct_power: int,
    direct_leg_score: float,
    parent_at_prev_step: int,
    cum_score: float,
    pos_table: List[np.ndarray],
    energy_table: List[np.ndarray],
    leg_table: List[np.ndarray],
    score_table: List[np.ndarray],
    parent_table: List[np.ndarray],
) -> PathResult:
    """Reconstruct a path that arrived at `step`."""
    legs = [Leg(direction=direct_direction, power=direct_power)]
    positions = [tuple(direct_pos)]
    energies = [float(direct_energy)]
    leg_scores = [float(direct_leg_score)]

    if step > 0:
        idx = parent_at_prev_step
        for t in range(step - 1, -1, -1):
            d, p = int(leg_table[t][idx, 0]), int(leg_table[t][idx, 1])
            legs.append(Leg(direction=d, power=p))
            positions.append(tuple(pos_table[t][idx]))
            energies.append(float(energy_table[t][idx]))
            leg_scores.append(float(score_table[t][idx]))
            if t > 0:
                idx = int(parent_table[t][idx])

    legs.reverse()
    positions.reverse()
    energies.reverse()
    leg_scores.reverse()
    return PathResult(
        legs=legs,
        positions=positions,
        energies=energies,
        leg_scores=leg_scores,
        cumulative_score=cum_score,
        arrived=True,
        steps=step + 1,
    )
