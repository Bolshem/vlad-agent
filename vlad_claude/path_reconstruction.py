"""
Reconstructs complete PathResult objects from BeamSearch's parent-pointer tables.

How parent-pointer tables work
-------------------------------
BeamSearch maintains five parallel lists, one entry per search step:

  pos_table[t]    — float64[N_t, 3]  positions of surviving paths after step t
  energy_table[t] — float64[N_t]     energy levels after step t
  leg_table[t]    — int[N_t, 2]      (direction, power) chosen at step t
  score_table[t]  — float64[N_t]     per-leg score at step t
  parent_table[t] — int32[N_t]       index of each path's parent in tables[t-1]

At the end of the search (or when a path arrives mid-search), we walk these
tables *backwards* from the final state to step 0, collecting legs, positions,
energies, and scores, then reverse the collected lists to get chronological order.

Two reconstruction cases
------------------------
1. reconstruct_survivor — path that never arrived; final state is in the tables.
   Walk from (final_step, final_idx) backwards through parent_table to step 0.

2. reconstruct_arrived  — path that arrived during the search.
   The arrival leg is NOT in the tables (tables are updated *after* arrivals are
   collected).  We hold the arrival leg's data as separate parameters and walk
   back through the tables for all prior steps.

In both cases parent_table[0] is never read — the walk stops after recording
the data at t=0 without following the pointer, because t=0 has no predecessor
in the tables (the predecessor is the identical starting state, not stored).
"""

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
    """
    Reconstruct a path that did NOT arrive — its final state is in the tables.

    final_step : index of the last table entry (0-indexed step count - 1)
    final_idx  : row index within pos_table[final_step] for this path
    cum_score  : total accumulated score (passed in to avoid recomputing)

    The walk builds lists in reverse order (latest step first), then reverses
    them so the returned PathResult has chronological ordering.
    """
    legs, positions, energies, leg_scores = [], [], [], []
    idx = final_idx

    for t in range(final_step, -1, -1):
        # Read this step's leg and state for the current path index
        d, p = int(leg_table[t][idx, 0]), int(leg_table[t][idx, 1])
        legs.append(Leg(direction=d, power=p))
        positions.append(tuple(pos_table[t][idx]))
        energies.append(float(energy_table[t][idx]))
        leg_scores.append(float(score_table[t][idx]))

        # Follow the parent pointer to find this path's predecessor at step t-1.
        # At t=0 there is no predecessor entry in the tables, so we stop.
        if t > 0:
            idx = int(parent_table[t][idx])

    # Lists were built last-to-first; reverse to get chronological order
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
    direct_pos: np.ndarray,    # position after the arrival leg
    direct_energy: float,      # energy after the arrival leg
    direct_direction: int,     # direction chosen for the arrival leg
    direct_power: int,         # power chosen for the arrival leg
    direct_leg_score: float,   # score contribution of the arrival leg
    parent_at_prev_step: int,  # index of this path's parent in pos_table[step-1]
    cum_score: float,
    pos_table: List[np.ndarray],
    energy_table: List[np.ndarray],
    leg_table: List[np.ndarray],
    score_table: List[np.ndarray],
    parent_table: List[np.ndarray],
) -> PathResult:
    """
    Reconstruct a path that arrived at the target during step `step`.

    The arrival leg's data (direct_*) is NOT in the tables — tables only hold
    surviving non-arrived states.  We seed the reverse walk with the arrival
    leg's data, then walk back through the tables for steps 0 … step-1.

    For step=0 (arrived on the very first leg) the tables are empty so no
    walk-back is needed — the result is a one-leg path.
    """
    # Start with the arrival leg (the "direct" step, not yet in tables)
    legs = [Leg(direction=direct_direction, power=direct_power)]
    positions = [tuple(direct_pos)]
    energies = [float(direct_energy)]
    leg_scores = [float(direct_leg_score)]

    if step > 0:
        # Walk back through the tables for steps 0 … step-1
        # parent_at_prev_step is an index into pos_table[step-1]
        idx = parent_at_prev_step
        for t in range(step - 1, -1, -1):
            d, p = int(leg_table[t][idx, 0]), int(leg_table[t][idx, 1])
            legs.append(Leg(direction=d, power=p))
            positions.append(tuple(pos_table[t][idx]))
            energies.append(float(energy_table[t][idx]))
            leg_scores.append(float(score_table[t][idx]))
            if t > 0:
                idx = int(parent_table[t][idx])

    # Reverse to get chronological order (arrival leg becomes the last entry)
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
