"""
The main beam search loop.

Beam search overview
--------------------
Beam search is a heuristic graph search that keeps only the top-N "most
promising" partial paths alive at each step (the "beam").  Unlike exhaustive
BFS, it trades completeness for tractability — it can miss the globally optimal
path, but it finds a very good path quickly.

At each step the algorithm:
  1. EXPAND   — apply all B leg combos to each of the N active paths → N×B candidates
  2. PRUNE    — discard candidates with energy < 0 or altitude out of range
  3. SCORE    — evaluate each surviving candidate with the score function
  4. COLLECT  — pull out any candidates that have reached the target (arrived)
  5. TRIM     — keep only the top-N non-arrived candidates (by cumulative score)
  6. RECORD   — save this step's surviving states in the parent-pointer tables

Parent-pointer tables
---------------------
Instead of storing full path histories for each of the N paths (which would use
O(N × steps) memory), we store only the *index of the parent path* for each
surviving state.  At the end we walk these pointers backwards to reconstruct
any path we want.

Tables are updated AFTER arrived paths are collected.  This means when we call
reconstruct_arrived at step t, the tables contain complete data for steps 0…t-1,
which is exactly what the walk-back needs.

Output
------
Returns up to `beam_width` PathResult objects sorted by cumulative_score
descending.  Arrived paths come first; if fewer than beam_width paths arrived,
the remaining slots are filled with the best surviving non-arrived paths.
"""

from typing import List, Optional

import numpy as np

from .config import AgentConfig, SearchConfig, ScoreFn, ScoreFnBatch
from .interfaces import EnergyModel, MovementModel, WindModel
from .leg_enumerator import LegEnumerator
from .models import PathResult
from .path_reconstruction import reconstruct_arrived, reconstruct_survivor
from .state_expander import StateExpander


class BeamSearch:
    def __init__(
        self,
        agent_config: AgentConfig,
        search_config: SearchConfig,
        movement_model: MovementModel,
        wind_model: WindModel,
        energy_model: EnergyModel,
        score_fn: ScoreFn,
        start: tuple,
        target: tuple,
        score_fn_batch: Optional[ScoreFnBatch] = None,
    ):
        """
        Wire together all components for one search run.

        score_fn_batch : if provided, used instead of the scalar score_fn loop.
                         Provide this for production runs — the scalar loop is
                         O(N×B) Python iterations per step.
        """
        self._agent_config = agent_config
        self._search_config = search_config
        self._score_fn = score_fn
        self._score_fn_batch = score_fn_batch

        # Convert target to a NumPy array once for fast distance calculations
        self._target = np.array(target, dtype=np.float64)
        # Arrival threshold in metres (config stores it in km)
        self._arrival_dist = agent_config.arrival_distance_km * 1000.0

        start_z = float(start[2]) if len(start) > 2 else 0.0

        # Build the combo table and expander (both live for the full run)
        self._enumerator = LegEnumerator(agent_config, energy_model, start_z)
        self._expander = StateExpander(
            agent_config, movement_model, wind_model, self._enumerator, start_z
        )

        # --- Initial beam: N identical copies of the starting state ---
        # All paths start at the same position with the same energy.
        # Diversity emerges at step 0 when different combos are applied.
        N = search_config.beam_width
        self._positions = np.tile(np.array(start, dtype=np.float64), (N, 1))
        self._energies = np.full(N, agent_config.initial_energy, dtype=np.float64)
        self._cum_scores = np.zeros(N, dtype=np.float64)

        # --- Parent-pointer tables ---
        # Each list grows by one entry per step.
        # tables[t] has shape [N_t, ...] where N_t ≤ beam_width.
        self._pos_table: List[np.ndarray] = []     # position after each step
        self._energy_table: List[np.ndarray] = []  # energy after each step
        self._leg_table: List[np.ndarray] = []     # (direction, power) chosen
        self._score_table: List[np.ndarray] = []   # per-leg score
        self._parent_table: List[np.ndarray] = []  # parent index in tables[t-1]

        # Arrived paths are collected here and returned at the end
        self._arrived_paths: List[PathResult] = []

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _dist_to_target(self, positions: np.ndarray) -> np.ndarray:
        """Euclidean distance (metres) from each candidate position to the target."""
        return np.sqrt(np.sum((positions - self._target) ** 2, axis=1))

    def _score_candidates(
        self, positions: np.ndarray, energies: np.ndarray
    ) -> np.ndarray:
        """
        Score all valid candidates in a single call.

        Uses the batch function if available (fast NumPy path), otherwise
        falls back to the scalar function in a Python loop (slow but correct).
        """
        if self._score_fn_batch is not None:
            # Fast path: one vectorised call over all candidates
            return self._score_fn_batch(positions, energies, self._target)
        # Slow path: Python loop, acceptable for small beams or custom score functions
        target = tuple(self._target)
        return np.array(
            [self._score_fn(tuple(positions[i]), float(energies[i]), target)
             for i in range(len(positions))],
            dtype=np.float64,
        )

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> List[PathResult]:
        """
        Execute the beam search and return the top-N paths.

        The loop runs until one of:
          - max_steps is reached
          - the beam empties (all paths either arrived or died)
          - all non-arrived candidates at some step are invalid (energy / altitude)
        """
        N = self._search_config.beam_width
        # Capture combos reference once — used to extract (direction, power)
        # for arrived candidates without going back through the filtered indices
        combos = self._enumerator.combos

        for step in range(self._agent_config.max_steps):
            if len(self._positions) == 0:
                break  # beam is empty — all paths died earlier

            # ---------------------------------------------------------
            # 1. EXPAND: produce N×B candidates
            # ---------------------------------------------------------
            new_pos, new_energy, parent_idx, combo_idx, valid = self._expander.expand(
                self._positions, self._energies, step
            )

            # ---------------------------------------------------------
            # 2. PRUNE: discard hard-constraint violations
            # ---------------------------------------------------------
            new_pos    = new_pos[valid]
            new_energy = new_energy[valid]
            parent_idx = parent_idx[valid]
            combo_idx  = combo_idx[valid]

            if len(new_pos) == 0:
                break  # every candidate violated a hard constraint

            # ---------------------------------------------------------
            # 3. SCORE: cumulative = parent's cumulative + this leg's score
            # ---------------------------------------------------------
            leg_scores = self._score_candidates(new_pos, new_energy)
            cum_scores = self._cum_scores[parent_idx] + leg_scores

            # ---------------------------------------------------------
            # 4. COLLECT arrivals
            # IMPORTANT: this happens BEFORE tables are updated for step t.
            # reconstruct_arrived walks tables[0..t-1] which are already complete.
            # ---------------------------------------------------------
            dists = self._dist_to_target(new_pos)
            arrived_mask = dists < self._arrival_dist

            for i in np.where(arrived_mask)[0]:
                path = reconstruct_arrived(
                    step=step,
                    direct_pos=new_pos[i],
                    direct_energy=float(new_energy[i]),
                    direct_direction=int(combos[combo_idx[i], 0]),
                    direct_power=int(combos[combo_idx[i], 1]),
                    direct_leg_score=float(leg_scores[i]),
                    parent_at_prev_step=int(parent_idx[i]),
                    cum_score=float(cum_scores[i]),
                    pos_table=self._pos_table,
                    energy_table=self._energy_table,
                    leg_table=self._leg_table,
                    score_table=self._score_table,
                    parent_table=self._parent_table,
                )
                self._arrived_paths.append(path)

            # ---------------------------------------------------------
            # 5. TRIM: keep top-N non-arrived candidates
            # ---------------------------------------------------------
            non_arrived = ~arrived_mask
            na_pos    = new_pos[non_arrived]
            na_energy = new_energy[non_arrived]
            na_parent = parent_idx[non_arrived]
            na_combo  = combo_idx[non_arrived]
            na_cum    = cum_scores[non_arrived]
            na_scores = leg_scores[non_arrived]

            if len(na_pos) == 0:
                break  # all valid candidates arrived — search complete

            k = min(N, len(na_pos))
            # np.argpartition is O(M) — faster than a full sort for keeping top-k
            top_k = (
                np.argpartition(na_cum, -k)[-k:]
                if k < len(na_cum)
                else np.arange(len(na_cum))
            )

            # ---------------------------------------------------------
            # 6. RECORD: write surviving states into the parent-pointer tables
            # ---------------------------------------------------------
            # combos[:, :2] extracts only (direction, power); dz is not needed
            # for path reconstruction because altitude is recoverable from positions.
            self._pos_table.append(na_pos[top_k])
            self._energy_table.append(na_energy[top_k])
            self._leg_table.append(combos[na_combo[top_k], :2])
            self._score_table.append(na_scores[top_k])
            # parent_idx values index into self._positions (= tables[t-1] for t>0)
            self._parent_table.append(na_parent[top_k].astype(np.int32))

            # Advance the beam to the survivors of this step
            self._positions  = na_pos[top_k]
            self._energies   = na_energy[top_k]
            self._cum_scores = na_cum[top_k]

        return self._build_output(N)

    # ------------------------------------------------------------------
    # Output building
    # ------------------------------------------------------------------

    def _build_output(self, N: int) -> List[PathResult]:
        """
        Build the final top-N result list.

        Arrived paths are sorted first.  If fewer than N paths arrived, the
        remaining slots are filled with the best surviving beam states.
        The combined list is sorted globally so the returned ordering is always
        by cumulative_score descending regardless of arrived/not-arrived status.
        """
        # Sort arrived paths by score (best first)
        arrived = sorted(
            self._arrived_paths, key=lambda p: p.cumulative_score, reverse=True
        )
        if len(arrived) >= N:
            return arrived[:N]

        # Backfill with best surviving (non-arrived) paths
        backfill_needed = N - len(arrived)
        if not self._pos_table:
            # pos_table is empty when no steps produced surviving non-arrived paths
            return arrived

        final_step = len(self._pos_table) - 1
        k = min(backfill_needed, len(self._cum_scores))
        # argsort gives ascending order; slice from the end for descending top-k
        top_k = np.argsort(self._cum_scores)[-k:][::-1]

        for idx in top_k:
            path = reconstruct_survivor(
                final_step=final_step,
                final_idx=int(idx),
                cum_score=float(self._cum_scores[idx]),
                pos_table=self._pos_table,
                energy_table=self._energy_table,
                leg_table=self._leg_table,
                score_table=self._score_table,
                parent_table=self._parent_table,
            )
            arrived.append(path)

        # Final sort ensures the combined arrived+survivor list is globally ordered
        return sorted(arrived, key=lambda p: p.cumulative_score, reverse=True)
