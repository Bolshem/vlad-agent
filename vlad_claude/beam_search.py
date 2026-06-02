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
        self._agent_config = agent_config
        self._search_config = search_config
        self._score_fn = score_fn
        self._score_fn_batch = score_fn_batch
        self._target = np.array(target, dtype=np.float64)
        self._arrival_dist = agent_config.arrival_distance_km * 1000.0

        start_z = float(start[2]) if len(start) > 2 else 0.0
        self._enumerator = LegEnumerator(agent_config, energy_model, start_z)
        self._expander = StateExpander(
            agent_config, movement_model, wind_model, self._enumerator, start_z
        )

        N = search_config.beam_width
        self._positions = np.tile(np.array(start, dtype=np.float64), (N, 1))
        self._energies = np.full(N, agent_config.initial_energy, dtype=np.float64)
        self._cum_scores = np.zeros(N, dtype=np.float64)

        self._pos_table: List[np.ndarray] = []
        self._energy_table: List[np.ndarray] = []
        self._leg_table: List[np.ndarray] = []
        self._score_table: List[np.ndarray] = []
        self._parent_table: List[np.ndarray] = []

        self._arrived_paths: List[PathResult] = []

    def _dist_to_target(self, positions: np.ndarray) -> np.ndarray:
        return np.sqrt(np.sum((positions - self._target) ** 2, axis=1))

    def _score_candidates(
        self, positions: np.ndarray, energies: np.ndarray
    ) -> np.ndarray:
        if self._score_fn_batch is not None:
            return self._score_fn_batch(positions, energies, self._target)
        target = tuple(self._target)
        return np.array(
            [self._score_fn(tuple(positions[i]), float(energies[i]), target)
             for i in range(len(positions))],
            dtype=np.float64,
        )

    def run(self) -> List[PathResult]:
        N = self._search_config.beam_width
        combos = self._enumerator.combos

        for step in range(self._agent_config.max_steps):
            if len(self._positions) == 0:
                break

            new_pos, new_energy, parent_idx, combo_idx, valid = self._expander.expand(
                self._positions, self._energies, step
            )

            new_pos    = new_pos[valid]
            new_energy = new_energy[valid]
            parent_idx = parent_idx[valid]
            combo_idx  = combo_idx[valid]

            if len(new_pos) == 0:
                break

            leg_scores = self._score_candidates(new_pos, new_energy)
            cum_scores = self._cum_scores[parent_idx] + leg_scores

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

            non_arrived = ~arrived_mask
            na_pos    = new_pos[non_arrived]
            na_energy = new_energy[non_arrived]
            na_parent = parent_idx[non_arrived]
            na_combo  = combo_idx[non_arrived]
            na_cum    = cum_scores[non_arrived]
            na_scores = leg_scores[non_arrived]

            if len(na_pos) == 0:
                break

            k = min(N, len(na_pos))
            top_k = (
                np.argpartition(na_cum, -k)[-k:]
                if k < len(na_cum)
                else np.arange(len(na_cum))
            )

            self._pos_table.append(na_pos[top_k])
            self._energy_table.append(na_energy[top_k])
            self._leg_table.append(combos[na_combo[top_k], :2])
            self._score_table.append(na_scores[top_k])
            self._parent_table.append(na_parent[top_k].astype(np.int32))

            self._positions  = na_pos[top_k]
            self._energies   = na_energy[top_k]
            self._cum_scores = na_cum[top_k]

        return self._build_output(N)

    def _build_output(self, N: int) -> List[PathResult]:
        arrived = sorted(
            self._arrived_paths, key=lambda p: p.cumulative_score, reverse=True
        )
        if len(arrived) >= N:
            return arrived[:N]

        backfill_needed = N - len(arrived)
        if not self._pos_table:
            return arrived

        final_step = len(self._pos_table) - 1
        k = min(backfill_needed, len(self._cum_scores))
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

        return sorted(arrived, key=lambda p: p.cumulative_score, reverse=True)
