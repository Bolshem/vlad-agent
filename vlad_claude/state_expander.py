import warnings

import numpy as np

from .config import AgentConfig
from .interfaces import MovementModel, WindModel
from .leg_enumerator import LegEnumerator

_LEG_SECONDS = 1800.0


class StateExpander:
    def __init__(
        self,
        agent_config: AgentConfig,
        movement_model: MovementModel,
        wind_model: WindModel,
        leg_enumerator: LegEnumerator,
        start_z: float,
    ):
        self._movement = movement_model
        self._wind = wind_model
        self._enumerator = leg_enumerator
        self._z_min = start_z - agent_config.z_window
        self._z_max = start_z + agent_config.z_window
        self._cached_N = -1
        self._cached_parent_indices = None
        self._cached_combo_indices = None

        # Check if batch methods are overridden; warn if using slow scalar fallback
        if type(movement_model).next_pos_batch is MovementModel.next_pos_batch:
            warnings.warn(
                f"{type(movement_model).__name__} uses the default scalar next_pos_batch. "
                "Override next_pos_batch() for vectorised performance at scale.",
                stacklevel=2,
            )
        if type(wind_model).get_wind_batch is WindModel.get_wind_batch:
            warnings.warn(
                f"{type(wind_model).__name__} uses the default scalar get_wind_batch. "
                "Override get_wind_batch() for vectorised performance at scale.",
                stacklevel=2,
            )

    def _get_index_arrays(self, N: int, B: int):
        if N != self._cached_N:
            self._cached_parent_indices = np.repeat(np.arange(N, dtype=np.int32), B)
            self._cached_combo_indices = np.tile(np.arange(B, dtype=np.int32), N)
            self._cached_N = N
        return self._cached_parent_indices, self._cached_combo_indices

    def expand(
        self,
        positions: np.ndarray,
        energies: np.ndarray,
        step: int,
    ):
        """
        Expand the beam by one step.

        Returns
        -------
        new_positions : float64[N*B, 3]
        new_energies  : float64[N*B]
        parent_indices: int32[N*B]   — index into input beam
        combo_indices : int32[N*B]   — index into enumerator.combos
        valid_mask    : bool[N*B]
        """
        N = len(positions)
        B = self._enumerator.num_combos
        combos = self._enumerator.combos         # [B, 3]
        energy_deltas = self._enumerator.energy_deltas  # [B]

        wind_x, wind_y = self._wind.get_wind_batch(
            positions[:, 0], positions[:, 1], positions[:, 2], step
        )

        parent_indices, combo_indices = self._get_index_arrays(N, B)

        pos_rep = positions[parent_indices]      # [N*B, 3]
        dz = combos[combo_indices, 2]            # [N*B]
        directions = self._enumerator.directions_arr[combo_indices]
        powers     = self._enumerator.powers_arr[combo_indices]

        nx, ny, nz = self._movement.next_pos_batch(
            pos_rep[:, 0], pos_rep[:, 1], pos_rep[:, 2] + dz,
            directions, powers,
        )

        nx = nx + wind_x[parent_indices] * _LEG_SECONDS
        ny = ny + wind_y[parent_indices] * _LEG_SECONDS

        new_positions = np.stack([nx, ny, nz], axis=1)

        new_energies = np.minimum(
            energies[parent_indices] + energy_deltas[combo_indices],
            100.0,
        )

        valid_mask = (
            (new_energies >= 0.0)
            & (new_positions[:, 2] >= self._z_min)
            & (new_positions[:, 2] <= self._z_max)
        )

        return new_positions, new_energies, parent_indices, combo_indices, valid_mask
