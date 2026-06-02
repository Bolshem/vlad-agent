"""
Expands the active beam by one step — the hot path of the search.

At each search step, StateExpander takes the N currently-active paths and
produces N × B candidate next-states (one per combo).  It then applies the
hard constraints (energy ≥ 0, altitude in window) and returns a validity
mask so BeamSearch can discard impossible candidates before scoring.

How one expansion step works
-----------------------------
For each of the N active paths × B combos:
  1. Sample wind at the parent path's *current* position (before dz is applied).
  2. Ask the MovementModel where the engine takes us in 30 min (using z + dz
     as the starting altitude, so altitude change is accounted for in physics).
  3. Add wind displacement (wind_speed × 1800 s) to the x and y results.
  4. Apply the precomputed energy delta from LegEnumerator.
  5. Mark the candidate invalid if energy < 0 or altitude leaves the window.

Vectorisation
-------------
Instead of looping over N paths and B combos, we use np.repeat / np.tile to
create two index arrays (parent_indices, combo_indices) of length N×B that
implement the Cartesian product.  This lets us pass all N×B inputs to
next_pos_batch and get_wind_batch in one call, and then apply energy and
validity checks with NumPy array operations.

Index caching
-------------
parent_indices and combo_indices depend only on N and B.  B is fixed for the
entire search; N shrinks as paths die or arrive.  We cache these arrays keyed
on N — when N stays constant (the common case), the same arrays are reused
without reallocation.
"""

import warnings

import numpy as np

from .config import AgentConfig
from .interfaces import MovementModel, WindModel
from .leg_enumerator import LegEnumerator

# Each leg covers exactly 30 minutes = 1800 seconds.
# Wind displacement = wind_speed (m/s) × _LEG_SECONDS.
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
        """
        Prepare the expander for a single search run.

        start_z is used to compute the absolute altitude bounds:
          z_min = start_z - z_window
          z_max = start_z + z_window
        These bounds never change during the run.
        """
        self._movement = movement_model
        self._wind = wind_model
        self._enumerator = leg_enumerator

        # Altitude bounds are absolute (metres), computed once from start_z
        self._z_min = start_z - agent_config.z_window
        self._z_max = start_z + agent_config.z_window

        # Index cache: rebuilt only when beam size N changes
        self._cached_N = -1
        self._cached_parent_indices = None
        self._cached_combo_indices = None

        # Warn if the provided models use the slow scalar fallback.
        # At full scale (beam=10,000, 396 combos) the scalar loop is ~64 min/run.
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
        """
        Return (parent_indices, combo_indices) for a beam of size N.

        parent_indices[i] tells us which of the N beam states candidate i
        comes from.  combo_indices[i] tells us which of the B combos was
        applied.  Together they implement the N×B Cartesian product:

          parent_indices = [0,0,...,0,  1,1,...,1, ...,  N-1,...,N-1]
                           |___B___|  |___B___|         |___B___|

          combo_indices  = [0,1,...,B-1, 0,1,...,B-1, ..., 0,1,...,B-1]
                           |___B___|    |___B___|           |___B___|

        Cached because this allocation (two ~16 MB int32 arrays at N=10,000)
        would otherwise happen every step.
        """
        if N != self._cached_N:
            self._cached_parent_indices = np.repeat(np.arange(N, dtype=np.int32), B)
            self._cached_combo_indices = np.tile(np.arange(B, dtype=np.int32), N)
            self._cached_N = N
        return self._cached_parent_indices, self._cached_combo_indices

    def expand(
        self,
        positions: np.ndarray,  # float64[N, 3] — current (x, y, z) for each active path
        energies: np.ndarray,   # float64[N]    — current battery % for each active path
        step: int,              # 0-based step counter, passed to wind model
    ):
        """
        Expand the beam by one step.

        Returns five arrays of length N×B (before masking):
          new_positions  : float64[N*B, 3]  — candidate (x, y, z) after this leg
          new_energies   : float64[N*B]     — candidate energy after this leg (may be < 0)
          parent_indices : int32[N*B]       — index of parent path in input `positions`
          combo_indices  : int32[N*B]       — index of combo in enumerator.combos
          valid_mask     : bool[N*B]        — True = candidate passes hard constraints

        BeamSearch applies `valid_mask` immediately to discard invalid candidates,
        so the returned arrays should be indexed with `[valid_mask]` before scoring.
        """
        N = len(positions)
        B = self._enumerator.num_combos
        combos = self._enumerator.combos           # read-only float64[B, 3]
        energy_deltas = self._enumerator.energy_deltas  # read-only float64[B]

        # --- Wind: sample once per parent position, apply to all B children ---
        # Wind is sampled at the parent's current z (before altitude change).
        # The same wind displacement is added to all B candidates from that parent.
        wind_x, wind_y = self._wind.get_wind_batch(
            positions[:, 0], positions[:, 1], positions[:, 2], step
        )  # both shape [N]

        # --- Build Cartesian-product index arrays ---
        parent_indices, combo_indices = self._get_index_arrays(N, B)
        # parent_indices[n*B + b] = n,  combo_indices[n*B + b] = b

        # Replicate parent positions to align with the N×B candidate grid
        pos_rep = positions[parent_indices]   # float64[N*B, 3]

        # Altitude change from the combo (column 2 of combos array)
        dz = combos[combo_indices, 2]  # float64[N*B]

        # Direction and power as int32 (pre-cast in LegEnumerator to avoid per-step astype)
        directions = self._enumerator.directions_arr[combo_indices]  # int32[N*B]
        powers     = self._enumerator.powers_arr[combo_indices]      # int32[N*B]

        # --- Engine movement: z+dz is passed as the starting altitude ---
        # The movement model sees the altitude the agent intends to fly at,
        # so altitude-dependent physics (air density, glide ratio) are captured.
        nx, ny, nz = self._movement.next_pos_batch(
            pos_rep[:, 0], pos_rep[:, 1], pos_rep[:, 2] + dz,
            directions, powers,
        )  # all shape [N*B]

        # --- Add wind displacement (same wind for all B children of a parent) ---
        nx = nx + wind_x[parent_indices] * _LEG_SECONDS
        ny = ny + wind_y[parent_indices] * _LEG_SECONDS

        new_positions = np.stack([nx, ny, nz], axis=1)  # float64[N*B, 3]

        # --- Energy: parent energy + precomputed delta, capped at 100% ---
        # np.minimum caps at 100 (battery cannot overcharge) but does NOT clamp
        # below 0 — negative energies are detected by the validity mask below.
        new_energies = np.minimum(
            energies[parent_indices] + energy_deltas[combo_indices],
            100.0,
        )  # float64[N*B]

        # --- Hard constraint validity mask ---
        # Candidates that fail either check are discarded before scoring.
        # Energy < 0: the battery is dead — the agent crashes.
        # Altitude outside [z_min, z_max]: outside the allowed flight envelope.
        valid_mask = (
            (new_energies >= 0.0)
            & (new_positions[:, 2] >= self._z_min)
            & (new_positions[:, 2] <= self._z_max)
        )  # bool[N*B]

        return new_positions, new_energies, parent_indices, combo_indices, valid_mask
