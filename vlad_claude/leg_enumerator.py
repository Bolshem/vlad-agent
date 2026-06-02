"""
Precomputes the full set of candidate legs before the search starts.

A "leg" is one 30-minute flight segment defined by three choices:
  - direction  : compass heading (e.g. 30°, 60°, …, 360°)
  - power      : engine power level (0%, 10%, …, 100%)
  - dz         : altitude change (−step, 0, +step)

With default config this produces 12 × 11 × 3 = 396 combinations.
Each combination is called a "combo".  The combo array is the branching
factor of the beam search — every active path in the beam is expanded into
one candidate per combo at each step.

Energy precomputation
---------------------
calculate_energy(leg) is called exactly once per unique (direction, power)
pair (132 calls for default config), not once per combo (396).  The results
are cached and the dz dimension just reuses the same energy value, because
altitude change does not affect engine energy consumption in this model.

All arrays are marked read-only after construction to prevent the
StateExpander from accidentally mutating the shared combo table.
"""

import numpy as np

from .config import AgentConfig
from .interfaces import EnergyModel
from .models import Leg


class LegEnumerator:
    """
    Builds and stores the complete (direction, power, dz) combo array.

    Constructed once at the start of a search run.  All downstream components
    (StateExpander, BeamSearch) receive a reference to the same instance and
    read from it without copying.
    """

    def __init__(self, agent_config: AgentConfig, energy_model: EnergyModel, start_z: float):
        """
        Build the combo array and precompute energy deltas.

        agent_config : determines which directions, powers, and altitude steps to enumerate
        energy_model : queried once per unique (direction, power) pair
        start_z      : accepted for interface symmetry; not used here because
                       energy is position-independent by contract
        """
        powers = list(range(0, 101, agent_config.power_step))
        dzs = [
            -agent_config.altitude_step,  # descend
            0.0,                          # hold altitude
            agent_config.altitude_step,   # climb
        ]

        # --- Step 1: call energy model once per unique (direction, power) pair ---
        # This cache avoids 396 calls (one per combo) when only 132 unique legs exist.
        energy_cache: dict = {}
        for d in agent_config.directions:
            for p in powers:
                energy_cache[(d, p)] = energy_model.calculate_energy(Leg(direction=d, power=p))

        # --- Step 2: build the full 396-row combo list ---
        # Order: direction (outer) → power (middle) → dz (inner).
        # This ordering means all combos for a given direction are contiguous,
        # which is convenient when debugging but not required by the algorithm.
        combos = []
        energy_deltas = []
        for d in agent_config.directions:
            for p in powers:
                for dz in dzs:
                    combos.append((float(d), float(p), float(dz)))
                    energy_deltas.append(energy_cache[(d, p)])  # reuse cached value

        # --- Step 3: convert to NumPy and lock as read-only ---
        # float64 for the main combo array (direction, power, dz are all stored
        # as floats so the array is uniform and numpy indexing is fast).
        self._combos = np.array(combos, dtype=np.float64)
        self._combos.flags.writeable = False

        self._energy_deltas = np.array(energy_deltas, dtype=np.float64)
        self._energy_deltas.flags.writeable = False

        # int32 versions of direction and power columns.
        # StateExpander passes these directly to MovementModel.next_pos_batch
        # which expects integer angles and powers.  Storing them as int32 here
        # avoids a per-step .astype(int) call on a ~4M-element array.
        self._directions_arr = self._combos[:, 0].astype(np.int32)
        self._directions_arr.flags.writeable = False
        self._powers_arr = self._combos[:, 1].astype(np.int32)
        self._powers_arr.flags.writeable = False

    # ------------------------------------------------------------------
    # Read-only accessors
    # ------------------------------------------------------------------

    @property
    def directions_arr(self) -> np.ndarray:
        """int32[B]: compass heading for each combo."""
        return self._directions_arr

    @property
    def powers_arr(self) -> np.ndarray:
        """int32[B]: engine power (0–100) for each combo."""
        return self._powers_arr

    @property
    def combos(self) -> np.ndarray:
        """float64[B, 3]: each row is (direction, power, dz) for one combo."""
        return self._combos

    @property
    def energy_deltas(self) -> np.ndarray:
        """float64[B]: energy delta (%) for each combo, precomputed at construction."""
        return self._energy_deltas

    @property
    def num_combos(self) -> int:
        """Total number of combos B = len(directions) × len(powers) × 3."""
        return len(self._combos)
