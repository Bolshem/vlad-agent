import numpy as np

from .config import AgentConfig
from .interfaces import EnergyModel
from .models import Leg


class LegEnumerator:
    def __init__(self, agent_config: AgentConfig, energy_model: EnergyModel, start_z: float):
        powers = list(range(0, 101, agent_config.power_step))
        dzs = [
            -agent_config.altitude_step,
            0.0,
            agent_config.altitude_step,
        ]

        energy_cache: dict = {}
        for d in agent_config.directions:
            for p in powers:
                energy_cache[(d, p)] = energy_model.calculate_energy(Leg(direction=d, power=p))

        combos = []
        energy_deltas = []
        for d in agent_config.directions:
            for p in powers:
                for dz in dzs:
                    combos.append((float(d), float(p), float(dz)))
                    energy_deltas.append(energy_cache[(d, p)])

        self._combos = np.array(combos, dtype=np.float64)
        self._combos.flags.writeable = False
        self._energy_deltas = np.array(energy_deltas, dtype=np.float64)
        self._energy_deltas.flags.writeable = False
        self._directions_arr = self._combos[:, 0].astype(np.int32)
        self._directions_arr.flags.writeable = False
        self._powers_arr = self._combos[:, 1].astype(np.int32)
        self._powers_arr.flags.writeable = False

    @property
    def directions_arr(self) -> np.ndarray:
        """Shape [B]: direction for each combo as int32."""
        return self._directions_arr

    @property
    def powers_arr(self) -> np.ndarray:
        """Shape [B]: power for each combo as int32."""
        return self._powers_arr

    @property
    def combos(self) -> np.ndarray:
        """Shape [B, 3]: (direction, power, dz)."""
        return self._combos

    @property
    def energy_deltas(self) -> np.ndarray:
        """Shape [B]: precomputed energy delta per combo."""
        return self._energy_deltas

    @property
    def num_combos(self) -> int:
        return len(self._combos)
