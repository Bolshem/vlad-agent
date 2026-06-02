"""
Ready-to-use default implementations of the three model interfaces.

These are intentionally simple — good enough to run experiments and verify
the navigator works, but not physically realistic.  Replace them with your
own models backed by real physics, wind databases, and battery profiles for
production use.

Models provided
---------------
SimpleMovementModel  — moves at power% × max_speed m/s in compass direction
ZeroWind             — no wind anywhere at any time
ConstantWindModel    — uniform wind vector everywhere at all times
ConstantEnergyModel  — fixed energy delta per leg regardless of direction/power
PowerEnergyModel     — energy drain proportional to power (higher thrust = more drain)
"""

import math
from typing import Tuple

import numpy as np

from .interfaces import EnergyModel, MovementModel, WindModel
from .models import Leg

# Duration of one leg in seconds (30 minutes)
_LEG_SECONDS = 1800.0


# ---------------------------------------------------------------------------
# Movement models
# ---------------------------------------------------------------------------

class SimpleMovementModel(MovementModel):
    """
    Moves the agent in a straight line at a speed proportional to engine power.

    speed = (power / 100) × max_speed_ms   (m/s)
    distance = speed × 1800 s

    Direction follows compass convention:
      angle=0   → north (+y)
      angle=90  → east  (+x)
      angle=180 → south (−y)
      angle=270 → west  (−x)

    Altitude is unchanged (z_out = z_in).  The movement model does not apply
    the altitude delta — that comes from the combo's dz value in LegEnumerator
    and is passed to this model as part of the starting z.

    max_speed_ms : top speed at 100% power, in m/s.
                   Default 50 m/s ≈ 180 km/h — reasonable for a large drone.
    """

    def __init__(self, max_speed_ms: float = 50.0):
        self._max_speed = max_speed_ms

    def next_pos(
        self, x: float, y: float, z: float, angle: int, power: int
    ) -> Tuple[float, float, float]:
        speed = (power / 100.0) * self._max_speed   # m/s
        dist = speed * _LEG_SECONDS                  # metres travelled

        # Compass → cartesian: sin for x (east/west), cos for y (north/south)
        rad = math.radians(angle)
        dx = dist * math.sin(rad)
        dy = dist * math.cos(rad)

        return x + dx, y + dy, z  # z is unchanged (altitude handled via dz combo)

    def next_pos_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        zs: np.ndarray,
        angles: np.ndarray,
        powers: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorised version — processes all N×B candidates in one NumPy call."""
        speeds = (powers.astype(np.float64) / 100.0) * self._max_speed  # [N*B]
        dists = speeds * _LEG_SECONDS

        rads = np.radians(angles.astype(np.float64))
        dxs = dists * np.sin(rads)
        dys = dists * np.cos(rads)

        return xs + dxs, ys + dys, zs.copy()


# ---------------------------------------------------------------------------
# Wind models
# ---------------------------------------------------------------------------

class ZeroWind(WindModel):
    """
    No wind anywhere.  Useful for testing and for scenarios where wind is
    negligible or not yet modelled.
    """

    def get_wind(self, x: float, y: float, z: float, t: int) -> Tuple[float, float]:
        return 0.0, 0.0

    def get_wind_batch(
        self, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, t: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorised: return zero-filled arrays of the same length as input."""
        n = len(xs)
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)


class ConstantWindModel(WindModel):
    """
    Uniform, time-invariant wind field — same wind everywhere at all times.

    Useful for testing directional bias (e.g. strong headwind on one axis)
    or as a simple stand-in before connecting a real weather database.

    wind_x : eastward wind component in m/s (positive = blows east)
    wind_y : northward wind component in m/s (positive = blows north)
    """

    def __init__(self, wind_x: float = 0.0, wind_y: float = 0.0):
        self._wx = wind_x
        self._wy = wind_y

    def get_wind(self, x: float, y: float, z: float, t: int) -> Tuple[float, float]:
        return self._wx, self._wy

    def get_wind_batch(
        self, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, t: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorised: broadcast constant wind to all N positions."""
        n = len(xs)
        return (
            np.full(n, self._wx, dtype=np.float64),
            np.full(n, self._wy, dtype=np.float64),
        )


# ---------------------------------------------------------------------------
# Energy models
# ---------------------------------------------------------------------------

class ConstantEnergyModel(EnergyModel):
    """
    The same energy delta is applied on every leg, regardless of direction or power.

    Negative delta = energy consumed (engine uses battery).
    Positive delta = energy gained (e.g. solar panel recharging in daylight).

    delta_per_leg : energy change per 30-minute leg as % of full battery.
                    Default −5.0 means the agent loses 5% battery per leg,
                    giving 20 legs (10 hours) of flight time from a full battery.
    """

    def __init__(self, delta_per_leg: float = -5.0):
        self._delta = delta_per_leg

    def calculate_energy(self, leg: Leg) -> float:
        return self._delta


class PowerEnergyModel(EnergyModel):
    """
    Energy drain scales linearly with engine power.

    At 0% power: no drain (engine off; could still lose energy to other systems).
    At 100% power: max_drain_per_leg % of battery consumed.

    This is more physically realistic than ConstantEnergyModel — flying faster
    (higher power) costs more energy per leg.

    max_drain_per_leg : energy consumed at 100% power, as % of full battery.
                        Default 10.0 → full-power flight gives 10 legs (5 h).
    idle_drain        : energy consumed even at 0% power (avionics, sensors, etc.)
                        Default 0.5 → 0.5% per leg at idle.
    """

    def __init__(self, max_drain_per_leg: float = 10.0, idle_drain: float = 0.5):
        self._max_drain = max_drain_per_leg
        self._idle = idle_drain

    def calculate_energy(self, leg: Leg) -> float:
        # Linear interpolation: idle at power=0, max_drain at power=100
        fraction = leg.power / 100.0
        return -(self._idle + fraction * (self._max_drain - self._idle))
