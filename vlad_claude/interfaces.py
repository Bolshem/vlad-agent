"""
Abstract base classes for the three external "black-box" models.

These three classes define the contracts that the navigator expects from the
outside world.  The user must provide concrete implementations before calling
navigate().  See vlad_claude/defaults.py for simple reference implementations.

Why abstract classes instead of plain callables?
  - The batch variants (next_pos_batch / get_wind_batch) share a default
    implementation that loops over the scalar version.  Inheriting from the
    ABC gets the fallback for free; overriding it drops in a native NumPy
    implementation with no other changes.

Performance note:
  At production scale (beam_width=10,000, 396 combos per step, 1440 steps)
  the expander calls next_pos_batch with ~4 million candidates per step.
  The default scalar loop will take ~2–4 s/step.  Override next_pos_batch
  with a vectorised implementation for acceptable wall-clock time.
"""

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np

from .models import Leg


class MovementModel(ABC):
    """
    Describes how the agent moves under engine power alone, ignoring wind.

    The navigator separates engine movement from wind drift so that wind can
    be sampled once per parent position (before branching) and added as a
    displacement vector to every candidate position derived from that parent.

    Coordinates are in metres; altitude z is absolute.
    The 30-minute leg duration is baked into the model — next_pos returns
    where the agent will be after exactly 30 minutes at the given power and
    heading, starting from (x, y, z).
    """

    @abstractmethod
    def next_pos(
        self, x: float, y: float, z: float, angle: int, power: int
    ) -> Tuple[float, float, float]:
        """
        Compute the agent's position after one 30-minute leg.

        x, y, z : starting position in metres
        angle   : compass heading in degrees (0/360=North, 90=East)
        power   : engine power 0–100 %

        Returns (x', y', z') — position after the leg, in metres.
        Wind is NOT included here; it is added by StateExpander separately.
        """

    def next_pos_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        zs: np.ndarray,
        angles: np.ndarray,
        powers: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Batch version of next_pos — called with all N×B candidates at once.

        Default implementation: loop over the scalar next_pos.
        Override this method with a vectorised NumPy implementation for
        production use; the interface is otherwise identical.

        All arrays have the same length M = N × B.
        Returns three arrays (xs', ys', zs'), each shape [M].
        """
        results = [
            self.next_pos(float(x), float(y), float(z), int(a), int(p))
            for x, y, z, a, p in zip(xs, ys, zs, angles, powers)
        ]
        return (
            np.array([r[0] for r in results], dtype=np.float64),
            np.array([r[1] for r in results], dtype=np.float64),
            np.array([r[2] for r in results], dtype=np.float64),
        )


class WindModel(ABC):
    """
    Returns horizontal wind at a given position and time step.

    Wind is sampled at the *starting* position of each leg, before any
    altitude change is applied.  The returned (wind_x, wind_y) in m/s is
    multiplied by 1800 seconds (30 minutes) to get the wind displacement
    that is added to the engine-computed end position.

    Note: wind has no vertical component — only x and y are returned.
    The step counter `t` is a 0-based integer counting 30-minute intervals
    from the start of the search.  Use it to look up a time-varying wind
    field (e.g., a weather forecast database).
    """

    @abstractmethod
    def get_wind(
        self, x: float, y: float, z: float, t: int
    ) -> Tuple[float, float]:
        """
        Return wind speed components at position (x, y, z) at step t.

        x, y, z : position in metres
        t       : step counter (0 = start of search, each step = 30 minutes)

        Returns (wind_x, wind_y) in m/s.
        """

    def get_wind_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        zs: np.ndarray,
        t: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Batch version — called with all N active beam positions at once.

        Default implementation: loop over scalar get_wind.
        Override with a vectorised database lookup for production performance.

        Returns (wind_xs, wind_ys), each shape [N].
        """
        results = [
            self.get_wind(float(x), float(y), float(z), t)
            for x, y, z in zip(xs, ys, zs)
        ]
        return (
            np.array([r[0] for r in results], dtype=np.float64),
            np.array([r[1] for r in results], dtype=np.float64),
        )


class EnergyModel(ABC):
    """
    Returns the energy change (in % of full battery) for a given leg.

    Energy can be positive (e.g., solar charging at low power / high altitude)
    or negative (motor consumption).  The battery is capped at 100 % and a
    path is terminated if energy drops below 0 %.

    This function is called only 132 times at startup (once per unique
    (direction, power) pair) and the results are cached.  It is therefore
    perfectly fine for it to be slow — it will not be called during the search.
    """

    @abstractmethod
    def calculate_energy(self, leg: Leg) -> float:
        """
        Return the energy delta (%) consumed/produced by this leg.

        Negative value = energy consumed (typical motor use).
        Positive value = energy gained (e.g. solar, gliding).

        leg.direction and leg.power are the only inputs — the model must
        not depend on position, altitude, or time, because the same delta
        is reused for this leg regardless of where the agent currently is.
        """
