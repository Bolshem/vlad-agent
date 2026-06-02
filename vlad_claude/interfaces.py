import math
from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np

from .models import Leg


class MovementModel(ABC):
    @abstractmethod
    def next_pos(
        self, x: float, y: float, z: float, angle: int, power: int
    ) -> Tuple[float, float, float]:
        """Engine-only movement over 30 min. No wind. Returns (x', y', z')."""

    def next_pos_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        zs: np.ndarray,
        angles: np.ndarray,
        powers: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batch version — default loops over scalar next_pos."""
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
    @abstractmethod
    def get_wind(
        self, x: float, y: float, z: float, t: int
    ) -> Tuple[float, float]:
        """Wind (m/s) at start position and step t. Returns (wind_x, wind_y)."""

    def get_wind_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        zs: np.ndarray,
        t: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch version — default loops over scalar get_wind."""
        results = [
            self.get_wind(float(x), float(y), float(z), t)
            for x, y, z in zip(xs, ys, zs)
        ]
        return (
            np.array([r[0] for r in results], dtype=np.float64),
            np.array([r[1] for r in results], dtype=np.float64),
        )


class EnergyModel(ABC):
    @abstractmethod
    def calculate_energy(self, leg: Leg) -> float:
        """Energy delta (%) for a leg. Pure function — no position dependency."""
