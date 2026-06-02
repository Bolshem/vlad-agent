import math
import pytest
from vlad_claude.interfaces import MovementModel, WindModel, EnergyModel
from vlad_claude.models import Leg


class HeadingMovementModel(MovementModel):
    """
    Moves in compass direction `angle` at `power` m/s for 1800 s.
    angle=90 → east (+x), angle=0/360 → north (+y).
    """
    def next_pos(self, x, y, z, angle, power):
        dist = float(power) * 1800.0
        rad = math.radians(angle)
        return x + dist * math.sin(rad), y + dist * math.cos(rad), z


class ZeroWindModel(WindModel):
    def get_wind(self, x, y, z, t):
        return 0.0, 0.0


class ConstantWindModel(WindModel):
    def __init__(self, wx: float, wy: float):
        self._wx = wx
        self._wy = wy

    def get_wind(self, x, y, z, t):
        return self._wx, self._wy


class FixedEnergyModel(EnergyModel):
    def __init__(self, delta: float = -5.0):
        self._delta = delta

    def calculate_energy(self, leg: Leg) -> float:
        return self._delta


@pytest.fixture
def heading_movement():
    return HeadingMovementModel()


@pytest.fixture
def zero_wind():
    return ZeroWindModel()


@pytest.fixture
def fixed_energy():
    return FixedEnergyModel()
