# Flying Agent Navigator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a beam-search navigator that finds the top-N paths for a flying agent travelling from point A to point B in 30-minute legs, respecting energy and altitude constraints.

**Architecture:** NumPy-vectorised beam search with parent-pointer path reconstruction. At each step all N active paths are expanded across all leg combinations (direction × power × altitude delta); hard constraints prune invalid candidates before scoring; np.argpartition keeps the top-N survivors; parent-pointer tables enable O(steps) path reconstruction at the end.

**Tech Stack:** Python 3.11, NumPy ≥ 1.26, pytest ≥ 7.4

---

## File Structure

```
vlad_claude/
  __init__.py
  config.py               # AgentConfig, SearchConfig, ScoreFn, make_default_score_fn
  models.py               # Leg, PathResult
  interfaces.py           # Abstract base classes: MovementModel, WindModel, EnergyModel
  leg_enumerator.py       # LegEnumerator — builds combo array, precomputes energy deltas
  state_expander.py       # StateExpander — vectorised expansion of one beam step
  path_reconstruction.py  # reconstruct_arrived(), reconstruct_survivor()
  beam_search.py          # BeamSearch — main loop + parent-pointer tables
  navigator.py            # navigate() — top-level entry point

tests/
  __init__.py
  conftest.py             # Stub MovementModel, WindModel, EnergyModel for all tests
  test_models.py
  test_config.py
  test_leg_enumerator.py
  test_state_expander.py
  test_path_reconstruction.py
  test_beam_search.py
  test_navigator.py

pyproject.toml
```

---

## Task 1: Project Bootstrap

**Files:**
- Create: `pyproject.toml`
- Create: `vlad_claude/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Write pyproject.toml**

```toml
[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[project]
name = "vlad-claude"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["numpy>=1.26"]

[project.optional-dependencies]
dev = ["pytest>=7.4"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Create package and test directories**

```bash
mkdir vlad_claude tests
echo "" > vlad_claude/__init__.py
echo "" > tests/__init__.py
```

- [ ] **Step 3: Install dependencies**

Run: `.venv\Scripts\pip install -e ".[dev]"`
Expected: `Successfully installed vlad-claude-0.1.0`

- [ ] **Step 4: Verify pytest is discoverable**

Run: `.venv\Scripts\pytest --collect-only`
Expected: `no tests ran` (zero errors)

- [ ] **Step 5: Commit**

```bash
git init
git add pyproject.toml vlad_claude/__init__.py tests/__init__.py
git commit -m "chore: bootstrap project structure"
```

---

## Task 2: Models

**Files:**
- Create: `vlad_claude/models.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_models.py`:
```python
from vlad_claude.models import Leg, PathResult

def test_leg_is_immutable():
    leg = Leg(direction=90, power=50)
    try:
        leg.direction = 180
        assert False, "should have raised"
    except Exception:
        pass

def test_leg_equality():
    assert Leg(90, 50) == Leg(90, 50)
    assert Leg(90, 50) != Leg(90, 60)

def test_leg_hashable():
    s = {Leg(90, 50), Leg(90, 50), Leg(180, 50)}
    assert len(s) == 2

def test_path_result_construction():
    pr = PathResult(
        legs=[Leg(90, 50)],
        positions=[(100.0, 0.0, 0.0)],
        energies=[95.0],
        leg_scores=[0.8],
        cumulative_score=0.8,
        arrived=True,
        steps=1,
    )
    assert pr.arrived is True
    assert pr.steps == 1
    assert pr.legs[0] == Leg(90, 50)
```

- [ ] **Step 2: Run to confirm failure**

Run: `.venv\Scripts\pytest tests/test_models.py -v`
Expected: `ERROR` — `ModuleNotFoundError: No module named 'vlad_claude.models'`

- [ ] **Step 3: Implement models.py**

`vlad_claude/models.py`:
```python
from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Leg:
    direction: int
    power: int


@dataclass
class PathResult:
    legs: List[Leg]
    positions: List[Tuple[float, float, float]]
    energies: List[float]
    leg_scores: List[float]
    cumulative_score: float
    arrived: bool
    steps: int
```

- [ ] **Step 4: Run tests**

Run: `.venv\Scripts\pytest tests/test_models.py -v`
Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add vlad_claude/models.py tests/test_models.py
git commit -m "feat: add Leg and PathResult models"
```

---

## Task 3: Configuration

**Files:**
- Create: `vlad_claude/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_config.py`:
```python
import math
from vlad_claude.config import AgentConfig, SearchConfig, make_default_score_fn

def test_agent_config_defaults():
    cfg = AgentConfig()
    assert cfg.directions == [30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360]
    assert cfg.power_step == 10
    assert cfg.altitude_step == 100.0
    assert cfg.z_window == 1000.0
    assert cfg.initial_energy == 100.0
    assert cfg.max_steps == 1440
    assert cfg.arrival_distance_km == 5.0

def test_search_config_default():
    cfg = SearchConfig()
    assert cfg.beam_width == 100

def test_default_score_fn_at_target():
    start = (0.0, 0.0, 0.0)
    target = (1000.0, 0.0, 0.0)
    fn = make_default_score_fn(start, target)
    score = fn(target, 100.0, target)
    assert score == pytest.approx(1.0)  # dist_score=1, energy_score=1

def test_default_score_fn_closer_is_better():
    start = (0.0, 0.0, 0.0)
    target = (1000.0, 0.0, 0.0)
    fn = make_default_score_fn(start, target)
    score_near = fn((900.0, 0.0, 0.0), 100.0, target)
    score_far  = fn((100.0, 0.0, 0.0), 100.0, target)
    assert score_near > score_far

def test_default_score_fn_more_energy_is_better():
    start = (0.0, 0.0, 0.0)
    target = (1000.0, 0.0, 0.0)
    fn = make_default_score_fn(start, target)
    score_high = fn((500.0, 0.0, 0.0), 90.0, target)
    score_low  = fn((500.0, 0.0, 0.0), 10.0, target)
    assert score_high > score_low

def test_default_score_clamped_to_zero_when_further_than_start():
    start = (0.0, 0.0, 0.0)
    target = (1000.0, 0.0, 0.0)
    fn = make_default_score_fn(start, target)
    # Position farther than start from target
    score = fn((-500.0, 0.0, 0.0), 50.0, target)
    # dist_score = max(0, 1 - 1500/1000) = 0; energy_score = 0.5
    assert score == pytest.approx(0.3 * 0.5)

import pytest
```

- [ ] **Step 2: Run to confirm failure**

Run: `.venv\Scripts\pytest tests/test_config.py -v`
Expected: `ERROR` — `ModuleNotFoundError: No module named 'vlad_claude.config'`

- [ ] **Step 3: Implement config.py**

`vlad_claude/config.py`:
```python
import math
from dataclasses import dataclass, field
from typing import Callable, List, Tuple

ScoreFn = Callable[[Tuple, float, Tuple], float]


@dataclass
class AgentConfig:
    directions: List[int] = field(
        default_factory=lambda: [30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360]
    )
    power_step: int = 10
    altitude_step: float = 100.0
    z_window: float = 1000.0
    initial_energy: float = 100.0
    max_steps: int = 1440
    arrival_distance_km: float = 5.0


@dataclass
class SearchConfig:
    beam_width: int = 100


def make_default_score_fn(start: tuple, target: tuple) -> ScoreFn:
    initial_distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(start, target)))
    if initial_distance == 0.0:
        initial_distance = 1.0

    def score_fn(new_pos: tuple, energy: float, target: tuple) -> float:
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(new_pos, target)))
        dist_score = max(0.0, 1.0 - dist / initial_distance)
        energy_score = energy / 100.0
        return 0.7 * dist_score + 0.3 * energy_score

    return score_fn
```

- [ ] **Step 4: Run tests**

Run: `.venv\Scripts\pytest tests/test_config.py -v`
Expected: `5 passed`

- [ ] **Step 5: Commit**

```bash
git add vlad_claude/config.py tests/test_config.py
git commit -m "feat: add configuration dataclasses and default score function"
```

---

## Task 4: Interfaces and Test Stubs

**Files:**
- Create: `vlad_claude/interfaces.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Write interfaces.py**

`vlad_claude/interfaces.py`:
```python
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
```

- [ ] **Step 2: Write tests/conftest.py with stub implementations**

`tests/conftest.py`:
```python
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
```

- [ ] **Step 3: Write a smoke test for the stubs**

Add to `tests/test_models.py` (append):
```python
from tests.conftest import HeadingMovementModel, ZeroWindModel, FixedEnergyModel

def test_heading_movement_stub_east():
    m = HeadingMovementModel()
    x, y, z = m.next_pos(0.0, 0.0, 0.0, 90, 50)
    # power=50 → dist=50*1800=90000 m east, zero north
    import math
    assert abs(x - 90000.0) < 1.0
    assert abs(y) < 1.0
    assert z == 0.0

def test_zero_wind_stub():
    w = ZeroWindModel()
    assert w.get_wind(0, 0, 0, 0) == (0.0, 0.0)

def test_fixed_energy_stub():
    e = FixedEnergyModel(delta=-10.0)
    from vlad_claude.models import Leg
    assert e.calculate_energy(Leg(90, 50)) == -10.0
```

- [ ] **Step 4: Run all tests so far**

Run: `.venv\Scripts\pytest tests/test_models.py tests/test_config.py -v`
Expected: `7 passed`

- [ ] **Step 5: Commit**

```bash
git add vlad_claude/interfaces.py tests/conftest.py tests/test_models.py
git commit -m "feat: add abstract interfaces and test stubs"
```

---

## Task 5: LegEnumerator

**Files:**
- Create: `vlad_claude/leg_enumerator.py`
- Create: `tests/test_leg_enumerator.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_leg_enumerator.py`:
```python
import numpy as np
import pytest
from vlad_claude.config import AgentConfig
from vlad_claude.leg_enumerator import LegEnumerator
from vlad_claude.models import Leg
from tests.conftest import FixedEnergyModel


@pytest.fixture
def default_enumerator():
    cfg = AgentConfig()
    energy = FixedEnergyModel(delta=-5.0)
    return LegEnumerator(cfg, energy, start_z=0.0)


def test_combo_count(default_enumerator):
    # 12 directions × 11 powers × 3 dzs = 396
    assert default_enumerator.num_combos == 396


def test_combos_dtype(default_enumerator):
    assert default_enumerator.combos.dtype == np.float64


def test_combos_shape(default_enumerator):
    assert default_enumerator.combos.shape == (396, 3)


def test_all_directions_present(default_enumerator):
    dirs = set(default_enumerator.combos[:, 0].astype(int))
    assert dirs == {30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360}


def test_all_powers_present(default_enumerator):
    powers = set(default_enumerator.combos[:, 1].astype(int))
    assert powers == {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100}


def test_all_dzs_present(default_enumerator):
    dzs = set(default_enumerator.combos[:, 2])
    assert dzs == {-100.0, 0.0, 100.0}


def test_energy_deltas_shape(default_enumerator):
    assert default_enumerator.energy_deltas.shape == (396,)


def test_energy_deltas_value(default_enumerator):
    # All -5.0 because FixedEnergyModel returns -5 for every leg
    assert np.all(default_enumerator.energy_deltas == -5.0)


def test_energy_called_once_per_unique_leg():
    call_count = {"n": 0}
    class CountingEnergyModel(FixedEnergyModel):
        def calculate_energy(self, leg: Leg) -> float:
            call_count["n"] += 1
            return -1.0
    cfg = AgentConfig()
    LegEnumerator(cfg, CountingEnergyModel(), start_z=0.0)
    # 12 directions × 11 powers = 132 unique legs
    assert call_count["n"] == 132
```

- [ ] **Step 2: Run to confirm failure**

Run: `.venv\Scripts\pytest tests/test_leg_enumerator.py -v`
Expected: `ERROR` — `ModuleNotFoundError: No module named 'vlad_claude.leg_enumerator'`

- [ ] **Step 3: Implement leg_enumerator.py**

`vlad_claude/leg_enumerator.py`:
```python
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
        self._energy_deltas = np.array(energy_deltas, dtype=np.float64)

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
```

- [ ] **Step 4: Run tests**

Run: `.venv\Scripts\pytest tests/test_leg_enumerator.py -v`
Expected: `9 passed`

- [ ] **Step 5: Commit**

```bash
git add vlad_claude/leg_enumerator.py tests/test_leg_enumerator.py
git commit -m "feat: add LegEnumerator with precomputed energy deltas"
```

---

## Task 6: StateExpander

**Files:**
- Create: `vlad_claude/state_expander.py`
- Create: `tests/test_state_expander.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_state_expander.py`:
```python
import math
import numpy as np
import pytest
from vlad_claude.config import AgentConfig
from vlad_claude.leg_enumerator import LegEnumerator
from vlad_claude.state_expander import StateExpander
from tests.conftest import (
    HeadingMovementModel, ZeroWindModel, ConstantWindModel, FixedEnergyModel
)

_LEG_SECONDS = 1800.0


@pytest.fixture
def cfg():
    # Minimal config: 1 direction, 1 power → 3 combos (3 dzs)
    cfg = AgentConfig(
        directions=[90],          # east only
        power_step=100,           # only 0 and 100
        altitude_step=100.0,
        z_window=1000.0,
        initial_energy=100.0,
    )
    return cfg


def make_expander(cfg, wind_model=None, energy_delta=-5.0):
    energy = FixedEnergyModel(delta=energy_delta)
    enum = LegEnumerator(cfg, energy, start_z=0.0)
    movement = HeadingMovementModel()
    wind = wind_model or ZeroWindModel()
    return StateExpander(cfg, movement, wind, enum, start_z=0.0), enum


def test_output_shape_with_single_state(cfg):
    expander, enum = make_expander(cfg)
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([100.0])
    new_pos, new_energy, parent_idx, combo_idx, valid = expander.expand(positions, energies, 0)
    # 1 state × enum.num_combos candidates
    assert len(new_pos) == enum.num_combos
    assert len(new_energy) == enum.num_combos
    assert len(parent_idx) == enum.num_combos
    assert len(combo_idx) == enum.num_combos
    assert len(valid) == enum.num_combos


def test_parent_indices_correct(cfg):
    expander, enum = make_expander(cfg)
    positions = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    energies = np.array([100.0, 100.0])
    _, _, parent_idx, _, _ = expander.expand(positions, energies, 0)
    B = enum.num_combos
    # First B parents are 0, next B parents are 1
    assert list(parent_idx[:B]) == [0] * B
    assert list(parent_idx[B:2*B]) == [1] * B


def test_east_movement_with_zero_wind(cfg):
    expander, enum = make_expander(cfg)
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([100.0])
    new_pos, _, _, combo_idx, _ = expander.expand(positions, energies, 0)
    # power=100, angle=90 (east): dist = 100 * 1800 = 180000 m east
    power_100_combos = np.where(enum.combos[combo_idx, 1] == 100.0)[0]
    for i in power_100_combos:
        assert abs(new_pos[i, 0] - 180000.0) < 1.0  # x shifted east
        assert abs(new_pos[i, 1]) < 1.0               # y unchanged


def test_wind_adds_to_position():
    full_cfg = AgentConfig(directions=[90], power_step=100)
    wind = ConstantWindModel(wx=10.0, wy=0.0)  # 10 m/s east wind
    energy = FixedEnergyModel(delta=-5.0)
    enum = LegEnumerator(full_cfg, energy, start_z=0.0)
    expander = StateExpander(full_cfg, HeadingMovementModel(), wind, enum, start_z=0.0)
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([100.0])
    new_pos, _, _, combo_idx, _ = expander.expand(positions, energies, 0)
    power_100 = np.where(enum.combos[combo_idx, 1] == 100.0)[0][0]
    # engine: 180000 east + wind: 10*1800=18000 east = 198000
    assert abs(new_pos[power_100, 0] - 198000.0) < 1.0


def test_energy_decreases_by_delta(cfg):
    expander, enum = make_expander(cfg, energy_delta=-5.0)
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([100.0])
    _, new_energy, _, _, _ = expander.expand(positions, energies, 0)
    assert np.all(np.isclose(new_energy, 95.0))


def test_energy_capped_at_100(cfg):
    expander, enum = make_expander(cfg, energy_delta=+50.0)  # recharges
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([80.0])
    _, new_energy, _, _, _ = expander.expand(positions, energies, 0)
    assert np.all(new_energy <= 100.0)


def test_low_energy_candidates_marked_invalid(cfg):
    expander, enum = make_expander(cfg, energy_delta=-5.0)
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([3.0])  # 3 - 5 = -2 → invalid
    _, _, _, _, valid = expander.expand(positions, energies, 0)
    assert not np.any(valid)


def test_altitude_out_of_window_marked_invalid():
    cfg = AgentConfig(directions=[90], power_step=100, altitude_step=100.0, z_window=50.0)
    energy = FixedEnergyModel(delta=0.0)
    enum = LegEnumerator(cfg, energy, start_z=0.0)
    expander = StateExpander(cfg, HeadingMovementModel(), ZeroWindModel(), enum, start_z=0.0)
    positions = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([100.0])
    new_pos, _, _, combo_idx, valid = expander.expand(positions, energies, 0)
    # dz=+100 → z=100 > z_max=50 → invalid
    for i in range(len(combo_idx)):
        dz = enum.combos[combo_idx[i], 2]
        if dz == 100.0:
            assert not valid[i]
        elif dz == -100.0:
            assert not valid[i]
        else:  # dz=0 → z=0, within [-50, 50]
            assert valid[i]
```

- [ ] **Step 2: Run to confirm failure**

Run: `.venv\Scripts\pytest tests/test_state_expander.py -v`
Expected: `ERROR` — `ModuleNotFoundError: No module named 'vlad_claude.state_expander'`

- [ ] **Step 3: Implement state_expander.py**

`vlad_claude/state_expander.py`:
```python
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

        parent_indices = np.repeat(np.arange(N, dtype=np.int32), B)
        combo_indices  = np.tile(np.arange(B, dtype=np.int32), N)

        pos_rep = positions[parent_indices]      # [N*B, 3]
        dz = combos[combo_indices, 2]            # [N*B]
        directions = combos[combo_indices, 0].astype(int)
        powers     = combos[combo_indices, 1].astype(int)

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
```

- [ ] **Step 4: Run tests**

Run: `.venv\Scripts\pytest tests/test_state_expander.py -v`
Expected: `9 passed`

- [ ] **Step 5: Commit**

```bash
git add vlad_claude/state_expander.py tests/test_state_expander.py
git commit -m "feat: add StateExpander with vectorised beam expansion"
```

---

## Task 7: PathReconstruction

**Files:**
- Create: `vlad_claude/path_reconstruction.py`
- Create: `tests/test_path_reconstruction.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_path_reconstruction.py`:
```python
import numpy as np
import pytest
from vlad_claude.models import Leg, PathResult
from vlad_claude.path_reconstruction import reconstruct_arrived, reconstruct_survivor


def _make_tables(steps=2):
    """
    Two-step beam of 1 path each:
      Step 0: pos=(100,0,0), energy=95, leg=(90,50), score=0.7
      Step 1: pos=(200,0,0), energy=90, leg=(90,50), score=0.8
    parent_table[0][0] = 0  (irrelevant, initial beam)
    parent_table[1][0] = 0  (state 0 in step 0 → state 0 in step 1)
    """
    pos_table    = [np.array([[100.0, 0.0, 0.0]]), np.array([[200.0, 0.0, 0.0]])]
    energy_table = [np.array([95.0]),               np.array([90.0])]
    leg_table    = [np.array([[90, 50]]),            np.array([[90, 50]])]
    score_table  = [np.array([0.7]),                 np.array([0.8])]
    parent_table = [np.array([0], dtype=np.int32),   np.array([0], dtype=np.int32)]
    return pos_table, energy_table, leg_table, score_table, parent_table


def test_reconstruct_survivor_two_steps():
    tables = _make_tables()
    result = reconstruct_survivor(
        final_step=1, final_idx=0, cum_score=1.5, *tables
    )
    assert isinstance(result, PathResult)
    assert result.steps == 2
    assert result.arrived is False
    assert result.cumulative_score == pytest.approx(1.5)
    assert result.legs == [Leg(90, 50), Leg(90, 50)]
    assert result.positions[0] == pytest.approx((100.0, 0.0, 0.0))
    assert result.positions[1] == pytest.approx((200.0, 0.0, 0.0))
    assert result.energies == pytest.approx([95.0, 90.0])
    assert result.leg_scores == pytest.approx([0.7, 0.8])


def test_reconstruct_survivor_single_step():
    tables = _make_tables()
    pos_table, energy_table, leg_table, score_table, parent_table = tables
    result = reconstruct_survivor(
        final_step=0, final_idx=0, cum_score=0.7,
        pos_table, energy_table, leg_table, score_table, parent_table
    )
    assert result.steps == 1
    assert result.legs == [Leg(90, 50)]
    assert result.positions == [pytest.approx((100.0, 0.0, 0.0))]


def test_reconstruct_arrived_at_step_0():
    tables = _make_tables()
    pos_table, energy_table, leg_table, score_table, parent_table = tables
    result = reconstruct_arrived(
        step=0,
        direct_pos=np.array([300.0, 0.0, 0.0]),
        direct_energy=80.0,
        direct_direction=90,
        direct_power=50,
        direct_leg_score=0.9,
        parent_at_prev_step=0,
        cum_score=0.9,
        pos_table=pos_table,
        energy_table=energy_table,
        leg_table=leg_table,
        score_table=score_table,
        parent_table=parent_table,
    )
    assert result.steps == 1
    assert result.arrived is True
    assert result.legs == [Leg(90, 50)]
    assert result.positions == [pytest.approx((300.0, 0.0, 0.0))]
    assert result.energies == pytest.approx([80.0])


def test_reconstruct_arrived_at_step_1():
    tables = _make_tables()
    pos_table, energy_table, leg_table, score_table, parent_table = tables
    result = reconstruct_arrived(
        step=1,
        direct_pos=np.array([300.0, 0.0, 0.0]),
        direct_energy=85.0,
        direct_direction=90,
        direct_power=50,
        direct_leg_score=0.95,
        parent_at_prev_step=0,
        cum_score=1.65,
        pos_table=pos_table,
        energy_table=energy_table,
        leg_table=leg_table,
        score_table=score_table,
        parent_table=parent_table,
    )
    assert result.steps == 2
    assert result.arrived is True
    # First leg comes from tables[step=0], second is the direct step
    assert result.legs[0] == Leg(90, 50)   # from step 0
    assert result.legs[1] == Leg(90, 50)   # direct (step 1)
    assert result.positions[0] == pytest.approx((100.0, 0.0, 0.0))
    assert result.positions[1] == pytest.approx((300.0, 0.0, 0.0))
```

- [ ] **Step 2: Run to confirm failure**

Run: `.venv\Scripts\pytest tests/test_path_reconstruction.py -v`
Expected: `ERROR` — `ModuleNotFoundError: No module named 'vlad_claude.path_reconstruction'`

- [ ] **Step 3: Implement path_reconstruction.py**

`vlad_claude/path_reconstruction.py`:
```python
from typing import List

import numpy as np

from .models import Leg, PathResult


def reconstruct_survivor(
    final_step: int,
    final_idx: int,
    cum_score: float,
    pos_table: List[np.ndarray],
    energy_table: List[np.ndarray],
    leg_table: List[np.ndarray],
    score_table: List[np.ndarray],
    parent_table: List[np.ndarray],
) -> PathResult:
    """Reconstruct a surviving (non-arrived) beam path by walking parent pointers."""
    legs, positions, energies, leg_scores = [], [], [], []
    idx = final_idx
    for t in range(final_step, -1, -1):
        d, p = int(leg_table[t][idx, 0]), int(leg_table[t][idx, 1])
        legs.append(Leg(direction=d, power=p))
        positions.append(tuple(pos_table[t][idx]))
        energies.append(float(energy_table[t][idx]))
        leg_scores.append(float(score_table[t][idx]))
        if t > 0:
            idx = int(parent_table[t][idx])
    legs.reverse(); positions.reverse(); energies.reverse(); leg_scores.reverse()
    return PathResult(
        legs=legs,
        positions=positions,
        energies=energies,
        leg_scores=leg_scores,
        cumulative_score=cum_score,
        arrived=False,
        steps=final_step + 1,
    )


def reconstruct_arrived(
    step: int,
    direct_pos: np.ndarray,
    direct_energy: float,
    direct_direction: int,
    direct_power: int,
    direct_leg_score: float,
    parent_at_prev_step: int,
    cum_score: float,
    pos_table: List[np.ndarray],
    energy_table: List[np.ndarray],
    leg_table: List[np.ndarray],
    score_table: List[np.ndarray],
    parent_table: List[np.ndarray],
) -> PathResult:
    """Reconstruct a path that arrived at `step`."""
    legs = [Leg(direction=direct_direction, power=direct_power)]
    positions = [tuple(direct_pos)]
    energies = [float(direct_energy)]
    leg_scores = [float(direct_leg_score)]

    if step > 0:
        idx = parent_at_prev_step
        for t in range(step - 1, -1, -1):
            d, p = int(leg_table[t][idx, 0]), int(leg_table[t][idx, 1])
            legs.append(Leg(direction=d, power=p))
            positions.append(tuple(pos_table[t][idx]))
            energies.append(float(energy_table[t][idx]))
            leg_scores.append(float(score_table[t][idx]))
            if t > 0:
                idx = int(parent_table[t][idx])

    legs.reverse(); positions.reverse(); energies.reverse(); leg_scores.reverse()
    return PathResult(
        legs=legs,
        positions=positions,
        energies=energies,
        leg_scores=leg_scores,
        cumulative_score=cum_score,
        arrived=True,
        steps=step + 1,
    )
```

- [ ] **Step 4: Run tests**

Run: `.venv\Scripts\pytest tests/test_path_reconstruction.py -v`
Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add vlad_claude/path_reconstruction.py tests/test_path_reconstruction.py
git commit -m "feat: add path reconstruction from parent-pointer tables"
```

---

## Task 8: BeamSearch

**Files:**
- Create: `vlad_claude/beam_search.py`
- Create: `tests/test_beam_search.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_beam_search.py`:
```python
import numpy as np
import pytest
from vlad_claude.beam_search import BeamSearch
from vlad_claude.config import AgentConfig, SearchConfig, make_default_score_fn
from vlad_claude.models import Leg, PathResult
from tests.conftest import (
    HeadingMovementModel, ZeroWindModel, FixedEnergyModel, ConstantWindModel
)


def make_beam(
    start=(0.0, 0.0, 0.0),
    target=(90000.0, 0.0, 0.0),
    beam_width=5,
    max_steps=10,
    arrival_km=5.0,
    energy_delta=-5.0,
    directions=None,
    power_step=100,
):
    directions = directions or [90]
    cfg = AgentConfig(
        directions=directions,
        power_step=power_step,
        altitude_step=100.0,
        z_window=1000.0,
        initial_energy=100.0,
        max_steps=max_steps,
        arrival_distance_km=arrival_km,
    )
    search = SearchConfig(beam_width=beam_width)
    score_fn = make_default_score_fn(start, target)
    return BeamSearch(
        agent_config=cfg,
        search_config=search,
        movement_model=HeadingMovementModel(),
        wind_model=ZeroWindModel(),
        energy_model=FixedEnergyModel(delta=energy_delta),
        score_fn=score_fn,
        start=start,
        target=target,
    )


def test_arrived_path_has_arrived_true():
    # power=50, angle=90: x = 50*1800 = 90000. Target=(90000,0,0). dist=0 < 5km.
    bs = make_beam(target=(90000.0, 0.0, 0.0), directions=[90], power_step=50)
    results = bs.run()
    arrived = [r for r in results if r.arrived]
    assert len(arrived) >= 1


def test_results_sorted_by_cumulative_score_descending():
    bs = make_beam(directions=[90, 180], power_step=50, beam_width=10)
    results = bs.run()
    scores = [r.cumulative_score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_no_result_exceeds_beam_width():
    bs = make_beam(beam_width=3)
    results = bs.run()
    assert len(results) <= 3


def test_all_paths_have_positive_energy():
    bs = make_beam(beam_width=5, energy_delta=-5.0)
    results = bs.run()
    for path in results:
        assert all(e >= 0 for e in path.energies)


def test_path_legs_match_steps():
    bs = make_beam(beam_width=5, max_steps=3)
    results = bs.run()
    for path in results:
        assert len(path.legs) == path.steps
        assert len(path.positions) == path.steps
        assert len(path.energies) == path.steps


def test_empty_beam_when_energy_depletes_fast():
    # Energy delta so large all paths die in 1 step
    bs = make_beam(beam_width=5, energy_delta=-200.0, max_steps=5)
    results = bs.run()
    # All paths should be non-arrived survivors (none arrive) and possibly empty
    assert isinstance(results, list)


def test_single_step_arrival():
    # Exactly reaches target in one step; no other direction
    bs = make_beam(
        start=(0.0, 0.0, 0.0),
        target=(90000.0, 0.0, 0.0),
        directions=[90],
        power_step=50,
        beam_width=2,
        max_steps=1,
        arrival_km=1.0,
    )
    results = bs.run()
    arrived = [r for r in results if r.arrived]
    assert len(arrived) >= 1
    assert arrived[0].steps == 1
    assert arrived[0].legs[0] == Leg(direction=90, power=50)
```

- [ ] **Step 2: Run to confirm failure**

Run: `.venv\Scripts\pytest tests/test_beam_search.py -v`
Expected: `ERROR` — `ModuleNotFoundError: No module named 'vlad_claude.beam_search'`

- [ ] **Step 3: Implement beam_search.py**

`vlad_claude/beam_search.py`:
```python
from typing import List

import numpy as np

from .config import AgentConfig, SearchConfig, ScoreFn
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
    ):
        self._agent_config = agent_config
        self._search_config = search_config
        self._score_fn = score_fn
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

        return arrived
```

- [ ] **Step 4: Run tests**

Run: `.venv\Scripts\pytest tests/test_beam_search.py -v`
Expected: `7 passed`

- [ ] **Step 5: Commit**

```bash
git add vlad_claude/beam_search.py tests/test_beam_search.py
git commit -m "feat: add BeamSearch with parent-pointer path tracking"
```

---

## Task 9: Navigator (Top-Level Entry Point + Integration Test)

**Files:**
- Create: `vlad_claude/navigator.py`
- Create: `tests/test_navigator.py`

- [ ] **Step 1: Write the failing integration test**

`tests/test_navigator.py`:
```python
import pytest
from vlad_claude.navigator import navigate
from vlad_claude.config import AgentConfig, SearchConfig, make_default_score_fn
from vlad_claude.models import PathResult
from tests.conftest import HeadingMovementModel, ZeroWindModel, FixedEnergyModel


def test_navigate_finds_arrived_path():
    """
    Agent at origin, target 90 km east.
    Power=50, angle=90: dist = 50 * 1800 = 90000 m east → arrives in 1 step.
    """
    start  = (0.0, 0.0, 0.0)
    target = (90000.0, 0.0, 0.0)
    cfg    = AgentConfig(
        directions=[90],
        power_step=50,
        altitude_step=100.0,
        z_window=1000.0,
        initial_energy=100.0,
        max_steps=5,
        arrival_distance_km=1.0,
    )
    results = navigate(
        start=start,
        target=target,
        movement_model=HeadingMovementModel(),
        wind_model=ZeroWindModel(),
        energy_model=FixedEnergyModel(delta=-5.0),
        agent_config=cfg,
        search_config=SearchConfig(beam_width=3),
    )
    assert len(results) > 0
    assert any(r.arrived for r in results)


def test_navigate_returns_path_result_type():
    start  = (0.0, 0.0, 0.0)
    target = (90000.0, 0.0, 0.0)
    results = navigate(
        start=start,
        target=target,
        movement_model=HeadingMovementModel(),
        wind_model=ZeroWindModel(),
        energy_model=FixedEnergyModel(delta=-5.0),
    )
    assert all(isinstance(r, PathResult) for r in results)


def test_navigate_default_score_fn_used_when_not_provided():
    start  = (0.0, 0.0, 0.0)
    target = (90000.0, 0.0, 0.0)
    results = navigate(
        start=start,
        target=target,
        movement_model=HeadingMovementModel(),
        wind_model=ZeroWindModel(),
        energy_model=FixedEnergyModel(delta=-5.0),
    )
    assert len(results) > 0


def test_navigate_respects_beam_width():
    start  = (0.0, 0.0, 0.0)
    target = (90000.0, 0.0, 0.0)
    results = navigate(
        start=start,
        target=target,
        movement_model=HeadingMovementModel(),
        wind_model=ZeroWindModel(),
        energy_model=FixedEnergyModel(delta=-5.0),
        search_config=SearchConfig(beam_width=2),
    )
    assert len(results) <= 2
```

- [ ] **Step 2: Run to confirm failure**

Run: `.venv\Scripts\pytest tests/test_navigator.py -v`
Expected: `ERROR` — `ModuleNotFoundError: No module named 'vlad_claude.navigator'`

- [ ] **Step 3: Implement navigator.py**

`vlad_claude/navigator.py`:
```python
from typing import List, Optional

from .beam_search import BeamSearch
from .config import AgentConfig, SearchConfig, ScoreFn, make_default_score_fn
from .interfaces import EnergyModel, MovementModel, WindModel
from .models import PathResult


def navigate(
    start: tuple,
    target: tuple,
    movement_model: MovementModel,
    wind_model: WindModel,
    energy_model: EnergyModel,
    agent_config: Optional[AgentConfig] = None,
    search_config: Optional[SearchConfig] = None,
    score_fn: Optional[ScoreFn] = None,
) -> List[PathResult]:
    """
    Find the top-N paths from start to target.

    Parameters
    ----------
    start, target : (x, y, z) in metres
    movement_model : engine-only movement (no wind)
    wind_model     : wind at a given position and step
    energy_model   : energy delta per leg
    agent_config   : flight constraints and step parameters (uses defaults if None)
    search_config  : beam width (uses default of 100 if None)
    score_fn       : callable(new_pos, energy, target) -> float  (uses default if None)

    Returns
    -------
    List[PathResult] sorted by cumulative_score descending, length ≤ beam_width
    """
    if agent_config is None:
        agent_config = AgentConfig()
    if search_config is None:
        search_config = SearchConfig()
    if score_fn is None:
        score_fn = make_default_score_fn(start, target)

    search = BeamSearch(
        agent_config=agent_config,
        search_config=search_config,
        movement_model=movement_model,
        wind_model=wind_model,
        energy_model=energy_model,
        score_fn=score_fn,
        start=start,
        target=target,
    )
    return search.run()
```

- [ ] **Step 4: Run full test suite**

Run: `.venv\Scripts\pytest -v`
Expected: all tests pass (≥ 34 passing, 0 failures)

- [ ] **Step 5: Commit**

```bash
git add vlad_claude/navigator.py tests/test_navigator.py
git commit -m "feat: add navigate() top-level entry point and integration tests"
```

---

## Self-Review Notes

- **Spec coverage**: All sections covered — movement + wind composition (StateExpander), leg enumeration (LegEnumerator), energy precomputation, hard pruning, beam pruning via argpartition, arrival collection, parent pointer reconstruction, configurable score_fn with default, configurable AgentConfig/SearchConfig, top-N output.
- **Placeholder scan**: No TBD or TODO in any step.
- **Type consistency**: `Leg`, `PathResult`, `AgentConfig`, `SearchConfig`, `ScoreFn` defined in Task 2–3 and used consistently throughout. `reconstruct_arrived` / `reconstruct_survivor` signatures match calls in `beam_search.py`.
