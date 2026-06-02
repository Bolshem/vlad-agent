# vlad-agent

A beam-search flight navigator for autonomous flying agents.

Given a start position, a target position, and three pluggable physics models,
the navigator finds the **top-N flight paths** ranked by a configurable score
that balances distance-to-target against remaining battery.

---

## How it works

The agent flies in **30-minute legs**.  At each leg it must choose:

- **Direction** — compass heading (multiples of 30°: N, NNE, ENE, E, …)
- **Engine power** — 0–100% in configurable steps (default 10%)
- **Altitude** — climb, hold, or descend by a fixed step (default 100 m)

With default settings this gives **396 combinations per leg** (12 × 11 × 3).

The search algorithm is **beam search**: at each step it expands all N active
paths into N × 396 candidates, discards physically impossible ones (dead
battery, out-of-bounds altitude), scores the rest, and keeps only the top-N
by cumulative score.  This repeats until the agent arrives, runs out of energy,
or hits the step limit.

Paths are reconstructed via **parent pointers** — each surviving state stores
only the index of its predecessor, so the full history can be walked backwards
at the end without storing complete paths during the search.

---

## Quick start

```python
from vlad_claude import navigate, AgentConfig, SearchConfig
from vlad_claude.defaults import SimpleMovementModel, ZeroWind, PowerEnergyModel

results = navigate(
    start=(0.0, 0.0, 500.0),           # (x, y, z) in metres
    target=(200_000.0, 0.0, 500.0),    # 200 km east
    movement_model=SimpleMovementModel(max_speed_ms=50.0),
    wind_model=ZeroWind(),
    energy_model=PowerEnergyModel(max_drain_per_leg=8.0),
    search_config=SearchConfig(beam_width=500),
)

best = results[0]
print(f"Arrived: {best.arrived} in {best.steps} legs")
print(f"Final energy: {best.energies[-1]:.1f}%")
```

Run the included example:

```bash
python examples/example.py
```

---

## Installation

```bash
pip install -e ".[dev]"   # installs numpy + pytest
```

Requires Python ≥ 3.11 and NumPy ≥ 1.26.

---

## Implementing your own models

Subclass the three abstract interfaces and implement the required methods.
All coordinates are in **metres**; wind is in **m/s**.

### MovementModel

```python
from vlad_claude import MovementModel

class MyMovementModel(MovementModel):
    def next_pos(self, x, y, z, angle, power):
        # Return (x', y', z') after one 30-minute leg at this heading and power.
        # No wind — wind is added separately by the navigator.
        ...

    # Optional: override for vectorised performance at large beam widths
    def next_pos_batch(self, xs, ys, zs, angles, powers):
        # Same as next_pos but operates on NumPy arrays of length N×B.
        # Return (xs', ys', zs') as NumPy float64 arrays.
        ...
```

### WindModel

```python
from vlad_claude import WindModel

class MyWindModel(WindModel):
    def get_wind(self, x, y, z, t):
        # Look up wind at position (x, y, z) at step t (each step = 30 min).
        # Return (wind_x, wind_y) in m/s.
        # t=0 is the start of the search; t=1 is 30 minutes later, etc.
        ...
```

### EnergyModel

```python
from vlad_claude import EnergyModel, Leg

class MyEnergyModel(EnergyModel):
    def calculate_energy(self, leg: Leg) -> float:
        # Return energy delta as % of full battery.
        # Negative = consumed, positive = recharged (e.g. solar).
        # Called once per unique (direction, power) pair at startup.
        ...
```

---

## Configuration

### AgentConfig

| Parameter | Default | Description |
|---|---|---|
| `directions` | `[30, 60, …, 360]` | Allowed compass headings |
| `power_step` | `10` | Power granularity (0, 10, 20, …, 100) |
| `altitude_step` | `100.0` m | Climb/descend increment per leg |
| `z_window` | `1000.0` m | Max altitude deviation from start |
| `initial_energy` | `100.0` % | Starting battery level |
| `max_steps` | `1440` | Maximum legs (default = 30 days) |
| `arrival_distance_km` | `5.0` km | How close = "arrived" |

### SearchConfig

| Parameter | Default | Description |
|---|---|---|
| `beam_width` | `100` | Paths kept alive per step |

Increasing `beam_width` improves path quality but costs memory and CPU time.
At `beam_width=10,000` you should provide a vectorised `next_pos_batch`
implementation — the default scalar fallback will be very slow.

---

## Custom scoring

The score function maps a candidate state to a float in [0, 1].  Higher is
better.  The cumulative score of a path is the sum of its per-leg scores, so
paths that are consistently good score higher than paths with one great leg.

```python
from vlad_claude import navigate
from vlad_claude.config import ScoreFnBatch
import numpy as np

def my_score_batch(positions, energies, target):
    # positions: float64[M, 3]
    # energies:  float64[M]
    # target:    float64[3]
    # Return:    float64[M] — one score per candidate
    dist = np.linalg.norm(positions - target, axis=1)
    return np.exp(-dist / 50_000)   # exponential decay with 50 km scale

results = navigate(
    start=..., target=...,
    movement_model=..., wind_model=..., energy_model=...,
    score_fn=lambda pos, e, t: float(np.exp(-sum((a-b)**2 for a,b in zip(pos,t))**0.5 / 50_000)),
    score_fn_batch=my_score_batch,
)
```

---

## Project structure

```
vlad_claude/
  __init__.py          public API
  config.py            AgentConfig, SearchConfig, score functions
  models.py            Leg, PathResult
  interfaces.py        MovementModel, WindModel, EnergyModel (ABCs)
  defaults.py          ready-to-use default implementations
  leg_enumerator.py    precomputes the (direction, power, dz) combo array
  state_expander.py    vectorised one-step beam expansion
  path_reconstruction.py  reconstruct paths from parent-pointer tables
  beam_search.py       main search loop
  navigator.py         navigate() entry point

examples/
  example.py           runnable demo with three scenarios

tests/
  conftest.py          test stubs for the three interfaces
  test_*.py            unit and integration tests (47 tests)
```

---

## Performance notes

| Beam width | Steps | Candidates/step | Approx. runtime* |
|---|---|---|---|
| 100 | 100 | 39,600 | < 1 s |
| 1,000 | 500 | 396,000 | ~5 s |
| 10,000 | 1,440 | 3,960,000 | ~60 min (scalar) / ~2 min (vectorised) |

*With `SimpleMovementModel` on a modern laptop CPU.

For large beam widths, override `next_pos_batch` and `get_wind_batch` in your
models with NumPy-vectorised implementations.  The navigator automatically
warns if it detects the default scalar fallback is in use.

---

## Running tests

```bash
pytest
```

All 47 tests should pass.
