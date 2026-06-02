# Flying Agent Navigator — Design Spec
**Date:** 2026-06-02

## Overview

A beam-search navigator that flies an agent from point A to point B. The agent moves in 30-minute steps, choosing direction, engine power, and altitude change each step. Wind, energy constraints, and altitude limits are accounted for. The system returns the top-N paths by cumulative score.

---

## Problem Summary

- Agent flies from A → B in 30-minute legs
- Each leg: choose direction (multiples of 30°), engine power (0–100%, step 10%), altitude delta (−100m / 0 / +100m)
- Wind shifts actual position (sampled at start of each leg)
- Energy budget: starts at 100%, delta per leg can be positive or negative, must never drop below 0
- Altitude bounded to ±1000m from the agent's starting altitude
- Goal: find top-N paths that arrive within D km of B, ranked by cumulative score

---

## External Interfaces (Black Boxes)

These are provided by the caller. The system defines abstract base classes for each.

```python
next_pos(x, y, z, angle, power) -> (x', y', z')
    # Engine-only movement over 30 minutes. No wind. Called per leg.
    # Optional: batch version accepting NumPy arrays for performance.

get_wind(x, y, z, t) -> (wind_x, wind_y)
    # Wind at start position, step t. Returns m/s projections.
    # Optional: batch version accepting NumPy arrays.

calculate_energy(leg: Leg) -> float
    # Energy delta for a given (direction, power) leg. Can be negative or positive.
    # Pure function of the leg — no position/time dependency.
    # Precomputed once at startup for all 132 unique legs.
```

**Actual end position per leg:**
```
end_x = next_pos_x + wind_x * 1800
end_y = next_pos_y + wind_y * 1800
end_z = next_pos_z  (wind has no vertical component)
```

---

## Configuration

```python
@dataclass
class AgentConfig:
    directions: list[int] = [30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360]
    power_step: int = 10          # 0, 10, 20, ..., 100
    altitude_step: float = 100.0  # metres
    z_window: float = 1000.0      # ±1000m from agent's starting altitude (absolute bounds computed at init)
    initial_energy: float = 100.0 # %
    max_steps: int = 1440         # 30 days at 30-min steps
    arrival_distance_km: float = 5.0

@dataclass
class SearchConfig:
    beam_width: int = 100         # set to 10_000 for production runs

# Score function type — swap to experiment
ScoreFn = Callable[[tuple, float, tuple], float]  # (new_pos, energy, target) -> float

def make_default_score_fn(start: tuple, target: tuple) -> ScoreFn:
    # initial_distance is bound at startup so the callable signature stays simple
    initial_distance = euclidean(start, target)
    def score_fn(new_pos: tuple, energy: float, target: tuple) -> float:
        dist_score = max(0.0, 1.0 - euclidean(new_pos, target) / initial_distance)
        energy_score = energy / 100.0
        return 0.7 * dist_score + 0.3 * energy_score
    return score_fn
```

---

## Data Structures

### Leg

```python
@dataclass(frozen=True)
class Leg:
    direction: int   # degrees, multiple of 30
    power: int       # 0–100, multiple of 10
```

### Active Beam (NumPy arrays, shape [N])

| Array | dtype | Shape | Description |
|---|---|---|---|
| `positions` | float64 | [N, 3] | Current (x, y, z) per path |
| `energies` | float64 | [N] | Current energy % per path |
| `cum_scores` | float64 | [N] | Cumulative score per path |

### Parent Pointer Table (built step by step)

| Array | dtype | Shape | Description |
|---|---|---|---|
| `parent_table[t]` | int32 | [N_t] | Index into beam at step t−1 |
| `leg_table[t]` | int16 | [N_t, 2] | (direction, power) chosen at step t |
| `pos_table[t]` | float64 | [N_t, 3] | Position after step t |
| `energy_table[t]` | float64 | [N_t] | Energy after step t |

Memory at N=10,000, 1440 steps: ~57 MB for parent pointers, ~350 MB for positions — acceptable.

### PathResult (output)

```python
@dataclass
class PathResult:
    legs: list[Leg]
    positions: list[tuple]      # (x, y, z) per step
    energies: list[float]
    leg_scores: list[float]
    cumulative_score: float
    arrived: bool
    steps: int
```

---

## Architecture Layers

```
┌─────────────────────────────────────────┐
│  Configuration                          │  AgentConfig, SearchConfig, ScoreFn
├─────────────────────────────────────────┤
│  External Interfaces (black boxes)      │  next_pos, get_wind, calculate_energy
├─────────────────────────────────────────┤
│  Core Computation                       │  LegEnumerator, StateExpander, Scorer
├─────────────────────────────────────────┤
│  Beam Search + Parent Pointer Table     │  BeamSearch (main loop)
├─────────────────────────────────────────┤
│  Path Reconstruction + Output           │  PathResult
└─────────────────────────────────────────┘
```

---

## Core Computation

### LegEnumerator (runs once at startup)

- Builds all (direction, power, dz) combinations: 12 × 11 × 3 = **396 combos**
- Pre-calls `calculate_energy(leg)` for all 132 unique `(direction, power)` legs, caches results
- Filters combos that immediately violate z_window from starting altitude

### StateExpander (runs each step)

For each beam step:
1. Call `get_wind(x, y, z, t)` for all N positions → wind displacement array
2. For each of B leg combos, call `next_pos(x, y, z+dz, angle, power)` → new positions
3. Add wind displacement to x, y components
4. Apply precomputed energy deltas → new energies
5. Build validity mask: `energy >= 0` AND `z within ±z_window`

Supports scalar and batched NumPy interfaces for `next_pos` and `get_wind`. The scalar wrapper loops over candidates; a native batch implementation can be dropped in for full vectorisation speed.

### Scorer

```python
leg_score    = score_fn(new_pos, new_energy, target)
cum_score    = parent_cum_score + leg_score
```

The `score_fn` is a plain callable — swap it to experiment. Default uses normalised distance + normalised energy (0.7 / 0.3 weights).

---

## Beam Search Loop

```
INIT:
  positions  = [start] × N
  energies   = [100.0] × N
  cum_scores = [0.0]   × N
  arrived_paths = []
  Precompute leg combos and energy deltas

FOR t = 0 .. max_steps - 1:
  1. EXPAND:       N × B → candidates (new_pos, new_energy, parent_idx, leg)
  2. HARD PRUNE:   mask energy < 0 or z out of bounds → discard
  3. SCORE:        cum_score = parent_cum_score + score_fn(new_pos, new_energy, target)
  4. COLLECT:      candidates within arrival_distance_km → arrived_paths; remove from pool
  5. BEAM PRUNE:   np.argpartition → keep top min(N, remaining) by cum_score
  6. RECORD:       parent_table[t], leg_table[t], pos_table[t], energy_table[t]
  7. IF beam empty → break (all paths dead or arrived)

FINISH:
  Sort arrived_paths by cumulative_score descending
  If len(arrived_paths) < N: backfill with best surviving beam states (not yet arrived)
  Return top-N PathResults via path reconstruction
```

### Path Reconstruction

Walk `parent_table` backwards from result index at final step to step 0, collecting `leg_table`, `pos_table`, `energy_table` entries into a `PathResult`.

---

## Termination Conditions

| Condition | Outcome |
|---|---|
| `distance(pos, target) < arrival_distance_km` | Path marked arrived, collected |
| `energy < 0` | Path pruned (hard constraint) |
| `z outside ±z_window` | Path pruned (hard constraint) |
| `t == max_steps` | Loop ends, surviving beam backfills output |
| Beam empty | Loop ends early |

---

## Branching Factor

- 12 directions × 11 power levels × 3 altitude deltas = **396 combos**
- User noted real branching factor may reach ~2,000 (future expansion of parameter space)
- Design accommodates this — the combo array is built dynamically from config

---

## Performance Notes

- `calculate_energy`: precomputed once at startup (132 calls)
- `get_wind`: N calls per step (one per active beam state)
- `next_pos`: N × B calls per step (~4M at N=10K, B=396) — primary bottleneck
- Batch interface allows native vectorisation when available
- `np.argpartition` used for O(N×B) top-N selection (no full sort)
- Memory at N=10K, 1440 steps: ~400 MB total — acceptable

---

## File Layout (proposed)

```
vlad_claude/
  config.py               # AgentConfig, SearchConfig, ScoreFn, make_default_score_fn
  models.py               # Leg, PathResult
  interfaces.py           # Abstract base classes for next_pos, get_wind, calculate_energy
  leg_enumerator.py       # LegEnumerator
  state_expander.py       # StateExpander
  beam_search.py          # BeamSearch (main loop, applies score_fn inline)
  path_reconstruction.py  # PathReconstructor
  navigator.py            # Top-level entry point
```
