"""
Basic example: fly from origin to a point 200 km east.

This example uses the built-in default models so you can run it immediately
without implementing anything yourself.  Swap in your own models to connect
real physics and weather data.

Run from the project root:
    python examples/example.py
"""

import sys
import os

# Allow running directly without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vlad_claude import navigate, AgentConfig, SearchConfig
from vlad_claude.defaults import (
    SimpleMovementModel,
    ZeroWind,
    ConstantWindModel,
    PowerEnergyModel,
)


# ---------------------------------------------------------------------------
# Scenario 1 — Calm conditions, direct flight
# ---------------------------------------------------------------------------

def scenario_calm():
    """
    200 km east, no wind, power-proportional energy drain.

    With max_speed=50 m/s and a 30-min leg:
      100% power → 50 m/s × 1800 s = 90 km per leg
      So we need at least 3 legs to cover 200 km heading east (angle=90°).
    """
    print("=" * 60)
    print("Scenario 1: Calm conditions, 200 km east")
    print("=" * 60)

    start  = (0.0, 0.0, 500.0)       # x=0, y=0, altitude=500 m
    target = (200_000.0, 0.0, 500.0) # 200 km east, same altitude

    results = navigate(
        start=start,
        target=target,
        movement_model=SimpleMovementModel(max_speed_ms=50.0),
        wind_model=ZeroWind(),
        energy_model=PowerEnergyModel(max_drain_per_leg=8.0, idle_drain=0.5),
        agent_config=AgentConfig(
            max_steps=20,               # cap at 10 hours (20 × 30 min)
            arrival_distance_km=5.0,    # within 5 km = arrived
        ),
        search_config=SearchConfig(beam_width=50),
    )

    _print_results(results, start, target)


# ---------------------------------------------------------------------------
# Scenario 2 — Headwind from the east, need to plan a detour
# ---------------------------------------------------------------------------

def scenario_headwind():
    """
    100 km east with a 20 m/s eastward headwind.

    The agent needs to use high power to overcome the wind, or fly a curved
    path to reduce the effective headwind.  The beam search will find the
    best tradeoff between power consumption and ground speed.
    """
    print()
    print("=" * 60)
    print("Scenario 2: 100 km east with 20 m/s headwind from east")
    print("=" * 60)

    start  = (0.0, 0.0, 500.0)
    target = (100_000.0, 0.0, 500.0)

    # Wind blows westward (negative x direction), i.e. an eastward headwind
    # for an agent trying to fly east.
    wind = ConstantWindModel(wind_x=-20.0, wind_y=0.0)

    results = navigate(
        start=start,
        target=target,
        movement_model=SimpleMovementModel(max_speed_ms=50.0),
        wind_model=wind,
        energy_model=PowerEnergyModel(max_drain_per_leg=10.0, idle_drain=0.5),
        agent_config=AgentConfig(
            max_steps=30,
            arrival_distance_km=5.0,
        ),
        search_config=SearchConfig(beam_width=100),
    )

    _print_results(results, start, target)


# ---------------------------------------------------------------------------
# Scenario 3 — Show path details step by step
# ---------------------------------------------------------------------------

def scenario_detailed():
    """Print every leg of the best path."""
    print()
    print("=" * 60)
    print("Scenario 3: Step-by-step path details")
    print("=" * 60)

    start  = (0.0, 0.0, 1000.0)
    target = (150_000.0, 50_000.0, 1000.0)  # 150 km east, 50 km north

    results = navigate(
        start=start,
        target=target,
        movement_model=SimpleMovementModel(max_speed_ms=50.0),
        wind_model=ZeroWind(),
        energy_model=PowerEnergyModel(max_drain_per_leg=8.0),
        agent_config=AgentConfig(
            max_steps=20,
            arrival_distance_km=10.0,
        ),
        search_config=SearchConfig(beam_width=100),
    )

    if not results:
        print("No paths found.")
        return

    best = results[0]
    print(f"\nBest path: {best.steps} legs, arrived={best.arrived}, "
          f"cumulative_score={best.cumulative_score:.3f}\n")

    print(f"  {'Leg':>3}  {'Dir':>5}  {'Pwr':>5}  "
          f"{'X (km)':>8}  {'Y (km)':>8}  {'Z (m)':>7}  "
          f"{'Energy':>7}  {'Score':>7}")
    print("  " + "-" * 63)

    prev_x, prev_y, prev_z = start
    for i, (leg, pos, energy, score) in enumerate(
        zip(best.legs, best.positions, best.energies, best.leg_scores)
    ):
        x, y, z = pos
        print(f"  {i+1:>3}  {leg.direction:>5}°  {leg.power:>4}%  "
              f"  {x/1000:>7.1f}  {y/1000:>7.1f}  {z:>7.0f}  "
              f"  {energy:>6.1f}%  {score:>7.4f}")
        prev_x, prev_y, prev_z = x, y, z


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _print_results(results, start, target):
    if not results:
        print("No paths found — try increasing max_steps or beam_width.")
        return

    print(f"\nFound {len(results)} path(s). Top 3:\n")
    for i, path in enumerate(results[:3]):
        x, y, z = path.positions[-1] if path.positions else start
        dist = ((x - target[0])**2 + (y - target[1])**2 + (z - target[2])**2) ** 0.5
        print(f"  #{i+1}  arrived={path.arrived}  steps={path.steps}  "
              f"score={path.cumulative_score:.3f}  "
              f"final_energy={path.energies[-1]:.1f}%  "
              f"dist_to_target={dist/1000:.1f} km")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    scenario_calm()
    scenario_headwind()
    scenario_detailed()
