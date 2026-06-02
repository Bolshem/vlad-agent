import numpy as np
import pytest
from vlad_claude.models import Leg, PathResult
from vlad_claude.path_reconstruction import reconstruct_arrived, reconstruct_survivor


def _make_tables():
    """
    Two-step beam of 1 path each:
      Step 0: pos=(100,0,0), energy=95, leg=(90,50), score=0.7
      Step 1: pos=(200,0,0), energy=90, leg=(90,50), score=0.8
    parent_table[0][0] = 0  (irrelevant for reconstruction, initial beam)
    parent_table[1][0] = 0  (state 0 in step 0 → state 0 in step 1)
    """
    pos_table    = [np.array([[100.0, 0.0, 0.0]]), np.array([[200.0, 0.0, 0.0]])]
    energy_table = [np.array([95.0]),               np.array([90.0])]
    leg_table    = [np.array([[90, 50]]),            np.array([[90, 50]])]
    score_table  = [np.array([0.7]),                 np.array([0.8])]
    parent_table = [np.array([0], dtype=np.int32),   np.array([0], dtype=np.int32)]
    return pos_table, energy_table, leg_table, score_table, parent_table


def test_reconstruct_survivor_two_steps():
    pos_table, energy_table, leg_table, score_table, parent_table = _make_tables()
    result = reconstruct_survivor(
        final_step=1, final_idx=0, cum_score=1.5,
        pos_table=pos_table, energy_table=energy_table,
        leg_table=leg_table, score_table=score_table, parent_table=parent_table,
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
    pos_table, energy_table, leg_table, score_table, parent_table = _make_tables()
    result = reconstruct_survivor(
        final_step=0, final_idx=0, cum_score=0.7,
        pos_table=pos_table, energy_table=energy_table,
        leg_table=leg_table, score_table=score_table, parent_table=parent_table,
    )
    assert result.steps == 1
    assert result.legs == [Leg(90, 50)]
    assert result.positions == [pytest.approx((100.0, 0.0, 0.0))]


def test_reconstruct_arrived_at_step_0():
    pos_table, energy_table, leg_table, score_table, parent_table = _make_tables()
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
    pos_table, energy_table, leg_table, score_table, parent_table = _make_tables()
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
    # First leg from tables[step=0], second is the direct step
    assert result.legs[0] == Leg(90, 50)   # from step 0
    assert result.legs[1] == Leg(90, 50)   # direct (step 1)
    assert result.positions[0] == pytest.approx((100.0, 0.0, 0.0))
    assert result.positions[1] == pytest.approx((300.0, 0.0, 0.0))
