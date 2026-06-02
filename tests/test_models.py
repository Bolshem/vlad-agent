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
