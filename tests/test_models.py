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
