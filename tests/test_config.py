import pytest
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
