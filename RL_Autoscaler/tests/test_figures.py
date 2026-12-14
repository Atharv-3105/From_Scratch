import numpy as np
import pytest
import torch
from rl.networks import ActorCritic
from rl.normalize import RunningNorm
from rl.trace_env import OBS_DIM, LearnedPolicy
from sim.evaluate import evaluate_policy
from tests.test_trace_env import SIM_CONFIG, make_world
from vis.agent import (FEATURE_GROUPS, FEATURES, ShuffledPolicy, busiest_window, chance_and_gaps, keep_warm_curve,
                       median_row, outcome_shares, play)


def make_policy(cls = LearnedPolicy, **extra):
    table, demand, constants, avg_duration = make_world()
    torch.manual_seed(0)
    model, norm = ActorCritic(OBS_DIM, 6), RunningNorm(OBS_DIM)
    return cls(model, norm, table, demand, constants, avg_duration, **extra), table, demand, constants, avg_duration


def test_outcomes_are_counted_by_pool_and_not_by_action():
    pool = np.array([[0, 2, 4, 5, 0, 1]])
    ref = np.array([[4, 4, 4, 4, 0, 0]])
    # zero: 2 of 6    below R: 1    exactly R: 1    above R: 2 (one kept warm at R = 0 counts as above)
    assert outcome_shares(pool, ref).tolist() == pytest.approx([2 / 6, 1 / 6, 1 / 6, 2 / 6])


def test_median_row_is_the_middle_gain():
    assert median_row(np.array([10, 20, 30]), np.array([5.0, -1.0, 2.0])) == 30


def test_busiest_window():
    demand = np.zeros(100)
    demand[[5, 60, 62, 64]] = 1
    window = busiest_window(demand, length = 10)
    assert len(window) == 10
    assert {60, 62, 64} <= set(window)


def test_busiest_window_can_be_the_last_one():
    demand = np.zeros(20)
    demand[-1] = 1
    assert busiest_window(demand, length = 5).tolist() == [15, 16, 17, 18, 19]


def test_keep_warm_curve_uses_quiet_minutes_only():
    chance = np.array([0.05, 0.05, 0.15, 0.15, 0.15])
    pool = np.array([0, 1, 1, 1, 0])
    ref = np.array([0, 0, 0, 0, 3])                                  # the last minute is not quiet
    middle, share, count = keep_warm_curve(chance, pool, ref, np.array([0.0, 0.1, 0.2, 0.3]))
    assert middle.tolist() == pytest.approx([0.05, 0.15])            # the empty third range is left out
    assert share.tolist() == [0.5, 1.0]
    assert count.tolist() == [2, 2]


def test_every_history_feature_is_in_exactly_one_group():
    names = [name for group in FEATURE_GROUPS.values() for name in group]
    assert sorted(names) == sorted(FEATURES)


@pytest.mark.parametrize("group", list(FEATURE_GROUPS))
def test_shuffling_changes_its_own_features_and_no_others(group):
    rows = np.arange(9)
    plain, table, demand, constants, avg_duration = make_policy()
    shuffled, *_ = make_policy(ShuffledPolicy, names = FEATURE_GROUPS[group], rng = np.random.default_rng(1))
    plain.start(None, rows)
    shuffled.start(None, rows)
    own = [FEATURES.index(name) for name in FEATURE_GROUPS[group]]
    others = [i for i in range(len(FEATURES)) if i not in own]
    assert np.array_equal(plain.history[:, :, others], shuffled.history[:, :, others])
    assert not np.array_equal(plain.history[:, :, own], shuffled.history[:, :, own])     # the clock too


def test_chance_and_gaps_reads_the_right_columns():
    plain, table, demand, constants, avg_duration = make_policy()
    chance, n_gaps = chance_and_gaps(table, demand, [4], constants, avg_duration)
    assert chance.shape == n_gaps.shape == (1, 1440)
    assert n_gaps[0, 0] == pytest.approx((demand[3] > 0).sum() - 1, rel = 1e-3)          # f1 day 2: the gaps of day 1
    assert (0 <= chance).all() and (chance <= 1).all()


def test_play_gives_the_same_reward_as_the_evaluation_harness():
    policy, table, demand, constants, _ = make_policy()
    _, pool, ref, reward = play(policy, table, demand, np.array([1, 4]), constants, SIM_CONFIG)
    scored = evaluate_policy(policy, table, demand, demand.astype(np.uint32), [1, 4], constants, SIM_CONFIG)
    assert np.allclose(reward, scored["reward"])
    assert pool.shape == ref.shape == (2, 1440)
