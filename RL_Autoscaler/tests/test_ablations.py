import numpy as np
import pytest
import torch
from rl.networks import ActorCritic
from rl.normalize import RunningNorm
from rl.trace_env import OBS_DIM, LearnedPolicy, history_for
from rl.trainer import evaluate
from scripts.run_ablations import VARIANTS, ablation_table
from sim.evaluate import evaluate_policy
from sim.vec_env import VecWarmPoolEnv
from tests.test_final import scores_of
from tests.test_trace_env import SIM_CONFIG, make_env, make_world
from utils.config import load_config


def test_hide_gaps_empties_the_8_gap_features_and_nothing_else():
    table, demand, constants, avg_duration = make_world()
    shown = history_for(table, demand, [1, 4], constants, avg_duration)
    hidden = history_for(table, demand, [1, 4], constants, avg_duration, hide_gaps = True)
    assert np.array_equal(shown[:, :, :26], hidden[:, :, :26])
    assert (hidden[:, :, 26:] == 0).all()
    assert (shown[:, :, 26:] != 0).any()


def test_hidden_gaps_stay_hidden_in_training_and_in_scoring():
    rows = [1, 4, 8]
    env, table, demand, constants, avg_duration = make_env(rows = rows, fixed = True, hide_gaps = True)
    assert (env.reset()[:, 26:34] == 0).all()

    # The scoring harness must see the same observations, so it must give the same reward
    torch.manual_seed(0)
    model, norm = ActorCritic(OBS_DIM, 6), RunningNorm(OBS_DIM)
    norm.update(np.random.default_rng(0).normal(size = (500, OBS_DIM)))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter += 0.3 * torch.randn_like(parameter)      # an untrained net barely reacts to its inputs
    from_training = evaluate(env, model, norm)
    policy = LearnedPolicy(model, norm, table, demand, constants, avg_duration, hide_gaps = True)
    scored = evaluate_policy(policy, table, demand, demand.astype(np.uint32), rows, constants, SIM_CONFIG)
    assert np.allclose(from_training, scored["reward"].to_numpy())


@pytest.mark.parametrize("name, at_zero, at_four", [
    ("relative_only", [0, 0, 0, 0, 0], [0, 2, 4, 6, 8]),
    ("more_actions", [0, 1, 0, 0, 0, 0, 2, 0], [0, 1, 2, 4, 6, 8, 2, 12]),
])
def test_action_sets_give_the_intended_pools(name, at_zero, at_four):
    config = load_config(VARIANTS[name][1])
    env = VecWarmPoolEnv(config)
    n = env.n_actions
    for ref, expected in [(0, at_zero), (4, at_four)]:
        env.reset(np.zeros((n, 10), dtype = np.int64), max_pool = 100, previous_demand = np.full((n, 5), ref))
        assert env.pools_for(np.arange(n)).tolist() == expected


def test_variants_change_only_the_actions():
    full = load_config("configs/sim.yaml")
    for name in ("relative_only", "more_actions"):
        config = load_config(VARIANTS[name][1])
        for key in ("reference_window", "rho", "kappa"):
            assert config[key] == full[key]


def seed_tables():
    full = {0: scores_of([-10.0, -20.0]), 1: scores_of([-30.0, -40.0])}
    return {"full": full, "no_gaps": {0: scores_of([-13.0, -24.0])}}


def test_a_variant_is_compared_with_the_full_model_on_the_same_seeds():
    row = ablation_table(seed_tables(), n_boot = 20).query("group == 'all'").iloc[0]
    assert (row["variant"], row["seeds"]) == ("no_gaps", 1)
    assert row["full_reward"] == pytest.approx(-15.0)                # seed 0 only, not the average of both seeds
    assert row["reward"] == pytest.approx(-18.5)
    assert row["difference"] == pytest.approx(-3.5)
    assert row["verdict"] == "worse"


def test_several_seeds_are_averaged_before_comparing():
    scores = seed_tables()
    scores["no_gaps"][1] = scores_of([-31.0, -40.0])
    row = ablation_table(scores, n_boot = 20).query("group == 'all'").iloc[0]
    assert row["seeds"] == 2
    assert row["difference"] == pytest.approx(-2.0)                  # seed 0 lost 3.5, seed 1 lost 0.5


def test_a_variant_without_a_matching_seed_is_refused():
    scores = seed_tables()
    scores["no_gaps"] = {2: scores_of([-13.0, -24.0])}
    with pytest.raises(ValueError):
        ablation_table(scores, n_boot = 20)
