import numpy as np
import pandas as pd
import torch
from features.builder import full_observation, history_features
from features.gaps import gap_features, gap_histograms
from rl.networks import ActorCritic
from rl.normalize import RunningNorm
from rl.trace_env import OBS_DIM, LearnedPolicy, TraceEnv
from rl.trainer import evaluate
from sim.batch import function_constants
from sim.evaluate import evaluate_policy

SIM_CONFIG = {
    "reference_window": 5, "rho": 10, "kappa": 0.1,
    "actions": [["absolute", 0], ["absolute", 1], ["relative", "1/2"],
                ["relative", "1"], ["relative", "3/2"], ["relative", "2"]],
}
MINUTES = 1440


def make_world():
    """ 3 functions x 3 days (days 1-3), random small demand, different weights, triggers and memory """
    rng = np.random.default_rng(0)
    rows = []
    for func_id, (weight, trigger, mem) in enumerate([(1.0, "http", 128), (5.0, "timer", 512), (0.0, "queue", 256)]):
        for day in (1, 2, 3):
            rows.append({"func_id": f"f{func_id}", "day": day, "weight": weight, "Trigger": trigger,
                         "mem_mb": mem, "group": "g", "split": "train"})
    table = pd.DataFrame(rows)
    demand = (rng.random((len(table), MINUTES)) < 0.2).astype(np.int32) * rng.integers(1, 6, (len(table), MINUTES))
    constants = function_constants(table, demand, [1, 2, 3])
    avg_duration = pd.Series([100.0, 250.0, 50.0], index = ["f0", "f1", "f2"])
    return table, demand.astype(np.int32), constants, avg_duration


def make_env(rows = None, **kwargs):
    table, demand, constants, avg_duration = make_world()
    rows = np.arange(len(table)) if rows is None else np.asarray(rows)
    return TraceEnv(table, demand, rows, constants, avg_duration, SIM_CONFIG, **kwargs), table, demand, constants, avg_duration


def test_observation_matches_the_reference_feature_functions():
    env, table, demand, constants, avg_duration = make_env(rows = [4, 7], fixed = True)   # f1 day 2, f2 day 2
    obs = env.reset()
    assert obs.shape == (2, OBS_DIM)
    for minute in (0, 1, 50):
        for _ in range(minute - env.env.minute):
            obs, _, _, _ = env.step(np.array([3, 5]))
        for k, row in enumerate(env.chosen):
            func = table["func_id"][row]
            statics = {"mem_mb": table["mem_mb"][row], "avg_dur_ms": avg_duration[func],
                       "scale": constants.loc[func, "scale"], "trigger": table["Trigger"][row]}
            before = np.nonzero((table["func_id"] == func) & (table["day"] == table["day"][row] - 1))[0][0]
            history = history_features(demand[row, :minute], demand[before], True, table["day"][row], statics)
            gaps = gap_features(gap_histograms(table, demand, [row]), demand[[row]], demand[[before]])[0, minute]
            expected = full_observation(np.concatenate([history, gaps]), env.env.pool[k], env.env.ref[k, minute], statics["scale"])
            assert np.allclose(obs[k], expected, atol = 1e-4)


def test_training_sampling_follows_the_weights():
    env, *_ = make_env(n_episodes = 4000, seed = 1)
    env.reset()
    drawn = pd.Series(env.table["func_id"].to_numpy()[env.chosen]).value_counts(normalize = True)
    assert drawn.get("f2", 0) == 0                        # weight 0 is never drawn
    assert abs(drawn["f1"] - 5 / 6) < 0.03 and abs(drawn["f0"] - 1 / 6) < 0.03


def test_every_reset_draws_new_function_days_but_same_seed_repeats():
    a, *_ = make_env(n_episodes = 6, seed = 5)
    b, *_ = make_env(n_episodes = 6, seed = 5)
    a.reset(); first = a.chosen.copy(); a.reset()
    b.reset()
    assert np.array_equal(first, b.chosen) and not np.array_equal(first, a.chosen)


def test_greedy_rollout_equals_the_evaluation_harness_on_the_same_rows():
    """ Training env and the baseline harness must agree, or trained-vs-baseline numbers would not be comparable """
    rows = [0, 1, 4, 5, 8]
    env, table, demand, constants, avg_duration = make_env(rows = rows, fixed = True)
    torch.manual_seed(0)
    model, norm = ActorCritic(OBS_DIM, 6), RunningNorm(OBS_DIM)
    norm.update(np.random.default_rng(0).normal(size = (500, OBS_DIM)))   # a non-trivial normaliser

    from_env = evaluate(env, model, norm)
    policy = LearnedPolicy(model, norm, table, demand, constants, avg_duration)
    counts = demand.astype(np.uint32)
    result = evaluate_policy(policy, table, demand, counts, rows, constants, SIM_CONFIG, batch_size = 2)
    assert np.allclose(from_env, result["reward"].to_numpy())


def test_pools_for_matches_step():
    from sim.vec_env import VecWarmPoolEnv
    a, b = VecWarmPoolEnv(SIM_CONFIG), VecWarmPoolEnv(SIM_CONFIG)
    demand = np.random.default_rng(3).integers(0, 9, (4, 30))
    a.reset(demand, scale = 2.0, max_pool = 12)
    b.reset(demand, scale = 2.0, max_pool = 12)
    for t in range(30):
        actions = np.random.default_rng(t).integers(0, 6, 4)
        _, ra, _, info_a = a.step(actions)
        _, rb, _, info_b = b.step_pool(b.pools_for(actions))
        assert np.array_equal(info_a["pool"], info_b["pool"]) and np.allclose(ra, rb)