import numpy as np
import pandas as pd
import pytest

from baselines.lookup import QUESTIONS, SHAPE, LookupTable, best_actions, boxes_for, fit_sums
from baselines.tune import BUDGET
from scripts.run_lookup import make_settings
from sim.batch import function_constants
from sim.evaluate import evaluate_policy
from sim.vec_env import VecWarmPoolEnv
from utils.config import load_config

MINUTES = 1440
CONFIG = {**load_config("configs/sim.yaml"), "rho": 10, "kappa": 0.0}


def make_world(every=30):
    """ Two functions called once every `every` minutes, on days 1-3 """
    table = pd.DataFrame([{"func_id": f, "day": d, "weight": 1.0 + f, "mem_mb": 128.0, "Trigger": "timer",
                           "group": "periodic", "split": "train"} for f in (0, 1) for d in (1, 2, 3)])
    demand = np.zeros((6, MINUTES), dtype=np.int32)
    demand[:, ::every] = 1
    constants = function_constants(table, demand, [1, 2, 3])
    return table, demand, constants, pd.Series([100.0, 100.0], index=[0, 1])


def fitted(rho, use=QUESTIONS, min_minutes=0, rows=None):
    world = make_world()
    sums = fit_sums(world[0], world[1], np.arange(6) if rows is None else rows, world[2], world[3], CONFIG)
    return world, sums, LookupTable(*world, sums, rho, use, min_minutes)


def test_sums_match_playing_each_action_in_the_environment():
    table, demand, constants, duration = make_world(every=7)
    demand = demand * np.random.default_rng(0).integers(1, 5, demand.shape)
    constants = function_constants(table, demand, [1, 2, 3])
    sums = fit_sums(table, demand, np.arange(6), constants, duration, CONFIG, chunk=4)
    assert sums["minutes"].sum() == pytest.approx(MINUTES * 3 * (1 + 2))
    for action in range(sums["cold"].shape[1]):
        class Always:
            def __call__(self, env):
                return env.pools_for(np.full(env.n_episodes, action))
        result = evaluate_policy(Always(), table, demand, demand, np.arange(6), constants, CONFIG)
        price = result["weight"] / result["scale"]
        for name in ("cold", "idle"):
            assert sums[name][:, action].sum() == pytest.approx((price * result[f"{name}_instances"]).sum())


def test_every_box_gets_its_cheapest_action():
    rng = np.random.default_rng(1)
    sums = {"cold": rng.random((np.prod(SHAPE), 6)), "idle": rng.random((np.prod(SHAPE), 6)), "minutes": np.ones(np.prod(SHAPE))}
    expected = (10 * sums["cold"] + sums["idle"]).argmin(axis=1).reshape(SHAPE)
    np.testing.assert_array_equal(best_actions(sums, 10, QUESTIONS, 0), expected)


def test_unused_questions_do_not_change_the_action_and_thin_boxes_fall_back():
    rng = np.random.default_rng(2)
    sums = {"cold": rng.random((np.prod(SHAPE), 6)), "idle": rng.random((np.prod(SHAPE), 6)), "minutes": np.ones(np.prod(SHAPE))}
    by_ref = best_actions(sums, 10, ["ref"], 0)
    assert all(len(np.unique(by_ref[i])) == 1 for i in range(SHAPE[0]))
    np.testing.assert_array_equal(best_actions(sums, 10, QUESTIONS, 2), by_ref)      # every box is too thin


def test_it_prewarms_a_periodic_function_exactly_in_time():
    world, _, policy = fitted(rho=10)
    result = evaluate_policy(policy, world[0], world[1], world[1], [2, 5], world[2], CONFIG)   # day 3, with history
    assert result["cold_instances"].sum() == 0
    assert result["idle_instances"].max() <= 48                                     # at most once per call


def test_a_higher_rho_never_gives_more_cold_starts():
    cold = []
    for rho in (0.1, 10, 1000):
        world, _, policy = fitted(rho=rho)
        cold.append(evaluate_policy(policy, world[0], world[1], world[1], np.arange(6), world[2], CONFIG)["cold_instances"].sum())
    assert cold[0] >= cold[1] >= cold[2] and cold[0] > cold[2]


def test_only_the_given_rows_are_used_for_fitting():
    table, demand, constants, duration = make_world()
    rows = [0, 1, 2]                                                                 # function 0 only
    before = fit_sums(table, demand, rows, constants, duration, CONFIG)
    changed = demand.copy()
    changed[3:] = 5                                                                  # rewrite function 1
    after = fit_sums(table, changed, rows, constants, duration, CONFIG)
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])


def test_boxes_never_look_at_later_minutes():
    table, demand, constants, duration = make_world()
    changed = demand.copy()
    changed[2, 700:] = 3
    def boxes(d):
        env = VecWarmPoolEnv(CONFIG)
        env.reset(d[[2]])
        return boxes_for(table, d, [2], constants, duration, env.ref[:, :MINUTES])
    np.testing.assert_array_equal(boxes(demand)[:, :, :701], boxes(changed)[:, :, :701])


def test_the_table_gets_the_same_budget_as_every_other_method():
    settings = make_settings()
    assert len(settings) == BUDGET and len({str(s) for s in settings}) == BUDGET
    assert settings[0] == {"use": QUESTIONS, "min_minutes": 1000}
