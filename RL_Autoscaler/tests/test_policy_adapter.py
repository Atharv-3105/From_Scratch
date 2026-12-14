import numpy as np
import torch
from rl.checkpoint import save_checkpoint
from rl.networks import ActorCritic
from rl.normalize import RunningNorm
from rl.ppo import PPOConfig
from rl.trace_env import OBS_DIM, LearnedPolicy, observation
from scaler.policy_adapter import PolicyAdapter, function_context
from scaler.safety import Limits, ReactiveScaler, SafetyWrapper
from sim.batch import build_batch
from sim.vec_env import VecWarmPoolEnv
from tests.test_trace_env import SIM_CONFIG, make_world


def random_model():
    """ An untrained net barely reacts to its inputs, so its weights are shaken until its choices change often """
    torch.manual_seed(0)
    model, norm = ActorCritic(OBS_DIM, 6), RunningNorm(OBS_DIM)
    norm.update(np.random.default_rng(0).normal(size = (500, OBS_DIM)))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter += 0.3 * torch.randn_like(parameter)
    return model, norm


def play_in_sim(model, norm, world, rows):
    """ The truth from the training side: LearnedPolicy's pools and normalised observations, (rows, minutes) """
    table, demand, constants, avg_duration = world
    env = VecWarmPoolEnv(SIM_CONFIG)
    env.reset(**build_batch(table, demand, rows, constants, SIM_CONFIG["reference_window"]))
    policy = LearnedPolicy(model, norm, table, demand, constants, avg_duration)
    policy.start(env, rows)
    pools, zs = [], []
    for minute in range(env.length):
        zs.append(norm(observation(policy.history, env)))
        _, _, _, info = env.step_pool(policy(env))
        pools.append(info["pool"])
    return np.array(pools).T, np.stack(zs, axis = 1)


def replay(adapter, day_demand, minutes):
    """ Feed one day minute by minute, like the live controller will: decide, then learn this minute's demand """
    pool, pools, zs = 0, [], []
    for minute in range(minutes):
        decision = adapter.decide(pool)
        pool = decision.pool
        pools.append(pool)
        zs.append(decision.z)
        adapter.observe(day_demand[minute])
    return np.array(pools), np.stack(zs)


def test_the_adapter_sees_and_does_exactly_what_the_simulator_does():
    world = make_world()
    table, demand, constants, avg_duration = world
    model, norm = random_model()
    rows = [0, 4, 8]                    # f0 day 1 (no yesterday), f1 day 2, f2 day 3
    sim_pools, sim_z = play_in_sim(model, norm, world, rows)
    assert len(np.unique(sim_pools)) >= 3          # the model changes its mind, so the test means something
    for k, row in enumerate(rows):
        adapter = PolicyAdapter(model, norm, function_context(table, demand, row, constants, avg_duration), SIM_CONFIG)
        pools, zs = replay(adapter, demand[row], demand.shape[1])
        assert np.array_equal(zs, sim_z[k]), f"row {row}: features differ"     # equal, not just close
        assert np.array_equal(pools, sim_pools[k]), f"row {row}: decisions differ"


def test_the_context_does_not_know_today_or_later():
    table, demand, constants, avg_duration = make_world()
    changed = demand.copy()
    changed[[4, 5]] = 7                 # f1 day 2 (today) and day 3 (tomorrow)
    a = function_context(table, demand, 4, constants, avg_duration)
    b = function_context(table, changed, 4, constants, avg_duration)
    assert a.keys() == b.keys()
    for key in a:
        if key == "statics":
            for name in a[key]:
                assert np.array_equal(a[key][name], b[key][name])
        else:
            assert np.array_equal(a[key], b[key]), key


def test_loading_from_a_checkpoint_gives_the_same_decisions(tmp_path):
    table, demand, constants, avg_duration = make_world()
    model, norm = random_model()
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, torch.optim.Adam(model.parameters()), norm, PPOConfig(), iteration = 0)
    context = function_context(table, demand, 4, constants, avg_duration)
    direct, _ = replay(PolicyAdapter(model, norm, context, SIM_CONFIG), demand[4], 60)
    loaded, _ = replay(PolicyAdapter.from_checkpoint(path, context, SIM_CONFIG), demand[4], 60)
    assert np.array_equal(direct, loaded)


def test_the_wrapped_agent_runs_a_whole_day_inside_its_bounds():
    table, demand, constants, avg_duration = make_world()
    model, norm = random_model()
    context = function_context(table, demand, 4, constants, avg_duration)
    limits = Limits(max_pool = 8, min_pool = 1)
    wrapper = SafetyWrapper(PolicyAdapter(model, norm, context, SIM_CONFIG), ReactiveScaler(), limits)
    pool = 1
    for minute in range(demand.shape[1]):
        pool = wrapper.decide(pool).pool
        assert 1 <= pool <= 8
        wrapper.observe(demand[4, minute])