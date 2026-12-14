import numpy as np
import torch
from rl.networks import ActorCritic
from rl.normalize import RunningNorm
from rl.ppo import PPOConfig
from rl.sanity_check import OBS_DIM, SanityEnv, action_rewards, load_sim_config
from rl.trainer import evaluate, train, warm_up_norm


def test_action_rewards_match_the_real_env():
    config = load_sim_config(kappa = 0.0)
    env = SanityEnv(config, n_episodes = 5, length = 60, seed = 3)
    env.reset()
    table = action_rewards(env)                                   # (actions, N, T)
    actions = table.argmax(axis = 0)                              # best action per episode and minute
    total = np.zeros(5)
    for t in range(60):
        _, reward, _, _ = env.step(actions[:, t])
        total += reward
    assert np.allclose(total, table.max(axis = 0).sum(axis = 1))


def test_observation_has_no_lookahead():
    """ Changing a FUTURE minute of demand must not change the observation of an earlier minute """
    config = load_sim_config(kappa = 0.0)
    env = SanityEnv(config, n_episodes = 2, length = 30, seed = 4)
    env.reset()
    base = env.static.copy()
    demand = env.env.demand.copy()
    demand[:, 20] += 7
    env.env.reset(demand, scale = env.env.scale)
    changed = env._static_features(demand, env.env.scale)
    assert np.allclose(base[:, :20], changed[:, :20])


def test_ppo_learns_the_sinusoid_world():
    """ Slow (~80 s). Closes most of the gap between the best fixed action and the per-minute oracle. """
    config = load_sim_config(kappa = 0.0)
    ref = SanityEnv(config, 32, 240, seed = 123)
    ref.reset()
    table = action_rewards(ref)
    oracle = table.max(axis = 0).sum(axis = 1).mean()
    fixed = table.sum(axis = 2).mean(axis = 1).max()

    torch.manual_seed(0)
    env = SanityEnv(config, 32, 240, seed = 0)
    model, norm = ActorCritic(OBS_DIM, env.n_actions), RunningNorm(OBS_DIM)
    cfg = PPOConfig(seed = 0, minibatch_size = 512, lr = 1e-3, gamma = 0.9)
    warm_up_norm(env, norm, steps = 240)
    history = train(env, model, norm, cfg, iterations = 150, steps = 240)

    got = evaluate(SanityEnv(config, 32, 240, seed = 123), model, norm).mean()
    assert (got - fixed) / (oracle - fixed) > 0.8
    assert history[-1]["entropy"] < history[0]["entropy"]          # the policy became more decisive
    assert history[-1]["explained_variance"] > 0.5                # the critic learned something real