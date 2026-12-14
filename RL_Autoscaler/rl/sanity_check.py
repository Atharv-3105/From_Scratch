import numpy as np 
import yaml 
from sim.vec_env import VecWarmPoolEnv

OBS_DIM = 8
CYCLES = 5

def load_sim_config(path = "configs/sim.yaml", **overrides):
    with open(path) as h:
        config = yaml.safe_load(h)
    config.update(overrides)
    return config 


def make_sinusoid_demand(n, length, rng):
    """
        Every episode is the SAME wave (5 cycles a day, 70% swing) at a random level of 1-12 instances.
        Demand is therefore a function of (minute, level), both visible to the agent, so a perfect policy exists
        and is learnable. Small levels are on purpose: there, rounding up and the rising/falling part of the wave
        decide whether a little headroom pays off.
    """
    base = rng.integers(1, 13, size = n)
    t = np.arange(length)[None, :]
    wave = base[:, None] * (1 + 0.7 * np.sin(2 * np.pi * CYCLES * t / length))
    return np.maximum(np.round(wave), 0).astype(np.int64), base.astype(np.float64)


class SanityEnv:
    """
        A tiny test world with a KNOWN best answer. Same VecWarmPoolEnv rules, synthetic sinusoid demand,
        kappa = 0 (starting instances is free) so every minute can be judged on its own.
        Follows the env protocol: reset() -> obs (N, D); step(a) -> obs, reward, done, info.
    """

    def __init__(self, config, n_episodes = 32, length = 240, seed = 0):
        self.env = VecWarmPoolEnv(config)
        self.n_actions = self.env.n_actions
        self.n_episodes, self.length = n_episodes, length
        self.rng = np.random.default_rng(seed)

    def reset(self):
        demand, scale = make_sinusoid_demand(self.n_episodes, self.length, self.rng)
        self.env.reset(demand, scale = scale)
        self.static = self._static_features(demand, scale)
        return self._obs()

    def _static_features(self, demand, scale):
        """ Everything that does not depend on the agent's choices, for all minutes at once: (N, T, 6) """
        before = np.concatenate([np.zeros((len(demand), 4), dtype = np.int64), demand], axis = 1)
        last = before[:, 3:3 + self.length]                      # demand of minute t-1
        earlier = before[:, 0:self.length]                       # demand of minute t-4
        angle = 2 * np.pi * CYCLES * np.arange(self.length) / self.length   # where we are inside the wave
        s = scale[:, None]
        wide = lambda row: np.broadcast_to(row, last.shape)
        return np.stack([last / s, self.env.ref[:, :self.length] / s, (last - earlier) / s,
                         wide(np.sin(angle)), wide(np.cos(angle)), wide(np.log(s))], axis = 2)

    def _obs(self):
        e = self.env
        minute = min(e.minute, self.length - 1)
        pool_features = np.stack([e.pool / e.scale, e.pool / np.maximum(e.ref[:, minute], 1)], axis = 1)
        return np.concatenate([self.static[:, minute], pool_features], axis = 1)

    def step(self, actions):
        _, reward, done, info = self.env.step(actions)
        return self._obs(), reward, done, info


def action_rewards(env):
    """
        Reward of EVERY action at EVERY minute, shape (n_actions, N, T). Possible only because the sanity world
        has no start-up cost (kappa = 0), so a minute's reward does not depend on earlier choices.
    """
    e = env.env
    ref = e.ref[:, :env.length]
    demand = e.demand
    out = []
    for a in range(e.n_actions):
        relative = -(-(ref * e.numerator[a]) // e.denominator[a])
        absolute = np.full_like(ref, e.numerator[a] // e.denominator[a])
        pool = np.minimum(relative if e.is_relative[a] else absolute, e.max_pool[:, None])
        cold = np.maximum(demand - pool, 0)
        idle = np.maximum(pool - demand, 0)
        out.append(-(e.rho * cold + idle) / e.scale[:, None])
    return np.stack(out)