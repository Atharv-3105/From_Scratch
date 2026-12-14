import numpy as np 
import torch 
from features.builder import episode_inputs, pool_features, precompute_history_features 
from features.gaps import GAP_FEATURE_NAMES, gap_features, gap_histograms
from sim.batch import build_batch 
from sim.vec_env import VecWarmPoolEnv


OBS_DIM = 28 + len(GAP_FEATURE_NAMES) #26 history features + 2 pool features + 8 gap features 

def history_for(table, demand, rows, constants, avg_duration, hide_gaps = False):
    """
        the 26 history features of every minute for the chosen function-days
    """
    inputs = episode_inputs(table, demand, rows, constants, avg_duration)
    history = precompute_history_features(inputs["demand"], inputs["yesterday"], inputs["has_yesterday"], inputs["days"], inputs["statics"], dtype = np.float32)
    gaps = gap_features(gap_histograms(table, demand, rows), inputs["demand"], inputs["yesterday"])
    if hide_gaps:
        gaps = np.zeros_like(gaps)   # ablation: same number of features, but no information in these 8
    
    return np.concatenate([history, gaps], axis = 2)


def observation(history, env):
    """ 
        What the agent sees before deciding which action to take(env's current minute): history features + the two pool features
    """
    minute = min(env.minute, history.shape[1] - 1)
    pool = pool_features(env.pool, env.ref[:, minute], env.scale)
    return np.concatenate([history[:, minute], pool], axis = 1)


class TraceEnv:
    def __init__(self, table, demand, rows, constants, avg_duration, sim_config, n_episodes = 256, seed = 0, fixed = False, hide_gaps = False):
        self.table, self.demand, self.constants, self.avg_duration = table, demand, constants, avg_duration 
        self.hide_gaps = hide_gaps
        self.window = sim_config["reference_window"]
        self.rows = np.asarray(rows)
        weight = table["weight"].to_numpy(dtype = np.float64)[self.rows]
        self.probability = weight / weight.sum()
        
        self.env = VecWarmPoolEnv(sim_config)
        self.n_actions = self.env.n_actions 
        self.length = demand.shape[1]
        self.fixed = fixed 
        self.n_episodes = len(self.rows) if fixed else n_episodes 
        self.rng = np.random.default_rng(seed)
    
    def reset(self):
        if self.fixed:
            chosen = self.rows 
        
        else:
            chosen = self.rng.choice(self.rows, size = self.n_episodes, replace = True, p = self.probability)
        
        self.chosen = chosen 
        self.env.reset(**build_batch(self.table, self.demand, chosen, self.constants, self.window))
        self.history = history_for(self.table, self.demand, chosen, self.constants, self.avg_duration, self.hide_gaps)
        return observation(self.history, self.env)
    
    def step(self, actions):
        _, reward, done, info = self.env.step(actions)
        return observation(self.history, self.env), reward, done, info 
    

class LearnedPolicy:
    """ 
        A trained model which acts as the baseline:
        This lets the SAME eval harness score it exactly like the baselines
    """
    def __init__(self, model, norm, table, demand, constants, avg_duration, greedy = True, hide_gaps = False):
        self.hide_gaps = hide_gaps
        self.model, self.norm, self.greedy = model, norm, greedy 
        self.table, self.demand, self.constants, self.avg_duration = table, demand, constants, avg_duration 
        
    def start(self, env, rows):
        self.history = history_for(self.table, self.demand, rows, self.constants, self.avg_duration, self.hide_gaps)
    
    @torch.no_grad()
    def __call__(self, env):
        obs = torch.as_tensor(self.norm(observation(self.history, env)), dtype = torch.float32)
        action, _, _ = self.model.act(obs, greedy = self.greedy)
        return env.pools_for(action.numpy())
        