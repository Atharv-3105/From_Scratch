import numpy as np 
import torch 
from features.builder import N_MIN, episode_inputs, pool_features, precompute_history_features
from features.gaps import gap_features, gap_histograms 
from rl.checkpoint import load_checkpoint 
from scaler.interface import Decision
from sim.env import parse_actions, pool_for_action 


def function_context(table, demand, row, constants, avg_duration):
    """ 
        Everything known about one function-day BEFORE it starts, Today's demand is NOT counted before-hand: the adapter learns it minute by minute through the observe()
    """
    inputs = episode_inputs(table, demand, [row], constants, avg_duration)
    func_id = table["func_id"].to_numpy()[row]
    return {
        "yesterday": inputs["yesterday"],
        "has_yesterday": inputs["has_yesterday"],
        "day": inputs["days"],
        "statics": inputs["statics"],
        "gap_histogram": gap_histograms(table, demand, [row]),
        "max_pool": int(constants.loc[func_id, "max_pool"]),
        "scale": float(constants.loc[func_id, "scale"]),
    }
    
class PolicyAdapter:
    """ 
        The trained agent as an Autoscaler for ONE function-day
        It computes its features with the SAME functions as training, so live and simulator cannot drift apart
    """
    def __init__(self, model, norm, context, sim_config):
        self.model = model 
        self.norm = norm 
        self.context = context 
        self.actions = parse_actions(sim_config["actions"])
        self.window = sim_config["reference_window"]
        self.today = []
        
    @classmethod 
    def from_checkpoint(cls, path, context, sim_config):
        model, _, norm, _, _ = load_checkpoint(path)
        return cls(model, norm, context, sim_config)
    
    def observe(self, demand):
        self.today.append(int(demand))
        
    def features(self):
        """ 
            The 26 history + 8 gap features of the current minute
            NOTE: we pad the today's future minutes so that result in grounded
            The features of minute t only use minutes before t, so the zeros in the future change nothing 
        """
        minute = len(self.today)
        day = np.zeros((1, N_MIN), dtype = np.int64)
        day[0, :minute] = self.today 
        c = self.context 
        history = precompute_history_features(day, c["yesterday"],c["has_yesterday"], c["day"], c["statics"], dtype = np.float32)
        gaps = gap_features(c["gap_histogram"], day, c["yesterday"])
        return np.concatenate([history[0, minute], gaps[0, minute]])
    
    
    def ref_demand(self):
        """ 
            R = the biggest demand of the last 5 mintues
            Early in the day those come partly from yesterday 
        """
        yesterday_end = list(self.context["yesterday"][0, -self.window:])
        recent = yesterday_end + self.today 
        return int(max(recent[-self.window:]))
    
    @torch.no_grad()
    def decide(self, pool):
        if len(self.today) >= N_MIN:
            raise RuntimeError("the day is over: make a new adapter with the next day's context")
        ref = self.ref_demand()
        pool_part = pool_features(pool, ref, self.context["scale"])
        obs = np.concatenate([self.features(), pool_part])
        
        z = self.norm(obs[None])
        action, _, _ = self.model.act(torch.as_tensor(z, dtype = torch.float32), greedy = True)
        new_pool = pool_for_action(int(action[0]), ref, self.context["max_pool"], self.actions)
        return Decision(new_pool, [], z[0])