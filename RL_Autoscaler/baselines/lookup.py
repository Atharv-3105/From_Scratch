from functools import lru_cache 
from pathlib import Path 
import numpy as np 
from features.builder import episode_inputs 
from features.gaps import gap_features, gap_histograms 
from sim.batch import build_batch 
from sim.vec_env import VecWarmPoolEnv

SUMS_FILE = Path("data/processed/lookup_sums.npz")

EDGES = {
    "ref": [1, 2, 4],   #Busiest of the last 5 minutes
    "since": [2, 3, 4, 5, 6, 8, 11, 16, 21, 31, 61, 121, 241], #Minutes since the last call
    "call_now":[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7],
    "call_soon": [0.02, 0.05, 0.1, 0.2, 0.4, 0.7],   #a call within 5 minutes
    "busy_hour": [1, 2, 5, 12, 30], #busy minutes in the last hour
}

QUESTIONS = list(EDGES)
SHAPE = tuple(len(edges) + 1 for edges in EDGES.values())

def boxes_for(table, demand, rows, constants, avg_duration, ref):
    """ 
        The function which tells the box number of every questsion for every minute: (questions, episodes, minutess)
    """
    inputs = episode_inputs(table, demand, rows, constants, avg_duration)
    gaps = gap_features(gap_histograms(table, demand, rows), inputs["demand"], inputs["yesterday"])
    width = demand.shape[1]
    history = np.concatenate([inputs["yesterday"], inputs["demand"]], axis = 1)
    now = width + np.arange(width)
    last = np.maximum.accumulate(np.where(history > 0, np.arange(2 * width), -1), axis = 1)[:, now - 1]
    values = {
        "ref": ref, 
        "since": np.where(last < 0, width, now - last),
        "call_now": gaps[:, :, 0],
        "call_soon": gaps[:, :, 1],
        "busy_hour": np.rint(gaps[:, :, 6] * 60)
    }
    return np.stack([np.searchsorted(EDGES[name], values[name], side = "right") for name in QUESTIONS])

def fit_sums(table, demand, rows, constants, avg_duration, sim_config, chunk = 400):
    """ 
        The "training" walk over all train days and for every box what each of the 6 actions would have cost there.
        cold[box, action] = total cold instances, idle[box, action] = total idle instances
    """
    env = VecWarmPoolEnv(sim_config)
    n_boxes = int(np.prod(SHAPE))
    cold, idle = np.zeros((n_boxes, env.n_actions)), np.zeros((n_boxes, env.n_actions))
    minutes = np.zeros(n_boxes)
    
    for begin in range(0, len(rows), chunk):
        part = rows[begin : begin + chunk]
        batch = build_batch(table, demand, part, constants, window = sim_config["reference_window"])
        env.reset(**batch)
        ref = env.ref[:, :env.length]
        
        #Which box is each minute in? ravel_multi_index turns the 5 range numbers into ONE box number
        box = np.ravel_multi_index(boxes_for(table, demand, part, constants, avg_duration, ref), SHAPE).ravel()
        
        #Every minute of the episode counts with that function's weight; costs are also divided by its scale, exactly like the reward
        weight = table["weight"].to_numpy()[part]
        weight_per_minute = np.repeat(weight, env.length)
        price_per_minute = np.repeat(weight/batch["scale"], env.length)
        
        #bincount(box, values) = "for each box, add up the values of its minutes"
        
        minutes += np.bincount(box, weight_per_minute, n_boxes)
        for action in range(env.n_actions):
            #the pool this action gives at every minute
            pool = np.empty_like(ref)
            for t in range(env.length):
                env.minute = t
                pool[:, t] = env.pools_for(np.full(len(part), action))
            
            too_few = np.maximum(batch["demand"] - pool, 0).ravel()
            too_many = np.maximum(pool - batch["demand"], 0).ravel()
            
            cold[:, action] += np.bincount(box, price_per_minute * too_few, n_boxes)
            idle[:, action] += np.bincount(box, price_per_minute * too_many, n_boxes)
            
    return {"cold": cold, "idle": idle, "minutes": minutes}


def best_actions(sums, rho, use, min_minutes):
    """ 
        The cheapest action for every box,
    """
    cost = rho * sums["cold"] + sums["idle"]  #Get what each action cost in each box
    #back to one axis per question, actions last
    cost = cost.reshape(*SHAPE, -1)
    
    minutes = sums["minutes"].reshape(SHAPE)
    
    def cheapest(questions):
        ignored = tuple(i for i, name in enumerate(QUESTIONS) if name not in questions)
        total_cost = cost.sum(axis = ignored, keepdims = True)
        total_minutes = minutes.sum(axis = ignored, keepdims = True)
        action = total_cost.argmin(axis = -1)  #argmin = the position of the smallest cost
        
        return np.broadcast_to(action, SHAPE), np.broadcast_to(total_minutes, SHAPE)
    
    
    action, seen = cheapest(use)
    simple_action, _ = cheapest(["ref"])
    return np.where(seen >= min_minutes, action, simple_action)

@lru_cache(maxsize = 1)
def load_sums(path):
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}
    
    
class LookupTable:
    """ 
        Policy: Find the box of this minute, play that box's cheapest action. No learning, Only for comparison
    """
    def __init__(self, table, demand, constants, avg_duration, sums, rho, use, min_minutes):
        self.table=  table
        self.demand = demand 
        self.constants = constants
        self.avg_duration = avg_duration
        self.actions = best_actions(sums, rho, use, min_minutes)
        
    def start(self, env, rows):
        #LookUp the action of every minute of the day
        ref = env.ref[:, :env.length]
        ranges = boxes_for(self.table, self.demand, rows, self.constants, self.avg_duration, ref)
        self.chosen = self.actions[tuple(ranges)]
        
    def __call__(self, env):
        return env.pools_for(self.chosen[:, env.minute])
                 