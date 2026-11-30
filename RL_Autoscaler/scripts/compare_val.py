import argparse 
import json 
import numpy as np 
import pandas as pd 
from pathlib import Path 
from baselines.tune import build_policy 
from baselines.lookup import SUMS_FILE, LookupTable, load_sums 
from features.builder import function_avg_duration
from rl.checkpoint import load_checkpoint
from rl.trace_env import LearnedPolicy
from sim.batch import function_constants
from sim.evaluate import evaluate_cell
from sim.metrics import summarize, to_per_function, paired_bootstrap
from traces.demand import subset_demand 
from utils.config import load_config

SHOWN = ["reward_per_day", "cold_pct_mean", "cold_pct_pooled", "waste_gbmin_per_day", "flaps_per_hour"]

def paired_report(agent, others, n_boot = 1000):
    """ 
        Agent minus every baseline in reward per day: overall and per-group with a paired CI
        agent: per-function table, others: {name: per-function table}
    """
    rows = []
    for name, other in others.items():
        for group in ["all"] + sorted(agent["group"].unique()):
            a = agent if group == "all" else agent[agent["group"] == group]
            b = other if group == "all" else other[other["group"] == group]
            gap = paired_bootstrap(a, b, n_boot = n_boot).loc["reward_per_day"]
            verdict = "better" if gap["low"] > 0 else "worse" if gap["high"] < 0 else "tie"
            
            rows.append({"versus": name, "group": group, **gap, "verdict": verdict})
            
    return pd.DataFrame(rows)

 

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--rho", type = float, default = 10)
    parser.add_argument("--data-dir", default = "data/processed")
    parser.add_argument("--baselines", default = "reports/tables/baseline_chosen.csv")
    args = parser.parse_args()
    
    sim_config = load_config("configs/sim.yaml")
    sim_config["rho"] = args.rho 
    splits = load_config("configs/splits.yaml")
    table, demand = subset_demand(args.data_dir)
    counts = np.load(Path(args.data_dir) / "subset_minutes.npy", mmap_mode = "r")
    constants = function_constants(table, demand, splits["days"]["train"])
    avg_duration = function_avg_duration(table, splits["days"]["train"])
    
    
    def score(policy):
        return to_per_function(evaluate_cell(policy, "val", table, demand, counts, splits, constants, sim_config, batch_size = 256))

    chosen = pd.read_csv(args.baselines)
    chosen = chosen[chosen["rho"] == args.rho]
    if chosen.empty:
        raise ValueError(f"no turned baselines for rho = {args.rho:g} in {args.baselines}")
    
    others = {}
    for _, row in chosen.iterrows():
        params = json.loads(row["params"])
        if row["method"] == "lookup":
            policy = LookupTable(table, demand, constants, avg_duration, load_sums(SUMS_FILE), **params)
        else:
            policy = build_policy(row["method"], params, table, demand)
    
        others[row["method"]] = score(policy)
        
    model, _, norm, _, iteration = load_checkpoint(args.checkpoint)
    agent = score(LearnedPolicy(model, norm, table, demand, constants, avg_duration))
    
    report = {f"ppo (it {iteration})": summarize(agent)}
    report.update({name: summarize(other) for name, other in others.items()})
    report = pd.DataFrame(report).T[SHOWN]
    print(report.sort_values("reward_per_day", ascending = False).round(2).to_string())
    print("Reward/day, PPO minus Baseline (positive = PPO better), 95% paired CI over functions:")
    print(paired_report(agent,others).round(1).to_string(index = False))
if __name__ == "__main__":
    main()