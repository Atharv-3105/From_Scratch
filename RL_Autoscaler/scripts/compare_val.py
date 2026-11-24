import argparse 
import numpy as np 
import pandas as pd 
from pathlib import Path 
from features.builder import function_avg_duration
from rl.checkpoint import load_checkpoint
from rl.trace_env import LearnedPolicy
from sim.batch import function_constants
from sim.evaluate import evaluate_cell
from sim.metrics import summarize, to_per_function
from traces.demand import subset_demand 
from utils.config import load_config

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
    constants = function_constants(table, demand, splits["day"]["train"])
    avg_duration = function_avg_duration(table, splits["days"]["train"])
    
    model, _, norm, _, iteration = load_checkpoint(args.checkpoint)
    policy = LearnedPolicy(model, norm, table, demand, constants, avg_duration)
    agent = summarize(to_per_function(evaluate_cell(policy, "val", table, demand, counts, splits, constants, sim_config, batch_size = 256)))
    rho = int(args.rho) if float(args.rho).is_integer() else args.rho 
    chosen = pd.read_csv(args.baselines)
    chosen = chosen[chosen["rho"] == rho].set_index("method")
    columns = {f"reward_rho{rho}": "reward_per_day", "cold_pct_mean": "cold_pct_mean", "cold_pct_pooled": "cold_pct_pooled", "waste_gbmin_per_day": "waste_gbmin_per_day"}
    report = chosen[list(columns)].rename(columns = columns)
    report.loc[f"ppo (it {iteration})"] = [agent[name] for name in columns.values()]
    print(report.sort_values("reward_per_day", ascending = False).round(2).to_string())
    
if __name__ == "__main__":
    main()