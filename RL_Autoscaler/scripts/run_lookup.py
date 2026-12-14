import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from baselines.lookup import QUESTIONS, SUMS_FILE, LookupTable, fit_sums
from baselines.tune import BUDGET, RHOS
from features.builder import function_avg_duration
from sim.batch import function_constants
from sim.evaluate import evaluate_cell
from sim.metrics import reward_at, summarize, to_per_function
from traces.demand import subset_demand
from traces.splits import cell_mask
from utils.config import load_config

TABLE_DIR = Path("reports/tables")


def make_settings(seed = 0, budget = BUDGET):
    """ The default (all questions) plus random ones, as many as every other method gets """
    subsets = [["ref", *rest] for size in range(1, 5) for rest in itertools.combinations(QUESTIONS[1:], size)]
    everything = [{"use": use, "min_minutes": m} for use in subsets for m in (0, 1000, 10000)]
    default = {"use": QUESTIONS, "min_minutes": 1000}
    others = [setting for setting in everything if setting != default]
    picked = sorted(np.random.default_rng(seed).choice(len(others), size = budget - 1, replace = False))
    return [default] + [others[i] for i in picked]


def main():
    sim_config, splits = load_config("configs/sim.yaml"), load_config("configs/splits.yaml")
    table, demand = subset_demand("data/processed")
    counts = np.load("data/processed/subset_minutes.npy", mmap_mode = "r")
    constants = function_constants(table, demand, splits["days"]["train"])
    avg_duration = function_avg_duration(table, splits["days"]["train"])

    #Fitted on the train cell only, the same function-days PPO trains on
    train_rows = np.flatnonzero(cell_mask(table, "train", splits).to_numpy())
    sums = fit_sums(table, demand, train_rows, constants, avg_duration, sim_config)
    np.savez(SUMS_FILE, **sums)

    rows = []
    for rho in RHOS:
        for setting in make_settings():
            policy = LookupTable(table, demand, constants, avg_duration, sums, rho, **setting)
            result = to_per_function(evaluate_cell(policy, "val", table, demand, counts, splits, constants, sim_config))
            rows.append({"rho": rho, "method": "lookup", "cell": "val", "params": json.dumps({"rho": rho, **setting}), **summarize(result),
                         **{f"reward_rho{r}": reward_at(result, r, sim_config["kappa"]) for r in RHOS}})
            print(rho, setting, round(rows[-1][f"reward_rho{rho}"], 1), flush = True)
    sweep = pd.DataFrame(rows)
    sweep.to_csv(TABLE_DIR / "lookup_sweep.csv", index = False)

    #The best setting per rho joins the other chosen baselines
    best = pd.concat([part.loc[[part[f"reward_rho{rho}"].idxmax()]] for rho, part in sweep.groupby("rho")])
    chosen = pd.read_csv(TABLE_DIR / "baseline_chosen.csv")
    chosen = pd.concat([chosen[chosen["method"] != "lookup"], best], ignore_index = True)
    chosen.to_csv(TABLE_DIR / "baseline_chosen.csv", index = False)
    print(chosen[chosen["method"] == "lookup"][["rho", "params"]].to_string())


if __name__ == "__main__":
    main()