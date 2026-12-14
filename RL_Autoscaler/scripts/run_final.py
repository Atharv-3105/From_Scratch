import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from baselines.fixed import oracle
from baselines.lookup import SUMS_FILE, LookupTable, load_sums
from baselines.tune import RHOS, build_policy
from features.builder import function_avg_duration
from rl.checkpoint import load_checkpoint
from rl.trace_env import LearnedPolicy
from scripts.compare_val import paired_report
from sim.batch import function_constants
from sim.evaluate import evaluate_cell
from sim.metrics import summarize, summarize_by_group, to_per_function
from traces.demand import subset_demand
from utils.config import load_config

SEEDS = [0, 1, 2]
OUT_DIR = Path("reports/final")
CHOSEN_FILE = "reports/tables/baseline_chosen.csv"
# The result columns that differ from seed to seed
AVERAGED = ["cold_inv", "idle_gbmin", "served", "pool_minutes", "churn", "reversals", "reward",
            "cold_instances", "idle_instances", "starts"]


def mean_of_seeds(tables):
    """
        Average the per-function tables of several seeds into one table.
        Example: a function has reward -10, -12, -14 with seeds 0, 1, 2 -> -12
    """
    # Same order in every table, so row 5 is the same function everywhere
    tables = [table.sort_values("func_id").reset_index(drop = True) for table in tables]
    first = tables[0]
    for table in tables[1:]:
        if not table["func_id"].equals(first["func_id"]):
            raise ValueError("the seeds were scored on different functions")

    # Only the results are averaged: func_id, weight, group, invocations are the same for every seed
    result = first.copy()
    for name in AVERAGED:
        total = sum(table[name] for table in tables)
        result[name] = total / len(tables)
    return result


def make_policies(rho, table, demand, constants, avg_duration):
    """ Every policy we compare at one rho: {name: policy} """
    policies = {"oracle": oracle}

    # 1. The baselines, with the settings chosen on validation
    chosen = pd.read_csv(CHOSEN_FILE)
    for _, row in chosen[chosen["rho"] == rho].iterrows():
        params = json.loads(row["params"])
        if row["method"] == "lookup":
            policies["lookup"] = LookupTable(table, demand, constants, avg_duration, load_sums(SUMS_FILE), **params)
        else:
            policies[row["method"]] = build_policy(row["method"], params, table, demand)

    # 2. One PPO policy per seed. Always the last checkpoint, never best.pt
    for seed in SEEDS:
        model, _, norm, _, _ = load_checkpoint(f"runs/rho{rho}_seed{seed}/ckpt_100.pt")
        policies[f"ppo_seed{seed}"] = LearnedPolicy(model, norm, table, demand, constants, avg_duration)
    return policies


def score_cell(cell):
    """ Run every policy on one cell. Returns one row per (rho, policy, function) """
    table, demand = subset_demand("data/processed")
    counts = np.load("data/processed/subset_minutes.npy", mmap_mode = "r")
    sim_config = load_config("configs/sim.yaml")
    splits = load_config("configs/splits.yaml")
    constants = function_constants(table, demand, splits["days"]["train"])
    avg_duration = function_avg_duration(table, splits["days"]["train"])

    parts = []
    for rho in RHOS:
        sim_config["rho"] = rho
        policies = make_policies(rho, table, demand, constants, avg_duration)
        for name, policy in policies.items():
            episodes = evaluate_cell(policy, cell, table, demand, counts, splits, constants, sim_config, batch_size = 256)
            result = to_per_function(episodes)
            result["rho"] = rho
            result["policy"] = name
            parts.append(result)
            print(f"rho {rho} {name}: {summarize(result)['reward_per_day']:.2f}", flush = True)
    return pd.concat(parts, ignore_index = True)


def make_report(scores, n_boot = 1000):
    """ From the saved scores: (metrics with CIs, PPO minus every baseline, spread over the seeds) """
    metrics, versus, seeds = {}, {}, []

    for rho, at_rho in scores.groupby("rho"):
        # {"hybrid": its rows, "ppo_seed0": its rows, ...}
        tables = {name: part for name, part in at_rho.groupby("policy")}

        # Take the three seeds out and average them into one "ppo"
        seed_names = [name for name in tables if name.startswith("ppo_seed")]
        seed_tables = [tables.pop(name) for name in seed_names]
        ppo = mean_of_seeds(seed_tables)

        # How far apart were the seeds?  ddof = 1: the usual SD for a small sample
        rewards = [summarize(part)["reward_per_day"] for part in seed_tables]
        seeds.append({"rho": rho, "mean": np.mean(rewards), "sd": np.std(rewards, ddof = 1),
                      "worst": min(rewards), "best": max(rewards)})

        # The 8 metrics of every policy with a CI, overall and per group
        metrics[(rho, "ppo")] = summarize_by_group(ppo, n_boot)
        for name, part in tables.items():
            metrics[(rho, name)] = summarize_by_group(part, n_boot)

        # PPO minus each baseline. The oracle sees the future, so it is not an opponent
        opponents = {name: part for name, part in tables.items() if name != "oracle"}
        versus[rho] = paired_report(ppo, opponents, n_boot)

    # concat of a dict adds its keys as index levels; reset_index turns them into normal columns
    metrics = pd.concat(metrics, names = ["rho", "policy", "group", "metric"]).reset_index()
    versus = pd.concat(versus, names = ["rho"]).reset_index(level = "rho")
    return metrics, versus, pd.DataFrame(seeds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required = True, choices = ["val", "test_days", "test_functions", "test_both"])
    args = parser.parse_args()
    OUT_DIR.mkdir(parents = True, exist_ok = True)

    # A cell is scored one time. Running again only rebuilds the report from the saved scores
    scores_file = OUT_DIR / f"{args.cell}_scores.parquet"
    if scores_file.exists():
        print(f"using the saved scores in {scores_file}")
        scores = pd.read_parquet(scores_file)
    else:
        scores = score_cell(args.cell)
        scores.to_parquet(scores_file)

    metrics, versus, seeds = make_report(scores)
    metrics.to_csv(OUT_DIR / f"{args.cell}_metrics.csv", index = False)
    versus.to_csv(OUT_DIR / f"{args.cell}_versus.csv", index = False)
    seeds.to_csv(OUT_DIR / f"{args.cell}_seeds.csv", index = False)

    print(seeds.round(2).to_string(index = False))
    print(versus[versus["group"] == "all"].round(1).to_string(index = False))


if __name__ == "__main__":
    main()