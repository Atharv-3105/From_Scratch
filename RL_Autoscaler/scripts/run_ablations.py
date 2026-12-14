from pathlib import Path
import numpy as np
import pandas as pd
from features.builder import function_avg_duration
from rl.checkpoint import load_checkpoint
from rl.trace_env import LearnedPolicy
from scripts.compare_val import paired_report
from scripts.run_final import SEEDS, mean_of_seeds
from sim.batch import function_constants
from sim.evaluate import evaluate_cell
from sim.metrics import summarize, to_per_function
from traces.demand import subset_demand
from utils.config import load_config

RHO = 30
OUT_FILE = Path("docs/ablations_val.csv")
# name: (folder of the runs, simulator config, are the gap features hidden?)
VARIANTS = {
    "full": ("runs/rho30", "configs/sim.yaml", False),
    "gamma0": ("runs/ablate_gamma0", "configs/sim.yaml", False),
    "gamma099": ("runs/ablate_gamma099", "configs/sim.yaml", False),
    "no_gaps": ("runs/ablate_no_gaps", "configs/sim.yaml", True),
    "relative_only": ("runs/ablate_relative_only", "configs/sim_relative_only.yaml", False),
    "more_actions": ("runs/ablate_more_actions", "configs/sim_more_actions.yaml", False),
}


def ablation_table(scores, n_boot = 1000):
    """
        scores: {variant: {seed: per-function table}}
        Every variant minus the full model, overall and per group (negative = the variant is worse).
        Example: the variant has only seed 0 -> it is compared with the full model's seed 0, not with its 3-seed average
    """
    reports = []
    for name, tables in scores.items():
        if name == "full":
            continue
        seeds = [seed for seed in tables if seed in scores["full"]]
        if not seeds:
            raise ValueError(f"{name} has no seed in common with the full model")

        variant = mean_of_seeds([tables[seed] for seed in seeds])
        full = mean_of_seeds([scores["full"][seed] for seed in seeds])
        report = paired_report(variant, {"full": full}, n_boot)
        report.insert(0, "variant", name)
        report.insert(1, "seeds", len(seeds))

        # The two rewards that the difference is made of
        for column, table in [("reward", variant), ("full_reward", full)]:
            overall = {"all": summarize(table)["reward_per_day"]}
            by_group = {group: summarize(part)["reward_per_day"] for group, part in table.groupby("group")}
            report[column] = report["group"].map({**overall, **by_group})
        reports.append(report.drop(columns = "versus"))
    return pd.concat(reports, ignore_index = True)


def main():
    table, demand = subset_demand("data/processed")
    counts = np.load("data/processed/subset_minutes.npy", mmap_mode = "r")
    splits = load_config("configs/splits.yaml")
    constants = function_constants(table, demand, splits["days"]["train"])
    avg_duration = function_avg_duration(table, splits["days"]["train"])

    scores = {}
    for name, (folder, config_file, hide_gaps) in VARIANTS.items():
        sim_config = load_config(config_file)
        sim_config["rho"] = RHO
        for seed in SEEDS:
            checkpoint = Path(f"{folder}_seed{seed}/ckpt_100.pt")
            if not checkpoint.exists():
                print(f"{name} seed {seed}: not trained, skipped")
                continue

            # Score a model under the same settings it was trained with
            model, _, norm, _, _ = load_checkpoint(checkpoint)
            policy = LearnedPolicy(model, norm, table, demand, constants, avg_duration, hide_gaps = hide_gaps)
            episodes = evaluate_cell(policy, "val", table, demand, counts, splits, constants, sim_config, batch_size = 256)
            result = to_per_function(episodes)
            scores.setdefault(name, {})[seed] = result
            print(f"{name} seed {seed}: {summarize(result)['reward_per_day']:.2f}", flush = True)

    report = ablation_table(scores)
    OUT_FILE.parent.mkdir(exist_ok = True)
    report.to_csv(OUT_FILE, index = False)
    print(report[report["group"] == "all"].round(2).to_string(index = False))


if __name__ == "__main__":
    main()
