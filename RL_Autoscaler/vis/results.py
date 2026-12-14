import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import pandas as pd
from sim.metrics import pareto_front

# One colour per policy, the same in every figure. PPO is black so it stands out
COLORS = {"ppo": "#111111", "lookup": "#CC79A7", "hybrid": "#D55E00", "fixed": "#0072B2", "hpa": "#009E73", "seasonal": "#E69F00"}
NAMES = {"ppo": "PPO (ours)", "lookup": "lookup table", "hybrid": "hybrid histogram", "fixed": "fixed keep-alive",
         "hpa": "HPA-style", "seasonal": "seasonal"}
MARKERS = {"ppo": "o", "lookup": "s", "hybrid": "^", "fixed": "D", "hpa": "v", "seasonal": "P"}
RHOS = [3, 10, 30]
GROUPS = ["rare", "periodic", "bursty", "normal", "hot"]
WASTE, COLD = "waste_gbmin_per_day", "cold_pct_mean"


def clean(axis):
    """ Light grid, no box """
    axis.grid(alpha = 0.25)
    axis.spines[["top", "right"]].set_visible(False)


def overall(metrics, policy, metric):
    """ One policy's overall number at each rho: [at rho 3, at rho 10, at rho 30] """
    rows = metrics[(metrics["policy"] == policy) & (metrics["group"] == "all") & (metrics["metric"] == metric)]
    return rows.set_index("rho")["estimate"].loc[RHOS].tolist()


def plot_training(curves, baselines, out_png):
    """
        V1. curves: {seed: val_curve.json of that seed}, all at rho 30
        baselines: {policy: {metric: value}} = the dashed reference lines
    """
    panels = [("reward_per_day", "reward per function-day"), (COLD, "mean cold starts (%)"), (WASTE, "wasted GB-min per day")]
    fig, axes = plt.subplots(1, 3, figsize = (15, 4.3))
    for axis, (metric, label) in zip(axes, panels):
        for seed, curve in curves.items():
            # Skip iteration 0: the untrained score is so bad that it would squash the rest of the plot
            points = [point for point in curve if point["iteration"] > 0]
            axis.plot([p["iteration"] for p in points], [p[metric] for p in points], color = COLORS["ppo"], lw = 1.5,
                      alpha = 0.7, label = "PPO, 3 seeds" if seed == 0 else None)
        for policy, values in baselines.items():
            axis.axhline(values[metric], color = COLORS[policy], ls = "--", label = NAMES[policy])
        axis.set(xlabel = "training iteration", title = label)
        clean(axis)
    axes[0].legend(fontsize = 8, loc = "lower right")
    fig.suptitle("Training at rho = 30 (validation, from iteration 10)")
    fig.tight_layout()
    fig.savefig(out_png, dpi = 130)
    plt.close(fig)


def plot_pareto(sweeps, metrics, seed_points, out_png):
    """
        V4. Left: validation, every setting that was tried, as curves. Right: test_both, the three rho of every policy.
        metrics: {"val": table, "test_both": table}    seed_points: {cell: [(waste, cold) of every PPO seed and rho]}
    """
    fig, axes = plt.subplots(1, 2, figsize = (14, 5.8), sharey = True)

    # The settings we tried: small dots, joined along the best ones (lower-left = better)
    for method, part in sweeps.groupby("method"):
        axes[0].scatter(part[WASTE], part[COLD], s = 12, color = COLORS[method], alpha = 0.3)
        best = part.iloc[pareto_front(part[WASTE], part[COLD])]
        axes[0].plot(best[WASTE], best[COLD], color = COLORS[method], lw = 1.5, label = NAMES[method])

    for axis, cell in zip(axes, ["val", "test_both"]):
        policies = ["ppo"] if cell == "val" else list(COLORS)
        for policy in policies:
            x, y = overall(metrics[cell], policy, WASTE), overall(metrics[cell], policy, COLD)
            axis.plot(x, y, color = COLORS[policy], marker = MARKERS[policy], ms = 8, lw = 2 if policy == "ppo" else 1,
                      label = NAMES[policy], zorder = 3 if policy == "ppo" else 2)
        # The small grey dots are the single seeds: how much they differ shows the luck of training
        seed_x, seed_y = zip(*seed_points[cell])
        axis.scatter(seed_x, seed_y, s = 10, color = "#777777", zorder = 4)

        # Write rho next to each PPO point
        for rho, x, y in zip(RHOS, overall(metrics[cell], "ppo", WASTE), overall(metrics[cell], "ppo", COLD)):
            axis.annotate(f"rho {rho}", (x, y), xytext = (8, 6), textcoords = "offset points", fontsize = 9)
        axis.set(xscale = "log", xlabel = "wasted memory, GB-min per function-day (log)")
        # Plain numbers on the log axis instead of 4 x 10^1
        axis.xaxis.set_major_locator(FixedLocator([20, 30, 40, 60, 100, 200, 400]))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.xaxis.set_minor_locator(NullLocator())
        clean(axis)
    axes[0].set(ylabel = "mean cold starts (%)", title = "Validation: every setting tried")
    axes[1].set_title("test_both: chosen settings, rho = 3, 10, 30")
    axes[1].legend(fontsize = 9)
    axes[0].legend(fontsize = 9)
    axes[0].text(0.03, 0.03, "better: less memory, fewer cold starts", transform = axes[0].transAxes, fontsize = 9, color = "#555555")
    fig.tight_layout()
    fig.savefig(out_png, dpi = 130)
    plt.close(fig)


def plot_groups(versus, out_png, opponents = ("hybrid", "lookup", "fixed")):
    """ V5. PPO minus each opponent, per group, with its interval. Right of the line = PPO is better """
    fig, axes = plt.subplots(1, len(RHOS), figsize = (15, 5), sharey = True)
    for axis, rho in zip(axes, RHOS):
        for number, opponent in enumerate(opponents):
            rows = versus[(versus["rho"] == rho) & (versus["versus"] == opponent)].set_index("group").loc[GROUPS]
            # The opponents of one group are drawn a little above / below each other
            height = [place + 0.22 * (number - 1) for place in range(len(GROUPS))]
            left, right = rows["difference"] - rows["low"], rows["high"] - rows["difference"]
            axis.errorbar(rows["difference"], height, xerr = [left, right], fmt = MARKERS[opponent], color = COLORS[opponent],
                          ms = 6, capsize = 3, label = NAMES[opponent])
        axis.axvline(0, color = "#333333", lw = 1)
        # symlog = normal around 0, logarithmic far away: +2 and +500 both stay readable
        axis.set_xscale("symlog", linthresh = 10)
        axis.set_xticks([-100, -10, 0, 10, 100, 1000], ["-100", "-10", "0", "10", "100", "1000"])
        axis.set(title = f"rho = {rho}", xlabel = "PPO minus opponent (reward/day)")
        clean(axis)
    axes[0].set_yticks(range(len(GROUPS)), GROUPS)
    axes[0].invert_yaxis()
    axes[0].legend(title = "opponent", fontsize = 8, loc = "upper left")
    fig.suptitle("Where PPO wins and loses on test_both (right of the line = PPO is better, bars = 95% interval)")
    fig.tight_layout()
    fig.savefig(out_png, dpi = 130)
    plt.close(fig)


def load_curves(runs_dir, rho, seeds = (0, 1, 2)):
    return {seed: json.loads((runs_dir / f"rho{rho}_seed{seed}" / "val_curve.json").read_text()) for seed in seeds}


def load_sweeps(table_dir):
    """ Every baseline setting scored on validation, the lookup table's included """
    baselines = pd.read_csv(table_dir / "baseline_sweep.csv")
    baselines = baselines[baselines["cell"] == "val"]
    lookup = pd.read_csv(table_dir / "lookup_sweep.csv")
    return pd.concat([baselines, lookup], ignore_index = True)[["method", WASTE, COLD]]
