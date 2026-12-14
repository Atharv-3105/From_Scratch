import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
from features.builder import HISTORY_FEATURE_NAMES
from features.gaps import GAP_FEATURE_NAMES
from rl.trace_env import LearnedPolicy, history_for
from sim.batch import build_batch
from sim.evaluate import evaluate_policy
from sim.metrics import summarize, to_per_function
from sim.vec_env import VecWarmPoolEnv

FEATURES = HISTORY_FEATURE_NAMES + GAP_FEATURE_NAMES
# Features that say nearly the same thing are shuffled together, or the model could read the answer from a twin
FEATURE_GROUPS = {
    "chance of a call": ["call_now", "call_next_5", "call_next_15"],
    "usual gap": ["log_n_gaps", "log_median_gap", "gap_cv"],
    "busy minutes lately": ["busy_last_60", "busy_last_day"],
    "recent demand": ["last_minute", "mean_5", "ref_demand", "mean_15", "max_15", "mean_60", "max_60", "trend"],
    "minutes since a call": ["log_minutes_since_demand"],
    "time of day": ["time_sin", "time_cos"],
    "day of week": ["weekday_sin", "weekday_cos"],
    "yesterday": ["yesterday_mean", "yesterday_max", "has_yesterday"],
    "memory, duration, scale": ["log_mem", "log_avg_duration", "log_scale"],
    "trigger": [name for name in HISTORY_FEATURE_NAMES if name.startswith("trigger_")],
}
OUTCOMES = {"zero": "#BBBBBB", "below R": "#E69F00", "exactly R": "#0072B2", "above R": "#CC79A7"}


def play(policy, table, demand, rows, constants, sim_config):
    """ Let a policy play the chosen days. Returns (demand, pool, R), each (days, minutes), and the day's reward """
    env = VecWarmPoolEnv(sim_config)
    env.reset(**build_batch(table, demand, rows, constants, sim_config["reference_window"]))
    policy.start(env, rows)
    pool = np.zeros_like(env.demand)
    for minute in range(env.length):
        _, _, _, info = env.step_pool(policy(env))
        pool[:, minute] = info["pool"]
    return env.demand, pool, env.ref[:, :env.length], env.summary()["reward"]


def outcome_shares(pool, ref):
    """
        What did the agent really do? Counted by the pool, not by the action number: at R = 0 five actions give pool 0.
        Example: pool [0, 2, 4, 5], R [4, 4, 4, 4] -> a quarter each
    """
    kind = np.where(pool == 0, 0, np.where(pool < ref, 1, np.where(pool == ref, 2, 3)))
    # minlength: keep all 4 numbers even if one kind never happens
    return np.bincount(kind.ravel(), minlength = 4) / kind.size


def median_row(rows, gain):
    """ The day whose gain is in the middle: an ordinary example, neither the best nor the worst one """
    order = np.argsort(gain)
    return rows[order[len(order) // 2]]


def busiest_window(demand, length = 240):
    """ The `length` minutes with the most busy minutes (the first such window if several are equal) """
    busy = np.concatenate([[0], np.cumsum(demand > 0)])
    inside = busy[length:] - busy[:-length]         # busy minutes in the window that starts at each minute
    start = inside.argmax()
    return np.arange(start, start + length)


def draw_replay(axis, demand, pool, minutes, title):
    """ One panel of V2. Red = cold start, blue = idle instance """
    d, p = demand[minutes], pool[minutes]
    axis.fill_between(minutes, d, p, where = p > d, step = "mid", color = "#9DC3E6", label = "idle")
    axis.fill_between(minutes, d, p, where = p < d, step = "mid", color = "#C00000", label = "cold start")
    axis.step(minutes, p, where = "mid", color = "#111111", lw = 1.5, label = "warm pool")
    axis.step(minutes, d, where = "mid", color = "#E69F00", lw = 1, label = "demand")
    cold, idle = np.maximum(d - p, 0).sum(), np.maximum(p - d, 0).sum()
    axis.set_title(f"{title}: {cold} cold starts, {idle} idle minutes", loc = "left", fontsize = 10)
    axis.spines[["top", "right"]].set_visible(False)


def plot_replay(demand, pools, minutes, title, out_png, out_gif):
    """ V2. The same day, played by every policy in `pools` {name: pool per minute}: one picture and one GIF """
    top = max(max(pool[minutes].max() for pool in pools.values()), demand[minutes].max()) + 0.5
    fig, axes = plt.subplots(len(pools), 1, figsize = (12, 2 * len(pools)), sharex = True)
    for axis, (name, pool) in zip(axes, pools.items()):
        draw_replay(axis, demand, pool, minutes, name)
        axis.set_ylim(0, top)
    axes[0].legend(ncol = 4, fontsize = 8, loc = "upper left")
    axes[-1].set_xlabel("minute of the day")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi = 130)
    plt.close(fig)

    # The GIF: one frame per policy. The axes are cleared and drawn again for each frame
    fig, axis = plt.subplots(figsize = (10, 4))
    names = list(pools)

    def frame(number):
        axis.clear()
        draw_replay(axis, demand, pools[names[number]], minutes, names[number])
        axis.set(ylim = (0, top), xlabel = "minute of the day", ylabel = "instances")
        axis.legend(ncol = 4, fontsize = 8, loc = "upper left")
        fig.suptitle(title)

    animation = FuncAnimation(fig, frame, frames = len(names))
    animation.save(out_gif, writer = PillowWriter(fps = 0.7))
    plt.close(fig)


def plot_outcomes(shares, out_png):
    """ V1b. How the agent's choices change while it trains. shares: {checkpoint name: 4 shares} """
    fig, axis = plt.subplots(figsize = (8, 4.5))
    bottom = np.zeros(len(shares))
    for number, (name, color) in enumerate(OUTCOMES.items()):
        height = np.array([share[number] for share in shares.values()]) * 100
        axis.bar(list(shares), height, bottom = bottom, color = color, edgecolor = "white", lw = 2, label = name)
        bottom += height
    axis.set(ylabel = "% of all minutes", title = "The pool it chose, compared with R (validation, rho = 30, seed 0)")
    axis.legend(title = "pool", bbox_to_anchor = (1, 1))
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi = 130)
    plt.close(fig)


def keep_warm_curve(call_now, pool, ref, edges):
    """
        At quiet minutes (R = 0): how often is an instance kept warm, for each range of "chance of a call now"?
        Returns (middle of the range, share kept warm, number of minutes), only for ranges that were seen
    """
    quiet = ref == 0
    chance, warm = call_now[quiet], pool[quiet] > 0
    # digitize = the range number of each value. Edges [0, 0.1, 0.2] and value 0.15 -> range 2, so minus 1
    place = np.digitize(chance, edges) - 1
    count = np.bincount(place, minlength = len(edges) - 1)[:len(edges) - 1]
    kept = np.bincount(place, weights = warm, minlength = len(edges) - 1)[:len(edges) - 1]
    seen = count > 0
    middle = (edges[:-1] + edges[1:]) / 2
    return middle[seen], kept[seen] / count[seen], count[seen]


def plot_keep_warm(curves, out_png):
    """ V3. The rule the agent learned. curves: {rho: {label: (chance, share kept warm, minutes)}} """
    styles = {"20 or more past gaps known": ("#0072B2", "o"), "fewer than 20": ("#E69F00", "s")}
    fig, axes = plt.subplots(1, len(curves), figsize = (14, 4.6), sharey = True)
    for axis, (rho, lines) in zip(axes, curves.items()):
        for label, (chance, share, count) in lines.items():
            enough = count >= 50                    # ranges with fewer minutes are noise
            color, marker = styles[label]
            axis.plot(chance[enough], 100 * share[enough], color = color, marker = marker, ms = 5, label = label)
        axis.axvline(1 / (rho + 1), color = "#333333", ls = "--", lw = 1, label = f"break-even, 1 / ({rho} + 1)")
        axis.set(title = f"rho = {rho}", xlabel = "estimated chance of a call this minute", xscale = "log")
        axis.grid(alpha = 0.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(fontsize = 8, loc = "upper left")
    axes[0].set_ylabel("% of quiet minutes kept warm")
    fig.suptitle("When nothing ran for 5 minutes, does PPO keep an instance warm? (validation, seed 0)")
    fig.tight_layout()
    fig.savefig(out_png, dpi = 130)
    plt.close(fig)


class ShuffledPolicy(LearnedPolicy):
    """ The trained model, but some features come from ANOTHER function-day. A big loss = the model needs them """

    def __init__(self, *args, names, rng):
        super().__init__(*args)
        self.columns = [FEATURES.index(name) for name in names]
        self.is_clock = names == FEATURE_GROUPS["time of day"]
        self.rng = rng

    def start(self, env, rows):
        super().start(env, rows)
        if self.is_clock:
            # At one minute every day shows the same time, so swapping days would change nothing.
            # Instead every day gets a wrong clock: its time features are moved by a random number of minutes
            for day, shift in enumerate(self.rng.integers(1, self.history.shape[1], size = len(rows))):
                self.history[day][:, self.columns] = np.roll(self.history[day][:, self.columns], shift, axis = 0)
        else:
            other_day = self.rng.permutation(len(rows))
            self.history[:, :, self.columns] = self.history[other_day][:, :, self.columns]


def feature_importance(model, norm, world, rows, seed = 0):
    """ {feature group: how much reward/day is lost when it is shuffled} """
    table, demand, counts = world["table"], world["demand"], world["counts"]
    constants, avg_duration, sim_config = world["constants"], world["avg_duration"], world["sim_config"]

    def reward(policy):
        # One batch with all the rows, so that a day can be swapped with any other day
        episodes = evaluate_policy(policy, table, demand, counts, rows, constants, sim_config, batch_size = len(rows))
        return summarize(to_per_function(episodes))["reward_per_day"]

    normal = reward(LearnedPolicy(model, norm, table, demand, constants, avg_duration))
    losses = {}
    for group, names in FEATURE_GROUPS.items():
        shuffled = ShuffledPolicy(model, norm, table, demand, constants, avg_duration, names = names, rng = np.random.default_rng(seed))
        losses[group] = normal - reward(shuffled)
    return losses


def plot_importance(losses, out_png):
    """ V7. losses: {seed: {feature group: loss}}. Bar = mean of the seeds, dots = the single seeds """
    groups = list(FEATURE_GROUPS)
    values = np.array([[losses[seed][group] for group in groups] for seed in losses])
    order = np.argsort(values.mean(axis = 0))
    fig, axis = plt.subplots(figsize = (9, 4.8))
    axis.barh([groups[i] for i in order], values.mean(axis = 0)[order], color = "#0072B2", height = 0.6)
    for one_seed in values:
        axis.scatter(one_seed[order], range(len(order)), color = "#111111", s = 12, zorder = 3)
    axis.set(xlabel = "reward/day lost when the features are shuffled", title = "What PPO looks at (validation, rho = 30, dots = seeds)")
    axis.axvline(0, color = "#333333", lw = 1)
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi = 130)
    plt.close(fig)


def chance_and_gaps(table, demand, rows, constants, avg_duration):
    """ For every minute: the estimated chance of a call now, and how many past gaps that estimate is based on """
    history = history_for(table, demand, rows, constants, avg_duration)
    chance = history[:, :, FEATURES.index("call_now")]
    n_gaps = np.expm1(history[:, :, FEATURES.index("log_n_gaps")])      # expm1 undoes the log1p of the feature
    return chance, n_gaps
