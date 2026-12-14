import numpy as np
import pytest
from scaler.interface import Decision
from scaler.safety import Limits, ReactiveScaler, SafetyWrapper

# Limits so wide that only the rule under test can act
LOOSE = {"up_factor": 1000, "up_step": 1000, "down_pct": 100, "cooldown": 0}


class Scripted:
    """ A fake autoscaler: wants pools[minute] (and shows zs[minute], if given). Remembers every demand it was told """

    def __init__(self, pools, zs = None):
        self.pools, self.zs = list(pools), zs
        self.minute = 0
        self.seen = []

    def observe(self, demand):
        self.seen.append(demand)
        self.minute += 1

    def decide(self, pool):
        z = None if self.zs is None else self.zs[self.minute]
        return Decision(self.pools[self.minute], [], z)


def run(wrapper, minutes, start_pool = 0, demand = None):
    """ Play like a backend: the chosen pool becomes the current pool of the next minute """
    pool, pools, reasons = start_pool, [], []
    for minute in range(minutes):
        decision = wrapper.decide(pool)
        pool = decision.pool
        pools.append(pool)
        reasons.append(decision.reasons)
        wrapper.observe(0 if demand is None else demand[minute])
    return pools, reasons


def wrap(wishes, zs = None, fallback = None, kill_file = None, **limits):
    fallback = fallback if fallback is not None else Scripted([10] * len(wishes))
    return SafetyWrapper(Scripted(wishes, zs), fallback, Limits(**limits), kill_file = kill_file)


# ---- the fallback rule ----
def test_reactive_scaler_keeps_utilisation_at_the_target():
    scaler = ReactiveScaler(target_pct = 70)
    for demand, expected in [(7, 10), (14, 20), (8, 12), (0, 1)]:       # 8 / 0.7 = 11.4 -> 12; at least 1
        scaler.observe(demand)
        assert scaler.decide(pool = 3).pool == expected


# ---- each rule alone ----
def test_a_calm_policy_passes_through_untouched():
    pools, reasons = run(wrap([2, 3, 3, 2, 1], max_pool = 100, cooldown = 0), 5, start_pool = 2)
    assert pools == [2, 3, 3, 2, 1]
    assert reasons == [[]] * 5


def test_bounds():
    pools, reasons = run(wrap([50, 0], max_pool = 10, min_pool = 1, **LOOSE), 2, start_pool = 5)
    assert pools == [10, 1]
    assert all(r[0].startswith("bounds") for r in reasons)


def test_scale_up_at_most_doubles_or_adds_up_step():
    pools, reasons = run(wrap([100] * 5, max_pool = 1000, cooldown = 0), 5)
    assert pools == [4, 8, 16, 32, 64]          # from 0, doubling gives 0, so +4 is what lets it start
    assert all(r[0].startswith("rate limit") for r in reasons)


def test_scale_down_at_most_25_percent_per_minute():
    pools, _ = run(wrap([0] * 5, max_pool = 1000, cooldown = 0), 5, start_pool = 100)
    assert pools == [75, 56, 42, 31, 23]        # 75 * 75 // 100 = 56, rounded down so 1 -> 0 is possible
    pools, _ = run(wrap([0], max_pool = 1000, cooldown = 0), 1, start_pool = 1)
    assert pools == [0]


def test_no_scale_down_within_the_cooldown_after_a_scale_up():
    pools, reasons = run(wrap([4, 0, 0, 0, 0, 0, 0], max_pool = 100, cooldown = 5, up_step = 4, down_pct = 100), 7)
    assert pools == [4, 4, 4, 4, 4, 0, 0]       # up at minute 0, so minutes 1-4 are held
    assert reasons[1][0].startswith("cooldown") and reasons[5] == []


def test_bounds_win_over_the_rate_limit():
    pools, reasons = run(wrap([20], max_pool = 10, down_pct = 25), 1, start_pool = 20)
    assert pools == [10]
    assert reasons[0][-1].startswith("bounds")


# ---- switching to the fallback ----
def test_kill_switch(tmp_path):
    kill = tmp_path / "KILL"
    wrapper = wrap([50] * 5, kill_file = kill, max_pool = 100, **LOOSE)
    first, _ = run(wrapper, 2, start_pool = 50)
    kill.touch()
    killed, reasons = run(wrapper, 2, start_pool = 50)
    kill.unlink()
    after, _ = run(wrapper, 1, start_pool = 10)
    assert (first, killed, after) == ([50, 50], [10, 10], [50])
    assert all(r[0].startswith("kill switch") for r in reasons)


def test_the_fallback_hears_every_minute_even_when_unused():
    fallback = Scripted([10] * 3)
    run(wrap([5] * 3, fallback = fallback, max_pool = 100, **LOOSE), 3, demand = [5, 6, 7])
    assert fallback.seen == [5, 6, 7]


NORMAL = np.zeros(36)
STRANGE = np.where(np.arange(36) < 4, 8.0, 0.0)          # 4 features beyond 6 standard deviations
LITTLE_STRANGE = np.where(np.arange(36) < 3, 8.0, 0.0)   # only 3: allowed


def test_out_of_distribution_switches_after_3_strange_minutes_and_back_after_3_normal():
    zs = [NORMAL, STRANGE, STRANGE, STRANGE, STRANGE, NORMAL, NORMAL, NORMAL, NORMAL]
    pools, reasons = run(wrap([50] * 9, zs = zs, max_pool = 100, **LOOSE), 9, start_pool = 50)
    assert pools == [50, 50, 50, 10, 10, 10, 10, 50, 50]
    assert all(reasons[m][0].startswith("out of distribution") for m in (3, 4, 5, 6))


def test_a_few_odd_features_or_no_features_never_switch():
    pools, _ = run(wrap([50] * 6, zs = [LITTLE_STRANGE] * 6, max_pool = 100, **LOOSE), 6, start_pool = 50)
    assert pools == [50] * 6
    pools, _ = run(wrap([50] * 6, zs = None, max_pool = 100, **LOOSE), 6, start_pool = 50)
    assert pools == [50] * 6


# ---- property test: random policies, random limits, the invariants always hold ----
def test_invariants_hold_for_random_policies(tmp_path):
    rng = np.random.default_rng(0)
    kill = tmp_path / "KILL"
    for case in range(300):
        minutes = 60
        limits = Limits(max_pool = int(rng.integers(1, 60)), min_pool = int(rng.integers(0, 3)), up_step = int(rng.integers(1, 6)),
                        down_pct = int(rng.integers(10, 60)), cooldown = int(rng.integers(0, 7)))
        limits.min_pool = min(limits.min_pool, limits.max_pool)
        wishes = rng.integers(0, 200, minutes) * (rng.random(minutes) < 0.5)       # wild: often 0, sometimes huge
        zs = [STRANGE if rng.random() < 0.3 else NORMAL for _ in range(minutes)]
        wrapper = SafetyWrapper(Scripted(wishes, zs), Scripted(rng.integers(0, 200, minutes)), limits, kill_file = kill)
        pool = int(rng.integers(limits.min_pool, limits.max_pool + 1))
        last_up = None
        for minute in range(minutes):
            if rng.random() < 0.05:
                kill.touch() if not kill.exists() else kill.unlink()
            decision = wrapper.decide(pool)
            new = decision.pool
            assert isinstance(new, int)
            assert limits.min_pool <= new <= limits.max_pool
            assert new <= max(pool * limits.up_factor, pool + limits.up_step)
            assert new >= pool * (100 - limits.down_pct) // 100
            if new < pool and last_up is not None:
                assert minute - last_up >= limits.cooldown
            if not decision.reasons:
                assert new == wishes[minute]        # silent changes are not allowed
            if new > pool:
                last_up = minute
            pool = new
            wrapper.observe(int(rng.integers(0, 20)))
        if kill.exists():
            kill.unlink()