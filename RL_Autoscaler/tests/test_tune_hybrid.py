import numpy as np
import pandas as pd

from baselines import hybrid
from baselines.tune import BUDGET, DEFAULTS, build_policy, make_configs


# ---- the hybrid's search space ----
def hybrid_settings():
    return [c["params"] for c in make_configs() if c["method"] == "hybrid"]


def test_hybrid_search_covers_the_settings_that_matter_within_the_same_budget():
    settings = hybrid_settings()
    assert len(settings) == BUDGET
    expected = {"range_minutes": {10, 20, 30, 60, 120, 240}, "forecast_margin_pct": {5, 15, 30}}
    for name, values in expected.items():
        assert {params[name] for params in settings} == values     # every value gets at least one try


def test_hybrid_default_is_still_the_papers_policy():
    assert hybrid_settings()[0] == DEFAULTS["hybrid"]
    assert DEFAULTS["hybrid"] == {name: hybrid.DEFAULTS[name] for name in DEFAULTS["hybrid"]}


def test_every_hybrid_setting_really_reaches_the_policy():
    table = pd.DataFrame({"func_id": [0], "day": [1]})
    for params in hybrid_settings():
        policy = build_policy("hybrid", params, table, np.zeros((1, 1440), dtype=np.int32))
        assert set(params) <= set(hybrid.DEFAULTS)            # a misspelled name would be silently ignored
        assert {name: policy.settings[name] for name in params} == params


def test_a_shorter_range_stops_keeping_a_function_warm_for_hours():
    # One call on day 1 is too little history, so both use the fallback: keep warm for range_minutes.
    table = pd.DataFrame({"func_id": [0, 0], "day": [1, 2]})
    demand = np.zeros((2, 1440), dtype=np.int32)
    demand[:, 100] = 1

    class Env:
        pass

    for minutes in [20, 240]:
        env = Env()
        env.demand = demand[[1]]
        policy = build_policy("hybrid", {**DEFAULTS["hybrid"], "range_minutes": minutes}, table, demand)
        policy.start(env, [1])
        assert policy.modes == ["fallback"]
        assert policy.pools[0].sum() == minutes               # warm for exactly that long after the call
