import numpy as np
import pandas as pd
import pytest

from scripts.compare_val import paired_report
from sim.metrics import METRIC_NAMES, paired_bootstrap, summarize


def make_table(n=60, seed=0):
    """ Per-function results with a huge spread between functions, like the real data """
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "func_id": np.arange(n), "group": np.where(np.arange(n) < n // 2, "hot", "rare"),
        "weight": np.linspace(1, 5, n), "n_days": 1 + np.arange(n) % 2,
        "invocations": rng.integers(10, 1000, n), "cold_inv": rng.integers(0, 10, n),
        "idle_gbmin": rng.uniform(0, 100, n), "served": rng.integers(1, 100, n),
        "pool_minutes": rng.integers(100, 200, n), "churn": rng.integers(0, 50, n),
        "reversals": rng.integers(0, 20, n), "minutes": 1440, "reward": -rng.exponential(1000, n),
    })


def test_difference_equals_the_two_summaries_subtracted():
    a, b = make_table(seed=0), make_table(seed=1)
    gap = paired_bootstrap(a, b, n_boot=20)
    for name in METRIC_NAMES:
        assert gap.loc[name, "difference"] == pytest.approx(summarize(a)[name] - summarize(b)[name])


def test_a_constant_gap_has_a_zero_width_interval():
    # b is worse by exactly 5 per function-day everywhere. The spread BETWEEN functions is huge, but both
    # sides use the same resampled functions, so it cancels. Unpaired resampling fails this test.
    a = make_table()
    b = a.assign(reward=a["reward"] - 5 * a["n_days"])
    gap = paired_bootstrap(a, b, n_boot=50).loc["reward_per_day"]
    assert gap.to_numpy() == pytest.approx([5, 5, 5])


def test_row_order_does_not_matter_but_the_functions_must_match():
    a, b = make_table(seed=0), make_table(seed=1)
    shuffled = b.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(paired_bootstrap(a, b, n_boot=20), paired_bootstrap(a, shuffled, n_boot=20))
    with pytest.raises(ValueError, match="not paired"):
        paired_bootstrap(a, b.iloc[:-1], n_boot=5)
    with pytest.raises(ValueError, match="n_days"):
        paired_bootstrap(a, b.assign(n_days=b["n_days"] + 1), n_boot=5)


def test_swapping_the_policies_flips_the_sign():
    a, b = make_table(seed=0), make_table(seed=1)
    ab, ba = paired_bootstrap(a, b, n_boot=200), paired_bootstrap(b, a, n_boot=200)
    assert np.allclose(ab["difference"], -ba["difference"])
    assert np.allclose(ab["low"], -ba["high"]) and np.allclose(ab["high"], -ba["low"])


def test_every_resample_keeps_the_group_sizes():
    # the gap is 10 in hot and 0 in rare. With equal weights and fixed group sizes EVERY resample gives 5.
    a = make_table().assign(weight=1.0, n_days=1)
    b = a.assign(reward=a["reward"] - np.where(a["group"] == "hot", 10, 0))
    gap = paired_bootstrap(a, b, n_boot=50).loc["reward_per_day"]
    assert gap.to_numpy() == pytest.approx([5, 5, 5])


def test_report_gives_a_verdict_overall_and_per_group():
    a = make_table()
    better_on_hot = np.where(a["group"] == "hot", 100, -100) * a["n_days"]
    b = a.assign(reward=a["reward"] + better_on_hot)              # baseline wins on hot, loses on rare
    report = paired_report(a, {"base": b, "same": a}, n_boot=50).set_index(["versus", "group"])
    assert report.loc[("base", "hot"), "verdict"] == "worse"
    assert report.loc[("base", "rare"), "verdict"] == "better"
    assert list(report.loc["same"].index) == ["all", "hot", "rare"]
    assert (report.loc["same"]["verdict"] == "tie").all()
