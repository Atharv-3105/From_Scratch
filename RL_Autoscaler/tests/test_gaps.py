import numpy as np
import pandas as pd
import pytest

from features.gaps import GAP_FEATURE_NAMES, MAX_GAP, gap_features, gap_histograms

MINUTES = 1440


def make_world(seed=0):
    """ 3 functions over days 1-5 (one day missing), from busy to almost silent """
    rng = np.random.default_rng(seed)
    table = pd.DataFrame([{"func_id": f, "day": d} for f in range(3) for d in (5, 1, 2, 4)])   # unsorted on purpose
    rate = np.array([0.2, 0.01, 0.001])[table["func_id"]][:, None]
    return table, (rng.random((len(table), MINUTES)) < rate).astype(np.int32)


def slow_gaps(table, demand, row):
    """ Plain reference: walk over every earlier minute of this function, one at a time """
    func, today = table["func_id"][row], table["day"][row]
    gaps, last = [], None
    for day in range(1, today):
        match = table.index[(table["func_id"] == func) & (table["day"] == day)]
        for minute in range(MINUTES):
            if len(match) and demand[match[0], minute] > 0:
                now = day * MINUTES + minute
                if last is not None:
                    gaps.append(now - last)
                last = now
    return gaps


def inputs(table, demand, row):
    before = table.index[(table["func_id"] == table["func_id"][row]) & (table["day"] == table["day"][row] - 1)]
    yesterday = demand[before[0]] if len(before) else np.zeros(MINUTES, dtype=np.int32)
    return demand[[row]], yesterday[None]


def value(features, name):
    return features[..., GAP_FEATURE_NAMES.index(name)]


def test_histogram_matches_the_slow_reference():
    table, demand = make_world()
    fast = gap_histograms(table, demand, np.arange(len(table)))
    for row in range(len(table)):
        expected = np.bincount(np.minimum(slow_gaps(table, demand, row), MAX_GAP + 1).astype(int), minlength=MAX_GAP + 2)
        np.testing.assert_array_equal(fast[row], expected)


def test_features_match_the_slow_reference():
    table, demand = make_world()
    for row in (0, 3, 4, 7, 8):
        today, yesterday = inputs(table, demand, row)
        fast = gap_features(gap_histograms(table, demand, [row]), today, yesterday)[0]
        gaps = np.minimum(np.array(slow_gaps(table, demand, row), dtype=int), MAX_GAP + 1)
        timeline = np.concatenate([yesterday[0], today[0]])
        for t in (0, 1, 17, 500, 1439):
            past = timeline[:MINUTES + t]
            busy = np.flatnonzero(past)
            since = min(MINUTES + t - busy[-1], MAX_GAP) if len(busy) else MAX_GAP
            open_gaps = (gaps >= since).sum()
            for name, k in [("call_now", 1), ("call_next_5", 5), ("call_next_15", 15)]:
                ended = ((gaps >= since) & (gaps < min(since + k, MAX_GAP + 1))).sum()
                assert value(fast[t], name) == pytest.approx(ended / (open_gaps + 1), abs=1e-6)
            assert value(fast[t], "busy_last_60") == pytest.approx((past[-60:] > 0).mean(), abs=1e-6)
            assert value(fast[t], "busy_last_day") == pytest.approx((past[-MINUTES:] > 0).mean(), abs=1e-6)
        assert value(fast[0], "log_n_gaps") == pytest.approx(np.log1p(len(gaps)), abs=1e-5)
        if len(gaps):
            median = np.sort(gaps)[(len(gaps) - 1) // 2]
            assert value(fast[0], "log_median_gap") == pytest.approx(np.log1p(median), abs=1e-5)
            assert value(fast[0], "gap_cv") == pytest.approx(gaps.std() / gaps.mean(), abs=1e-4)


def test_today_and_later_days_never_change_the_histogram():
    table, demand = make_world()
    row = 2                                                              # function 0, day 2
    changed = demand.copy()
    changed[(table["day"] >= table["day"][row]).to_numpy()] = 1          # rewrite today and the whole future
    np.testing.assert_array_equal(gap_histograms(table, demand, [row]), gap_histograms(table, changed, [row]))


def test_later_minutes_of_today_never_change_earlier_features():
    table, demand = make_world()
    today, yesterday = inputs(table, demand, 2)
    histogram = gap_histograms(table, demand, [2])
    changed = today.copy()
    changed[0, 700:] = 1
    a, b = gap_features(histogram, today, yesterday), gap_features(histogram, changed, yesterday)
    np.testing.assert_array_equal(a[:, :701], b[:, :701])                # minute 700 is decided BEFORE its demand
    assert not np.array_equal(a[:, 701:], b[:, 701:])


def test_a_function_called_every_30_minutes_is_predicted():
    table = pd.DataFrame({"func_id": [0, 0], "day": [1, 2]})
    demand = np.zeros((2, MINUTES), dtype=np.int32)
    demand[:, ::30] = 1
    f = gap_features(gap_histograms(table, demand, [1]), demand[[1]], demand[[0]])[0]
    assert value(f[60], "call_now") > 0.95                               # a call is due right now
    assert value(f[58], "call_now") == 0 and value(f[58], "call_next_5") > 0.95
    assert value(f[40], "call_next_15") == 0                             # 20 minutes early: nothing expected


def test_no_history_gives_finite_neutral_features():
    f = gap_features(np.zeros((1, MAX_GAP + 2), dtype=np.int64), np.zeros((1, MINUTES)), np.zeros((1, MINUTES)))
    assert np.isfinite(f).all() and (f == 0).all()
