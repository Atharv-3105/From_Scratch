import numpy as np
import pandas as pd
import pytest

from sim.batch import fill_silent_days, function_constants
from sim.evaluate import evaluate_policy
from traces.demand import subset_demand
from utils.config import load_config

MINUTES = 1440


def make_subset():
    """ One function, called once at minute 100 on days 1 and 3. Day 2 is silent, so it has no row. """
    table = pd.DataFrame({
        "func_id": [7, 7], "day": [1, 3], "total_invocations": [1, 1], "dur_ms": [500.0, 500.0],
        "mem_mb": [1024.0, 1024.0], "Trigger": ["http", "http"], "group": ["rare", "rare"],
        "weight": [2.0, 2.0], "split": ["train", "train"], "source_row": [10, 11],
    })
    counts = np.zeros((2, MINUTES), dtype=np.uint32)
    counts[:, 100] = 1
    return table, counts


def save_subset(folder, table, counts):
    table.to_parquet(folder / "subset_function_days.parquet")
    np.save(folder / "subset_minutes.npy", counts)


def test_filled_rows_survive_saving_and_loading(tmp_path):
    table, counts = fill_silent_days(*make_subset(), mode="inside")
    assert counts.dtype == np.uint32                              # still the type saved on disk
    save_subset(tmp_path, table, counts)

    loaded, demand = subset_demand(tmp_path)
    assert loaded["day"].tolist() == [1, 3, 2] and loaded["silent"].tolist() == [False, False, True]
    assert loaded["day"].dtype == np.int64 and loaded["weight"].dtype == np.float64
    assert demand.sum(axis=1).tolist() == [1, 1, 0]               # the silent day needs no instances


def test_filling_does_not_change_the_function_constants():
    table, counts = make_subset()
    before = function_constants(table, counts, [1, 2, 3])
    after = function_constants(*fill_silent_days(table, counts, mode="inside"), [1, 2, 3])
    pd.testing.assert_frame_equal(before, after)                  # a zero day moves neither peak nor scale


def test_keeping_an_instance_warm_is_charged_on_the_silent_day():
    table, counts = fill_silent_days(*make_subset(), mode="inside")
    demand = counts.astype(np.int32)
    constants = function_constants(table, demand, [1, 2, 3])
    config = {**load_config("configs/sim.yaml"), "rho": 10, "kappa": 0.1}

    result = evaluate_policy(lambda env: np.ones(env.n_episodes, dtype=np.int64),
                             table, demand, counts, [0, 1, 2], constants, config)
    silent = result[result["day"] == 2].iloc[0]
    assert silent["idle_instances"] == MINUTES                    # one idle instance, all day
    assert silent["reward"] == pytest.approx(-(MINUTES + 0.1))    # scale 1, plus one instance start
    assert silent["invocations"] == 0 and silent["cold_inv"] == 0


def test_loading_a_dataset_without_silent_days_is_refused(tmp_path):
    save_subset(tmp_path, *make_subset())                         # the old format
    with pytest.raises(ValueError, match="build_stats"):
        subset_demand(tmp_path)


def test_loading_a_misaligned_dataset_is_refused(tmp_path):
    table, counts = fill_silent_days(*make_subset(), mode="inside")
    save_subset(tmp_path, table, counts[:-1])
    with pytest.raises(ValueError, match="build_stats"):
        subset_demand(tmp_path)