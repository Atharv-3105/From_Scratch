import numpy as np
import pandas as pd
import pytest
import scripts.run_final as run_final
from scripts.run_final import AVERAGED, make_report, mean_of_seeds


def scores_of(rewards, policy = "ppo_seed0"):
    """ A tiny table of scores: one function per reward """
    n = len(rewards)
    table = pd.DataFrame({"rho": 3, "policy": policy, "func_id": np.arange(n), "weight": 1.0, "group": "rare",
                          "n_days": 1, "invocations": 10.0, "minutes": 1440.0, "scale": 1.0})
    for name in AVERAGED:
        table[name] = 1.0
    table["reward"] = rewards
    return table


def all_policies():
    return pd.concat([
        scores_of([-10.0, -20.0], "ppo_seed0"),      # mean -15
        scores_of([-12.0, -22.0], "ppo_seed1"),      # mean -17
        scores_of([-14.0, -24.0], "ppo_seed2"),      # mean -19
        scores_of([-30.0, -40.0], "hybrid"),         # mean -35
        scores_of([-1.0, -1.0], "oracle"),
    ], ignore_index = True)


@pytest.mark.parametrize("name", AVERAGED)
def test_mean_of_seeds_averages_every_result(name):
    a, b = scores_of([-10.0, -20.0]), scores_of([-10.0, -20.0])
    a[name], b[name] = 2.0, 6.0
    assert mean_of_seeds([a, b])[name].tolist() == [4.0, 4.0]


def test_mean_of_seeds_matches_functions_by_id_not_by_position():
    a, b = scores_of([-10.0, -20.0]), scores_of([-10.0, -20.0])
    assert mean_of_seeds([a, b.iloc[::-1]])["reward"].tolist() == [-10.0, -20.0]


def test_mean_of_seeds_refuses_different_functions():
    with pytest.raises(ValueError):
        mean_of_seeds([scores_of([-10.0, -20.0]), scores_of([-10.0, -20.0, -30.0])])


def test_report_compares_the_seed_average_and_never_the_oracle():
    metrics, versus, _ = make_report(all_policies(), n_boot = 20)
    overall = versus[versus["group"] == "all"]
    assert overall["versus"].tolist() == ["hybrid"]
    assert overall["difference"].iloc[0] == pytest.approx(18.0)      # -17 minus -35
    assert set(metrics["policy"]) == {"ppo", "hybrid", "oracle"}


def test_report_shows_the_spread_over_seeds():
    _, _, seeds = make_report(all_policies(), n_boot = 20)
    row = seeds.iloc[0]
    assert row["mean"] == pytest.approx(-17.0)
    assert row["sd"] == pytest.approx(2.0)                           # of -15, -17, -19
    assert (row["worst"], row["best"]) == (-19.0, -15.0)


def test_a_cell_is_scored_only_once(tmp_path, monkeypatch):
    calls = []

    def fake_score(cell):
        calls.append(cell)
        return all_policies()

    monkeypatch.setattr(run_final, "OUT_DIR", tmp_path)
    monkeypatch.setattr(run_final, "score_cell", fake_score)
    monkeypatch.setattr("sys.argv", ["run_final", "--cell", "val"])
    run_final.main()
    run_final.main()
    assert calls == ["val"]
