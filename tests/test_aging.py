import numpy as np
import pandas as pd
import pytest

from contract_risk.aging import (
    aging_curve,
    drift_and_luck,
    season_pairs,
    smooth_curve,
    unexpected_changes,
)


@pytest.fixture
def seasons():
    """Player A plays 2018, 2019, then skips 2020 and returns in 2021. Player B
    plays once."""
    return pd.DataFrame(
        {
            "player_ID": ["a01", "a01", "a01", "b01"],
            "year_ID": [2018, 2019, 2021, 2019],
            "age": [27.0, 28.0, 30.0, 25.0],
            "PA": [600, 500, 300, 400],
            "WAR": [4.0, 3.0, 1.0, 2.0],
            "bat_runs": [20.0, 12.0, 2.0, 5.0],
            "br_runs": [3.0, 1.0, 0.0, 1.0],
            "def_runs": [-2.0, -4.0, -5.0, 3.0],
            "games_share": [0.95, 0.80, 0.50, 0.70],
        }
    )


def test_only_back_to_back_seasons_are_paired(seasons):
    pairs = season_pairs(seasons)
    assert len(pairs) == 1
    assert pairs.iloc[0]["year_ID"] == 2018


def test_pair_carries_both_seasons(seasons):
    pair = season_pairs(seasons).iloc[0]
    assert pair["age_1"] == 27
    assert pair["age_2"] == 28
    assert pair["WAR_1"] == 4.0
    assert pair["WAR_2"] == 3.0
    assert pair["PA_2"] == 500
    assert pair["bat_runs_1"] == 20.0
    assert pair["def_runs_2"] == -4.0
    assert pair["games_share_2"] == pytest.approx(0.80)


@pytest.fixture
def pairs():
    """Three usable pairs at age 27, one with too few PA, and one at age 33."""
    return pd.DataFrame(
        {
            "age_1": [27.0, 27.0, 27.0, 33.0],
            "PA_1": [600, 200, 600, 500],
            "PA_2": [600, 200, 50, 500],
            "WAR_1": [6.0, 1.0, 5.0, 2.0],
            "WAR_2": [3.0, 1.0, -1.0, 1.0],
            "bat_runs_1": [30.0, 5.0, 10.0, 10.0],
            "bat_runs_2": [20.0, 5.0, 0.0, 15.0],
        }
    )


def test_low_pa_pairs_are_dropped(pairs):
    curve = aging_curve(pairs, min_pairs=1).set_index("age")
    assert curve.loc[27, "n_pairs"] == 2


def test_delta_is_pa_weighted(pairs):
    curve = aging_curve(pairs, min_pairs=1).set_index("age")
    assert curve.loc[27, "delta"] == pytest.approx(-2.25)
    assert curve.loc[33, "delta"] == pytest.approx(-1.2)


def test_sd_is_pa_weighted(pairs):
    curve = aging_curve(pairs, min_pairs=1).set_index("age")
    assert curve.loc[27, "sd"] == pytest.approx((6.75 - 2.25**2) ** 0.5)


def test_sparse_ages_are_dropped(pairs):
    curve = aging_curve(pairs, min_pairs=2)
    assert list(curve["age"]) == [27]


def test_value_selects_the_stat(pairs):
    curve = aging_curve(pairs, value="bat_runs", min_pairs=1).set_index("age")
    assert curve.loc[27, "delta"] == pytest.approx(-7.5)
    assert curve.loc[33, "delta"] == pytest.approx(6.0)


def test_smoothing_recovers_a_quadratic():
    ages = list(range(22, 38))
    delta = [1 - 0.02 * (age - 25) ** 2 for age in ages]
    curve = pd.DataFrame({"age": ages, "n_pairs": 100, "delta": delta})
    smooth = smooth_curve(curve, ages=[25, 30, 40])
    assert smooth.loc[25] == pytest.approx(1.0)
    assert smooth.loc[30] == pytest.approx(0.5)
    assert smooth.loc[40] == pytest.approx(-3.5)


def test_smoothing_trusts_ages_with_more_pairs():
    curve = pd.DataFrame(
        {
            "age": [24, 26, 28, 30, 32],
            "n_pairs": [1000, 1000, 1000, 1000, 1],
            "delta": [0.0, 0.0, 0.0, 0.0, -10.0],
        }
    )
    smooth = smooth_curve(curve, ages=[28, 32])
    assert smooth.loc[28] == pytest.approx(0.0, abs=0.1)
    assert smooth.loc[32] > -1.0


def test_unexpected_change_removes_aging(pairs):
    pairs = pairs.assign(player_ID=["a", "b", "c", "d"], year_ID=2018)
    expected = pd.Series({27: -0.5, 33: -0.7})
    changes = unexpected_changes(pairs, expected).set_index("player_ID")["change"]
    assert list(changes.index) == ["a", "d"]
    assert changes["a"] == pytest.approx(-2.5)
    assert changes["d"] == pytest.approx(-0.5)


def simulated_changes(drift, luck, n_players=20_000):
    """Yearly changes for made-up players whose true drift and luck are known."""
    rng = np.random.default_rng(0)
    talent = np.cumsum(rng.normal(0, drift, (n_players, 3)), axis=1)
    observed = talent + rng.normal(0, luck, (n_players, 3))
    change = np.diff(observed, axis=1)
    return pd.DataFrame(
        {
            "player_ID": np.repeat(np.arange(n_players), 2),
            "year_ID": np.tile([2018, 2019], n_players),
            "change": change.ravel(),
        }
    )


@pytest.mark.parametrize(("drift", "luck"), [(1.0, 2.0), (2.0, 1.0)])
def test_known_drift_and_luck_are_recovered(drift, luck):
    result = drift_and_luck(simulated_changes(drift, luck))
    assert result["drift"] == pytest.approx(drift, rel=0.05)
    assert result["luck"] == pytest.approx(luck, rel=0.05)
    assert result["n"] == 20_000


def test_gap_years_are_not_treated_as_back_to_back():
    changes = pd.DataFrame(
        {
            "player_ID": ["a", "a", "b", "b", "c", "c"],
            "year_ID": [2015, 2016, 2015, 2016, 2015, 2018],
            "change": [1.0, -1.0, -1.0, 1.0, 5.0, 5.0],
        }
    )
    assert drift_and_luck(changes)["n"] == 2
