import numpy as np
import pandas as pd
import pytest

from contract_risk import backtest
from contract_risk.backtest import crps, schedule_share, score, score_ranges, total_war
from contract_risk.careers import Careers


def careers(expected, war):
    """Careers with the same expected and actual WAR in every simulated path."""
    expected, war = np.atleast_2d(expected), np.atleast_2d(war)
    return Careers(talent=expected, share=expected, expected_war=expected, war=war)


def test_crps_of_a_single_number_is_the_absolute_error():
    assert crps(np.full(100, 5.0), 2.0) == pytest.approx(3.0)


def test_crps_rewards_a_range_in_the_right_place():
    rng = np.random.default_rng(0)
    centered = rng.normal(0, 1, 20_000)
    # Known value for a standard normal forecast when the outcome is its center.
    assert crps(centered, 0.0) == pytest.approx((np.sqrt(2) - 1) / np.sqrt(np.pi), abs=0.01)
    assert crps(centered + 3, 0.0) > crps(centered, 0.0)


def test_short_seasons_shrink_expected_war_and_luck():
    schedule = schedule_share(np.array([2019, 2020]))
    assert schedule == pytest.approx([1.0, 60 / 162])
    total = total_war(careers([[2.0, 3.0]], [[3.0, 4.0]]), np.array([1.0, 0.25]))
    # 2 + 1 of luck, then 3 * 0.25 + 1 * 0.5 of luck.
    assert total == pytest.approx([3.0 + 0.75 + 0.5])


def test_backtest_counts_unplayed_seasons_as_zero(monkeypatch):
    seasons = pd.DataFrame(
        {"player_ID": "a", "year_ID": [2018, 2019, 2021], "WAR": [6.0, 3.0, 1.0]}
    )
    model = type("Model", (), {"seasons": seasons})()
    lengths = []

    def fake(model, player_id, first_season, years, rng, n_paths):
        lengths.append(years)
        return careers(np.full((n_paths, years), 2.0), np.full((n_paths, years), 2.0))

    monkeypatch.setattr(backtest, "simulate_careers", fake)
    contracts = pd.DataFrame(
        {"name": ["A"], "player_ID": ["a"], "first_season": [2020], "years": [5]}
    )
    results = backtest.backtest(contracts, model, rng=None, n_paths=10)
    # Only 2020 and 2021 have been played. He missed 2020, which was 60 games long.
    assert lengths == [2]
    assert results.loc[0, "actual"] == 1.0
    assert results.loc[0, "projected"] == pytest.approx(2 * 60 / 162 + 2)
    # Naive: 2019's 3 WAR less 0.5 a year, so 2.5 in a 60-game 2020 and 2.0 in 2021.
    assert results.loc[0, "naive"] == pytest.approx(2.5 * 60 / 162 + 2.0)
    # Three-year: (5 * 3 + 4 * 6 + 3 * 0) / 12 = 3.25 WAR before the same decline.
    assert results.loc[0, "three_year"] == pytest.approx(2.75 * 60 / 162 + 2.25)
    assert not results.loc[0, "inside"]


RESULTS = pd.DataFrame(
    {
        "actual": [1.0, 5.0],
        "projected": [2.0, 4.0],
        "inside": [True, False],
        "crps": [0.5, 1.5],
        "naive": [3.0, 2.0],
        "three_year": [3.0, 4.0],
    }
)


def test_score_compares_single_number_projections():
    summary = score(RESULTS)
    assert summary["inside_80_range"] == 0.5
    assert summary["crps"] == 1.0
    assert summary["model_miss"] == 1.0
    assert summary["three_year_miss"] == 1.5
    assert summary["naive_miss"] == 2.5


def test_score_ranges_surround_each_score():
    ranges = score_ranges(pd.concat([RESULTS] * 20), np.random.default_rng(0))
    assert ranges["score"].tolist() == pytest.approx([0.5, 0.0, 0.5])
    assert (ranges["low"] < ranges["score"]).all()
    assert (ranges["high"] > ranges["score"]).all()
    # 40 contracts, half inside: standard error 0.079, so about 0.5 plus or minus 0.155.
    assert ranges.loc["inside_80_range", "low"] == pytest.approx(0.345, abs=0.03)
