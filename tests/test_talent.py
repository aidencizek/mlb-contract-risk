import numpy as np
import pandas as pd
import pytest

from contract_risk.talent import fit_regression, talent_estimates, weighted_totals


@pytest.fixture
def seasons():
    """Player A plays three straight years. Player B misses 2021."""
    return pd.DataFrame(
        {
            "player_ID": ["a", "a", "a", "b"],
            "year_ID": [2019, 2020, 2021, 2020],
            "PA": [600, 200, 500, 300],
            "bat_runs": [30.0, 5.0, 10.0, 6.0],
            "br_runs": [3.0, 1.0, 2.0, 0.0],
            "def_runs": [-6.0, -1.0, -5.0, 3.0],
        }
    )


def test_recent_seasons_count_more(seasons):
    totals = weighted_totals(seasons).set_index(["player_ID", "year_ID"])
    assert totals.loc[("a", 2021), "PA"] == 5 * 500 + 4 * 200 + 3 * 600
    assert totals.loc[("a", 2021), "bat_runs"] == 5 * 10 + 4 * 5 + 3 * 30


def test_later_seasons_are_not_used(seasons):
    totals = weighted_totals(seasons).set_index(["player_ID", "year_ID"])
    assert totals.loc[("a", 2019), "PA"] == 5 * 600


def test_player_who_missed_a_season_still_gets_a_row(seasons):
    totals = weighted_totals(seasons).set_index(["player_ID", "year_ID"])
    assert totals.loc[("b", 2021), "PA"] == 4 * 300
    assert totals.index.get_level_values("year_ID").max() == 2021


def test_older_seasons_are_aged_to_today():
    seasons = pd.DataFrame(
        {
            "player_ID": "a",
            "year_ID": [2019, 2020, 2021],
            "age": [30.0, 31.0, 32.0],
            "PA": 600,
            "bat_runs": 10.0,
            "br_runs": 0.0,
            "def_runs": 0.0,
        }
    )
    aging = pd.DataFrame(
        {"bat_runs": [-1.0, -2.0, -9.0, -9.0], "br_runs": 0.0, "def_runs": 0.0},
        index=[30, 31, 32, 33],
    )
    totals = weighted_totals(seasons, aging).set_index("year_ID")
    assert totals.loc[2021, "bat_runs"] == 5 * 10 + 4 * (10 - 2) + 3 * (10 - 1 - 2)


def test_small_samples_are_pulled_harder_toward_average():
    totals = pd.DataFrame(
        {
            "player_ID": ["regular", "callup"],
            "year_ID": 2021,
            "PA": [6000, 600],
            "bat_runs": [300.0, 30.0],
        }
    )
    talent = talent_estimates(totals, {"bat_runs": 2000}).set_index("player_ID")["bat_runs"]
    assert talent["regular"] == pytest.approx(22.5)
    assert talent["callup"] == pytest.approx(30 / 2600 * 600)


def test_noisier_components_are_pulled_harder():
    """Same spread in talent everywhere, but defense is measured with more noise."""
    rng = np.random.default_rng(0)
    n_players = 3_000
    frames = []
    talent = rng.normal(0, 10, (n_players, 3))
    for year in range(2015, 2019):
        noise = rng.normal(0, [5, 10, 20], (n_players, 3))
        frame = pd.DataFrame(talent + noise, columns=["bat_runs", "br_runs", "def_runs"])
        frames.append(frame.assign(player_ID=np.arange(n_players), year_ID=year, PA=600))
    best = fit_regression(pd.concat(frames, ignore_index=True), range(100, 20_001, 100))
    assert best["bat_runs"] < best["br_runs"] < best["def_runs"]
