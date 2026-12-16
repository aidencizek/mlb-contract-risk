import pandas as pd
import pytest

from contract_risk.playing_time import add_missed_seasons, next_season_shares


@pytest.fixture
def seasons():
    """Player A misses 2020 and returns. Player B never plays after 2018. Player C
    plays in the latest season."""
    return pd.DataFrame(
        {
            "player_ID": ["a", "a", "a", "b", "c"],
            "year_ID": [2018, 2019, 2021, 2018, 2022],
            "age": [27.0, 28.0, 30.0, 36.0, 24.0],
            "WAR": [4.0, 3.0, 1.0, -0.5, 2.0],
            "games_share": [0.95, 0.80, 0.50, 0.60, 0.90],
        }
    )


def test_missed_season_is_added(seasons):
    history = add_missed_seasons(seasons).set_index(["player_ID", "year_ID"])
    missed = history.loc[("a", 2020)]
    assert missed["games_share"] == 0
    assert missed["last_share"] == 0.80
    assert missed["age"] == 29
    assert missed["WAR"] == 3.0


def test_played_seasons_are_unchanged(seasons):
    history = add_missed_seasons(seasons).set_index(["player_ID", "year_ID"])
    assert history.loc[("a", 2019), "games_share"] == 0.80
    assert history.loc[("a", 2019), "last_share"] == 0.80


def test_only_the_first_missed_season_is_added(seasons):
    history = add_missed_seasons(seasons)
    assert history.loc[history["player_ID"] == "b", "year_ID"].tolist() == [2018, 2019]


def test_next_share_covers_playing_missing_and_returning(seasons):
    pairs = next_season_shares(seasons).set_index(["player_ID", "year_ID"])["next_share"]
    assert pairs[("a", 2018)] == 0.80
    assert pairs[("a", 2019)] == 0
    assert pairs[("a", 2020)] == 0.50
    assert pairs[("b", 2018)] == 0
    assert pairs[("b", 2019)] == 0


def test_latest_season_is_dropped(seasons):
    pairs = next_season_shares(seasons)
    assert pairs["year_ID"].max() == 2021
    assert "c" not in pairs["player_ID"].values
