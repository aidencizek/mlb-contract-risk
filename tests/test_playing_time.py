import numpy as np
import pandas as pd
import pytest

from contract_risk.playing_time import (
    add_missed_seasons,
    comparable_seasons,
    draw_next_shares,
    match_group,
    next_season_shares,
)


@pytest.fixture
def seasons():
    """Player A misses 2020 and returns. Player B never plays after 2018. Player C
    plays in the latest season."""
    return pd.DataFrame(
        {
            "player_ID": ["a", "a", "a", "b", "c"],
            "year_ID": [2018, 2019, 2021, 2018, 2022],
            "age": [27.0, 28.0, 30.0, 36.0, 24.0],
            "games_share": [0.95, 0.80, 0.50, 0.60, 0.90],
        }
    )


def test_missed_season_is_added(seasons):
    history = add_missed_seasons(seasons).set_index(["player_ID", "year_ID"])
    assert history.loc[("a", 2020), "games_share"] == 0
    assert history.loc[("a", 2020), "age"] == 29
    assert history.loc[("a", 2019), "games_share"] == 0.80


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


def test_recent_share_counts_this_season_double(seasons):
    pairs = next_season_shares(seasons).set_index(["player_ID", "year_ID"])["recent_share"]
    assert pairs[("a", 2018)] == pytest.approx(0.95)
    assert pairs[("a", 2019)] == pytest.approx((2 * 0.80 + 0.95) / 3)
    assert pairs[("a", 2020)] == pytest.approx(0.80 / 3)


def test_latest_season_is_dropped(seasons):
    pairs = next_season_shares(seasons)
    assert pairs["year_ID"].max() == 2021
    assert "c" not in pairs["player_ID"].values


def test_match_group_separates_each_situation():
    groups = match_group(
        games_share=np.array([0.95, 0.95, 0.40, 0.0]),
        recent=np.array([0.95, 0.95, 0.40, 0.30]),
        talent=np.array([20.0, -10.0, 20.0, 20.0]),
    )
    assert groups.tolist() == [143, 140, 113, 11]


def test_comparable_seasons_uses_total_talent(seasons):
    talent = pd.DataFrame(
        {
            "player_ID": ["a"],
            "year_ID": [2018],
            "bat_runs": [12.0],
            "br_runs": [1.0],
            "def_runs": [4.0],
        }
    )
    pool = comparable_seasons(seasons, talent)
    assert pool["group"].tolist() == [143]
    assert pool["next_share"].tolist() == [0.80]


def test_draws_come_from_the_same_group_and_age():
    pool = pd.DataFrame(
        {
            "age": [30] * 60 + [38] * 60 + [30] * 60,
            "group": [143] * 120 + [110] * 60,
            "next_share": [0.9] * 60 + [0.4] * 60 + [0.1] * 60,
        }
    )
    groups = np.array([143, 110, 143])
    draws = draw_next_shares(pool, age=30, groups=groups, rng=np.random.default_rng(0))
    assert draws.tolist() == [0.9, 0.1, 0.9]


def test_age_range_widens_when_matches_are_scarce():
    pool = pd.DataFrame({"age": [30] * 10, "group": 143, "next_share": 0.7})
    draws = draw_next_shares(pool, 41, np.array([143]), np.random.default_rng(0))
    assert draws.tolist() == [0.7]


def test_group_with_no_real_seasons_is_an_error():
    pool = pd.DataFrame({"age": [30], "group": [143], "next_share": [0.7]})
    with pytest.raises(ValueError, match="group 999"):
        draw_next_shares(pool, 30, np.array([999]), np.random.default_rng(0))
