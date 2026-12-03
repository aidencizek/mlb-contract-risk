import pandas as pd
import pytest

from contract_risk.aging import season_pairs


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
    assert pair["games_share_2"] == pytest.approx(0.80)
