import pandas as pd

from contract_risk.lookup import find_players, strip_accents


def make_raw():
    return pd.DataFrame(
        {
            "player_ID": ["rodrien01", "rodrien01", "sotoju01", "sotoju01"],
            "name_common": ["Endy Rodríguez", "Endy Rodríguez", "Juan Soto", "Juan Soto"],
            "year_ID": [2023, 2024, 2021, 2022],
            "team_ID": ["PIT", "PIT", "WSN", "SDP"],
        }
    )


def test_strip_accents():
    assert strip_accents("Rodríguez") == "Rodriguez"


def test_search_ignores_accents_and_case():
    result = find_players(make_raw(), "rodriguez")
    assert result["player_ID"].tolist() == ["rodrien01"]


def test_one_row_per_player_with_latest_team():
    soto = find_players(make_raw(), "soto").iloc[0]
    assert soto["first_year"] == 2021
    assert soto["last_year"] == 2022
    assert soto["last_team"] == "SDP"
