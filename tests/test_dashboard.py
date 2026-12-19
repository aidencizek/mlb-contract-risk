import numpy as np
import pandas as pd
import pytest

from contract_risk.contracts import parse_opt_outs
from contract_risk.dashboard import (
    actual_war,
    custom_contract,
    describe_terms,
    price_in,
    without_opt_outs,
)


def test_price_grows_each_season():
    assert price_in(2029, price=10.0, price_season=2027, growth=0.1) == pytest.approx(12.1)
    assert price_in(2026, price=11.0, price_season=2027, growth=0.1) == pytest.approx(10.0)


def test_custom_contract_matches_the_contracts_file():
    contract = custom_contract("a", "A", 2027, 5, 100e6, [2029, 2028])
    assert parse_opt_outs(contract["opt_out_after"]) == [2028, 2029]
    assert contract["deferred_usd"] == 0
    assert pd.isna(contract["option_type"])
    assert custom_contract("a", "A", 2027, 5, 100e6)["opt_out_after"] is None


def test_removing_opt_outs_leaves_the_original_alone():
    contract = custom_contract("a", "A", 2027, 5, 100e6, [2028])
    changed = without_opt_outs(contract)
    assert parse_opt_outs(changed["opt_out_after"]) == []
    assert parse_opt_outs(contract["opt_out_after"]) == [2028]


def test_terms_are_described_in_one_line():
    contract = pd.Series(
        {
            "first_season": 2019,
            "years": 10,
            "total_usd": 300e6,
            "deferred_usd": 0.0,
            "opt_out_after": "2023",
            "option_type": np.nan,
            "option_usd": np.nan,
        }
    )
    assert describe_terms(contract) == "10 years, $300.0M (2019-28), opt-out after 2023"
    more = contract.copy()
    more[["deferred_usd", "option_type", "option_usd"]] = [20e6, "club", 15e6]
    assert describe_terms(more).endswith("$20.0M deferred, club option $15.0M")


def test_actual_war_counts_only_seasons_played_under_contract():
    seasons = pd.DataFrame(
        {"player_ID": "a", "year_ID": [2024, 2025, 2026], "WAR": [9.0, 3.0, 2.0]}
    )
    contract = pd.Series({"player_ID": "a", "first_season": 2025, "years": 5})
    assert actual_war(seasons, contract) == (5.0, 2)
    unplayed = pd.Series({"player_ID": "a", "first_season": 2027, "years": 5})
    assert actual_war(seasons, unplayed) == (0.0, 0)
