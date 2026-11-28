import pandas as pd
import pytest

from contract_risk.contracts import parse_opt_outs, validate_contracts

GOOD = {
    "player_ID": "harpebr03",
    "name": "Bryce Harper",
    "first_season": 2019,
    "team": "PHI",
    "years": 13,
    "total_usd": 330_000_000,
    "deferred_usd": 0,
    "opt_out_after": None,
    "option_type": None,
    "option_usd": None,
    "option_buyout_usd": None,
    "source_url": "https://example.com",
    "notes": None,
}


def make(**changes):
    """One-row contracts table: Harper's real deal with any fields overridden."""
    return pd.DataFrame([{**GOOD, **changes}])


def test_clean_contract_has_no_problems():
    assert validate_contracts(make()) == []


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"years": 1}, "years"),
        ({"total_usd": 5_000_000}, "total_usd"),
        ({"first_season": 2010}, "first_season"),
        ({"deferred_usd": 400_000_000}, "deferred_usd"),
        ({"opt_out_after": "2031"}, "opt_out_after"),
        ({"opt_out_after": "after 2023"}, "opt_out_after"),
        ({"option_type": "team"}, "option_type"),
        ({"option_type": "club"}, "option_usd"),
        ({"source_url": None}, "source_url"),
        ({"player_ID": None}, "player_ID"),
        ({"years": None}, "years"),
    ],
)
def test_bad_value_is_flagged(changes, field):
    problems = validate_contracts(make(**changes))
    assert len(problems) == 1
    assert field in problems[0]


def test_valid_opt_out_passes():
    assert validate_contracts(make(opt_out_after="2022;2023")) == []


def test_unknown_player_id_is_flagged():
    problems = validate_contracts(make(), known_player_ids={"sotoju01"})
    assert problems == ["line 2 (Bryce Harper): player_ID 'harpebr03' not found in bWAR data"]


def test_duplicate_countract_is_flagged():
    contracts = pd.concat([make(), make()], ignore_index=True)
    problems = validate_contracts(contracts)
    assert len(problems) == 2
    assert all("duplicate" in p for p in problems)


def test_missing_column_is_flagged():
    problems = validate_contracts(make().drop(columns="source_url"))
    assert problems == ["missing columns: source_url"]


def test_parse_opt_outs():
    assert parse_opt_outs("2022;2023") == [2022, 2023]
    assert parse_opt_outs(None) == []
    assert parse_opt_outs("") == []
