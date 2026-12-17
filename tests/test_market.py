import numpy as np
import pandas as pd
import pytest

from contract_risk import market
from contract_risk.careers import Careers
from contract_risk.market import (
    contract_seasons,
    deferral_factor,
    price_per_war,
    price_range,
    salary_growth,
)


def fairly_priced(price=10.0, growth=0.04, season=2027):
    """Three contracts whose salaries exactly match their WAR at a known price."""
    table = pd.DataFrame(
        {
            "contract": [0, 0, 1, 2, 2],
            "year": [1, 2, 1, 1, 2],
            "season": [2025, 2026, 2026, 2027, 2028],
            "war": [4.0, 3.0, 2.0, 5.0, 4.0],
        }
    )
    table["salary"] = (
        table["war"] * price * (1 + growth) ** (table["season"] - season).astype(float)
    )
    return table


def test_known_price_is_recovered():
    assert price_per_war(fairly_priced(), 2027, 0.04) == pytest.approx(10.0)
    assert price_per_war(fairly_priced(), 2028, 0.04) == pytest.approx(10.4)


def test_price_range_is_exact_when_every_contract_is_fair():
    low, high = price_range(fairly_priced(), 2027, 0.04, np.random.default_rng(0), n_samples=20)
    assert low == pytest.approx(10.0)
    assert high == pytest.approx(10.0)


def test_salary_growth_ignores_smaller_and_missing_salaries():
    years = np.repeat([2020, 2021, 2022], 3)
    top = 1.05 ** (years - 2020)
    salary = np.where(
        np.tile([True, True, False], 3), top, [0.1, 0.1, 0.1, 0, 0, np.nan, 0, 0, 0.3]
    )
    seasons = pd.DataFrame({"year_ID": years, "salary": salary})
    assert salary_growth(seasons, top=2) == pytest.approx(0.05)


def test_contract_seasons_lists_each_year(monkeypatch):
    war = np.array([[3.0, 1.0], [5.0, 2.0]])
    monkeypatch.setattr(market, "simulate_careers", lambda *args: Careers(war, war, war, war))
    contracts = pd.DataFrame(
        {"player_ID": ["a"], "first_season": [2026], "years": [2], "total_usd": [30.0]}
    ).assign(deferred_usd=0.0)
    table = contract_seasons(contracts, model=None, rng=None)
    assert table["season"].tolist() == [2026, 2027]
    assert table["salary"].tolist() == [15.0, 15.0]
    assert table["war"].tolist() == [4.0, 1.5]


def test_deferred_money_costs_less():
    contract = pd.Series({"total_usd": 100.0, "deferred_usd": 50.0})
    assert deferral_factor(contract, discount=0.0) == 1
    assert deferral_factor(contract, discount=0.05) == pytest.approx(0.5 + 0.5 / 1.05**10)
