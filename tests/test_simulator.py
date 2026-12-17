import numpy as np
import pandas as pd
import pytest

from contract_risk import simulator
from contract_risk.careers import Careers
from contract_risk.simulator import (
    projected_value,
    simulate_contract,
    summarize,
    value_contract,
)


def contract(**changes):
    """Two years and $20 with no opt-outs, options or deferred money."""
    terms = {
        "player_ID": "a",
        "first_season": 2027,
        "years": 2,
        "total_usd": 20.0,
        "deferred_usd": 0.0,
        "opt_out_after": None,
        "option_type": None,
        "option_usd": np.nan,
        "option_buyout_usd": np.nan,
    }
    return pd.Series({**terms, **changes})


def careers(seasons=2):
    """Two kinds of player: stars worth 5 WAR every season and scrubs worth 1."""
    war = np.repeat([[5.0], [5.0], [1.0], [1.0]], seasons, axis=1)
    return Careers(talent=war * 10, share=np.ones_like(war), expected_war=war, war=war)


def test_surplus_is_discounted_value_minus_salary():
    results = value_contract(contract(), careers(), price=4.0, growth=0.1, discount=0.05)
    star = (5 * 4 - 10) / 1.05 + (5 * 4 * 1.1 - 10) / 1.05**2
    scrub = (1 * 4 - 10) / 1.05 + (1 * 4 * 1.1 - 10) / 1.05**2
    assert results["surplus"].tolist() == pytest.approx([star, star, scrub, scrub])
    assert results["war"].tolist() == [10, 10, 2, 2]


def test_only_underpaid_players_opt_out():
    terms = contract(opt_out_after="2027")
    results = value_contract(terms, careers(), price=4.0, growth=0.0, discount=0.0)
    assert results["opted_out"].tolist() == [True, True, False, False]
    assert results["seasons"].tolist() == [1, 1, 2, 2]
    assert results["surplus"].tolist() == pytest.approx([10, 10, -12, -12])


def test_player_who_opted_out_stays_gone():
    terms = contract(
        years=3, total_usd=30.0, opt_out_after="2027;2028", option_type="club", option_usd=12.0
    )
    results = value_contract(terms, careers(4), price=4.0, growth=0.0, discount=0.0)
    assert results["seasons"].tolist() == [1, 1, 3, 3]


def test_club_option_is_kept_only_when_worth_it():
    terms = contract(option_type="club", option_usd=12.0, option_buyout_usd=2.0)
    results = value_contract(terms, careers(3), price=4.0, growth=0.0, discount=0.0)
    assert results["seasons"].tolist() == [3, 3, 2, 2]
    # Stars cost 18 + 12 for 15 WAR. Scrubs cost 18 + the 2 buyout for 2 WAR.
    assert results["surplus"].tolist() == pytest.approx([30, 30, -12, -12])


def test_club_keeps_an_option_that_costs_little_more_than_the_buyout():
    # Scrubs are worth 4. Keeping one costs 5, but declining costs 2, so keeping is cheaper.
    terms = contract(option_type="club", option_usd=5.0, option_buyout_usd=2.0)
    results = value_contract(terms, careers(3), price=4.0, growth=0.0, discount=0.0)
    assert results["seasons"].tolist() == [3, 3, 3, 3]


def test_mutual_option_is_always_bought_out():
    terms = contract(option_type="mutual", option_usd=1.0, option_buyout_usd=2.0)
    results = value_contract(terms, careers(), price=4.0, growth=0.0, discount=0.0)
    assert results["seasons"].tolist() == [2, 2, 2, 2]
    assert results["surplus"].tolist() == pytest.approx([20, 20, -12, -12])


def test_projected_value_does_not_see_the_future():
    rng = np.random.default_rng(0)
    talent = rng.normal(10, 5, 5_000)
    share = rng.uniform(0.5, 1, 5_000)
    expected = 3 * talent * share
    future = expected + rng.normal(0, 20, 5_000)
    assert projected_value(future, talent, share) == pytest.approx(expected, abs=5)


def test_club_option_adds_a_season_to_the_simulation(monkeypatch):
    lengths = []

    def fake(model, player_id, first_season, years, rng, n_paths):
        lengths.append(years)
        return careers(years)

    monkeypatch.setattr(simulator, "simulate_careers", fake)
    club = contract(option_type="club", option_usd=12.0)
    for terms in (contract(), club):
        simulate_contract(terms, model=None, price=4.0, growth=0.0, rng=None)
    assert lengths == [2, 3]


def test_summary_reports_the_risks():
    results = pd.DataFrame(
        {"surplus": [-10.0, 0.0, 10.0, 20.0], "war": 2.0, "opted_out": [True, False, False, False]}
    )
    summary = summarize(results)
    assert summary["median"] == 5
    assert summary["chance_of_loss"] == 0.25
    assert summary["chance_of_opt_out"] == 0.25
