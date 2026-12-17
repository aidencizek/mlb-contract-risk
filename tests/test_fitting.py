import numpy as np
import pandas as pd
import pytest

from contract_risk.aging import aging_curve, season_pairs, smooth_curve
from contract_risk.fitting import aging_from_talent, fit_aging_and_talent
from contract_risk.talent import RUN_COLUMNS

TRUE_AGING = -2.0


def simulated_league(n_players=3_000, n_years=8):
    """Made-up players who all lose 2 runs a year in every component.

    A player whose stats are below average in any season loses his job for good, so
    the players who stay are partly the lucky ones.
    """
    rng = np.random.default_rng(0)
    age = rng.integers(22, 36, n_players)
    talent = rng.normal(0, 10, (n_players, 3))
    employed = np.ones(n_players, dtype=bool)
    frames = []
    for year in range(n_years):
        stats = talent + rng.normal(0, 10, (n_players, 3))
        frame = pd.DataFrame(stats, columns=RUN_COLUMNS).assign(
            player_ID=np.arange(n_players),
            year_ID=2000 + year,
            age=age + year,
            PA=600,
            WAR=0.0,
            games_share=1.0,
        )
        frames.append(frame[employed])
        employed = employed & (stats.sum(axis=1) > 0)
        talent = talent + TRUE_AGING
    return pd.concat(frames, ignore_index=True)


def test_luck_is_not_mistaken_for_aging():
    league = simulated_league()
    delta = smooth_curve(aging_curve(season_pairs(league), "bat_runs"), [30]).loc[30]
    aging, _ = fit_aging_and_talent(league)
    assert delta < 2 * TRUE_AGING
    assert aging.loc[30, "bat_runs"] == pytest.approx(TRUE_AGING, abs=0.75)


def test_aging_is_next_season_minus_talent():
    n = 40
    ages = np.repeat([26, 28, 30, 32], n)
    players = np.arange(len(ages))
    talent = pd.DataFrame({"player_ID": players, "year_ID": 2020}).assign(
        bat_runs=10.0, br_runs=1.0, def_runs=0.0
    )
    seasons = pd.DataFrame(
        {"player_ID": players, "year_ID": 2021, "age": ages + 1, "PA": 300}
    ).assign(bat_runs=4.0, br_runs=0.5, def_runs=-1.0)
    aging = aging_from_talent(seasons, talent)
    assert aging.loc[30, "bat_runs"] == pytest.approx(-2.0)
    assert aging.loc[30, "br_runs"] == pytest.approx(0.0, abs=1e-9)
    assert aging.loc[30, "def_runs"] == pytest.approx(-2.0)


def test_no_rounds_keeps_the_delta_method():
    league = simulated_league(n_players=500)
    delta = smooth_curve(aging_curve(season_pairs(league), "bat_runs"), [30]).loc[30]
    aging, _ = fit_aging_and_talent(league, rounds=0)
    assert aging.loc[30, "bat_runs"] == pytest.approx(delta)
