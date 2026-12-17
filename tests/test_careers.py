import numpy as np
import pandas as pd
import pytest

from contract_risk.careers import CareerModel, fit_career_model, run_values, simulate_careers
from contract_risk.playing_time import match_group
from contract_risk.talent import RUN_COLUMNS


@pytest.fixture
def model():
    """A 30-year-old who plays every game, loses 2 runs a year, and never drifts.

    His 2020 season was 60 games long. Every comparable player played a full season.
    """
    seasons = pd.DataFrame(
        {
            "player_ID": "a",
            "year_ID": [2020, 2021, 2022],
            "age": [29.0, 30.0, 31.0],
            "G": [60, 162, 162],
            "PA": [240, 648, 648],
            "games_share": 1.0,
        }
    )
    talent = pd.DataFrame(
        {"player_ID": "a", "year_ID": [2021, 2022], "bat_runs": [12.0, 50.0]}
    ).assign(br_runs=0.0, def_runs=0.0)
    aging = pd.DataFrame({"bat_runs": -2.0, "br_runs": 0.0, "def_runs": 0.0}, index=range(20, 50))
    pool = pd.DataFrame(
        {"age": 31.0, "group": match_group([1.0, 1.0], [1.0, 1.0], [0.0, 10.0]), "next_share": 1.0}
    )
    none = pd.Series(0.0, index=RUN_COLUMNS)
    return CareerModel(seasons, talent, aging, none.copy(), none.copy(), pool, 20.0, 10.0)


def test_war_follows_talent_aging_and_playing_time(model):
    war = simulate_careers(model, "a", 2022, 2, np.random.default_rng(0), n_paths=5).war
    assert war.shape == (5, 2)
    # 648 PA; 12 runs of talent less 2 per year, plus 20 replacement runs; 10 runs per win.
    assert war[:, 0] == pytest.approx(648 / 600 * (10 + 20) / 10)
    assert war[:, 1] == pytest.approx(648 / 600 * (8 + 20) / 10)


def test_drift_spreads_careers_out(model):
    model.drift["br_runs"] = 1.0
    war = simulate_careers(model, "a", 2022, 1, np.random.default_rng(0), n_paths=5_000).war
    assert war.mean() == pytest.approx(3.24, abs=0.01)
    assert war.std() == pytest.approx(0.108, abs=0.01)


def test_luck_changes_war_but_not_expected_war(model):
    model.luck["bat_runs"] = 10.0
    careers = simulate_careers(model, "a", 2022, 1, np.random.default_rng(0), n_paths=5_000)
    assert careers.expected_war.std() == pytest.approx(0, abs=1e-9)
    # One win of luck in a 600 PA season, over 648 PA.
    assert careers.war.std() == pytest.approx(np.sqrt(648 / 600), abs=0.05)


def test_player_without_recent_seasons_is_rejected(model):
    with pytest.raises(ValueError, match="no MLB seasons"):
        simulate_careers(model, "a", 2030, 1, np.random.default_rng(0))


def test_run_values_use_recent_regulars():
    seasons = pd.DataFrame(
        {
            "year_ID": [2010, 2022, 2022],
            "PA": [600, 600, 100],
            "WAR": [1.0, 4.0, 5.0],
            "bat_runs": [0.0, 15.0, 0.0],
            "br_runs": 0.0,
            "def_runs": [0.0, 5.0, 0.0],
            "rep_runs": [99.0, 20.0, 9.0],
        }
    )
    assert run_values(seasons) == pytest.approx((20.0, 10.0))


def test_backtest_model_ignores_later_seasons():
    rng = np.random.default_rng(0)
    n_players, years = 400, range(2000, 2008)
    league = pd.concat(
        pd.DataFrame(rng.normal(0, 10, (n_players, 3)), columns=RUN_COLUMNS).assign(
            player_ID=np.arange(n_players),
            year_ID=year,
            age=25.0 + year - 2000 + np.arange(n_players) % 8,
            PA=600,
            G=162,
            games_share=1.0,
            WAR=rng.normal(2, 2, n_players),
            rep_runs=20.0,
        )
        for year in years
    )
    later = league["year_ID"] > 2004
    changed = league.copy()
    changed.loc[later, RUN_COLUMNS] += 30
    before = fit_career_model(league, fit_through=2004, aging_rounds=0)
    after = fit_career_model(changed, fit_through=2004, aging_rounds=0)
    pd.testing.assert_frame_equal(before.aging, after.aging)
    pd.testing.assert_frame_equal(before.pool, after.pool)
    pd.testing.assert_series_equal(before.drift, after.drift)
    assert before.runs_per_win == after.runs_per_win
    # Later seasons still count as history, so a 2007 signing can be projected.
    assert (after.talent["year_ID"] == 2007).any()
    assert not after.talent.equals(before.talent)
