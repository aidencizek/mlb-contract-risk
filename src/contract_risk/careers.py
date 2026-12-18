"""Simulate the rest of a hitter's career, one season at a time."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from contract_risk.aging import PA_PER_SEASON, drift_and_luck, season_pairs, unexpected_changes
from contract_risk.data import FULL_SEASON_GAMES
from contract_risk.fitting import fit_aging_and_talent
from contract_risk.playing_time import (
    comparable_seasons,
    draw_next_shares,
    match_group,
    recent_share,
)
from contract_risk.talent import KEYS, RUN_COLUMNS, talent_estimates, weighted_totals

REGULAR_PA = 400
RECENT_SEASONS = 3


@dataclass
class CareerModel:
    """Everything the simulation needs, estimated from one set of seasons."""

    seasons: pd.DataFrame
    talent: pd.DataFrame
    aging: pd.DataFrame
    drift: pd.Series
    luck: pd.Series
    talent_error: pd.Series
    pool: pd.DataFrame
    replacement_runs: float
    runs_per_win: float


@dataclass
class Careers:
    """Simulated careers: one row per career and one column per season in every array."""

    talent: np.ndarray
    share: np.ndarray
    expected_war: np.ndarray
    war: np.ndarray


def run_values(seasons: pd.DataFrame) -> tuple[float, float]:
    """Measure replacement-level runs per 600 PA and runs per win.

    Uses regulars (400+ PA) from the last three seasons, since both move with scoring.
    """
    recent = seasons["year_ID"] > seasons["year_ID"].max() - RECENT_SEASONS
    regulars = seasons[recent & (seasons["PA"] >= REGULAR_PA)]
    replacement = regulars["rep_runs"].sum()
    runs = regulars[RUN_COLUMNS].sum().sum() + replacement
    return replacement / regulars["PA"].sum() * PA_PER_SEASON, runs / regulars["WAR"].sum()


def talent_error(
    seasons: pd.DataFrame,
    talent: pd.DataFrame,
    aging: pd.DataFrame,
    drift: pd.Series,
    luck: pd.Series,
) -> pd.Series:
    """How far estimated talent is from true talent, per 600 PA, for each component.

    Next season's rate misses the estimate (plus a year of aging) for three reasons:
    the estimate was off, talent drifted, and the season was lucky. Drift and luck are
    already known, so what remains of the miss is the estimate's own error. Uses
    regulars (400+ PA) the following season, like drift and luck.
    """
    following = seasons[[*KEYS, "PA", *RUN_COLUMNS]].assign(year_ID=seasons["year_ID"] - 1)
    both = talent.merge(seasons[[*KEYS, "age"]], on=KEYS).merge(
        following, on=KEYS, suffixes=("", "_next")
    )
    both = both[both["PA"] >= REGULAR_PA]
    errors = {}
    for column in RUN_COLUMNS:
        expected = both[column] + both["age"].astype(int).map(aging[column])
        miss = both[f"{column}_next"] / both["PA"] * PA_PER_SEASON - expected
        # Luck shrinks with playing time, so it is scaled to each season's PA.
        known = drift[column] ** 2 + luck[column] ** 2 * (PA_PER_SEASON / both["PA"]).mean()
        errors[column] = np.sqrt(max(miss.var() - known, 0))
    return pd.Series(errors)


def fit_career_model(
    seasons: pd.DataFrame, fit_through: int | None = None, aging_rounds: int = 0
) -> CareerModel:
    """Estimate every part of the career model from the output of modern_seasons().

    With fit_through, everything is estimated from seasons up to that year. Later
    seasons are only used as player histories, so a backtest can start from any of them.

    Aging uses the delta method, which beat the luck-corrected curve in the backtest.
    Pass aging_rounds=ROUNDS from contract_risk.fitting to use the corrected curve.
    """
    past = seasons if fit_through is None else seasons[seasons["year_ID"] <= fit_through]
    aging, regression = fit_aging_and_talent(past, aging_rounds)
    talent = talent_estimates(weighted_totals(seasons, aging), regression)
    pairs = season_pairs(past)
    spread = pd.DataFrame(
        {c: drift_and_luck(unexpected_changes(pairs, aging[c], c)) for c in RUN_COLUMNS}
    )
    drift, luck = spread.loc["drift"], spread.loc["luck"]
    pool = comparable_seasons(past, talent)
    replacement_runs, runs_per_win = run_values(past)
    return CareerModel(
        seasons=seasons,
        talent=talent,
        aging=aging,
        drift=drift,
        luck=luck,
        talent_error=talent_error(past, talent, aging, drift, luck),
        pool=pool,
        replacement_runs=replacement_runs,
        runs_per_win=runs_per_win,
    )


def simulate_careers(
    model: CareerModel,
    player_id: str,
    first_season: int,
    years: int,
    rng: np.random.Generator,
    n_paths: int = 2_000,
) -> Careers:
    """Simulate a player's next `years` seasons, starting with first_season.

    Only his seasons before first_season are used. His starting talent is uncertain,
    so each career begins from a different draw. Each season his talent ages and
    drifts, and his playing time is drawn from comparable players. expected_war is
    what that talent and playing time are worth; war adds single-season luck.
    """
    year = first_season - 1
    start = model.talent[(model.talent[KEYS] == [player_id, year]).all(axis=1)]
    if start.empty:
        raise ValueError(f"{player_id} has no MLB seasons in the three years before {first_season}")
    history = model.seasons[
        (model.seasons["player_ID"] == player_id) & (model.seasons["year_ID"] <= year)
    ].set_index("year_ID")
    age = int(history["age"].iloc[-1]) + year - history.index[-1]

    # PA per game, not per games_share: 60 games was a full season in 2020.
    recent = history[history.index > year - RECENT_SEASONS]
    full_season_pa = recent["PA"].sum() / recent["G"].sum() * FULL_SEASON_GAMES

    # His true talent is unknown, so each career starts from a different guess.
    talent = start[RUN_COLUMNS].to_numpy() + rng.normal(
        0, model.talent_error[RUN_COLUMNS], (n_paths, len(RUN_COLUMNS))
    )
    share = np.full(n_paths, history["games_share"].get(year, 0.0))
    previous = np.full(n_paths, history["games_share"].get(year - 1, 0.0))

    talents = np.empty((n_paths, years))
    shares = np.empty((n_paths, years))
    for i in range(years):
        groups = match_group(share, recent_share(share, previous), talent.sum(axis=1))
        previous, share = share, draw_next_shares(model.pool, age, groups, rng)
        talent = talent + model.aging.loc[age, RUN_COLUMNS].to_numpy()
        talent = talent + rng.normal(0, model.drift[RUN_COLUMNS], talent.shape)
        age += 1
        talents[:, i] = talent.sum(axis=1)
        shares[:, i] = share

    # Full seasons played, where 1.0 is 600 PA. Luck grows with its square root.
    played = shares * full_season_pa / PA_PER_SEASON
    expected_war = played * (talents + model.replacement_runs) / model.runs_per_win
    luck = np.sqrt((model.luck**2).sum()) / model.runs_per_win
    war = expected_war + luck * np.sqrt(played) * rng.standard_normal(played.shape)
    return Careers(talents, shares, expected_war, war)
