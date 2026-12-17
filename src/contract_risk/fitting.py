"""Fit aging and starting talent together, so luck is not mistaken for aging."""

import pandas as pd

from contract_risk.aging import PA_PER_SEASON, aging_curve, season_pairs, smooth_curve
from contract_risk.talent import (
    KEYS,
    RUN_COLUMNS,
    fit_regression,
    talent_estimates,
    weighted_totals,
)

AGES = range(15, 61)
ROUNDS = 10


def aging_from_talent(
    seasons: pd.DataFrame, talent: pd.DataFrame, min_pa: int = 100, min_players: int = 30
) -> pd.DataFrame:
    """Measure yearly change as next season minus estimated talent this season.

    The plain delta method starts from last season's stats. Players who were lucky that
    year keep their jobs and then fall back, which looks like aging. Estimated talent
    has most of that luck removed.

    Returns the smoothed change per 600 PA for each run column, indexed by age.
    """
    following = seasons[[*KEYS, "age", "PA", *RUN_COLUMNS]].assign(year_ID=seasons["year_ID"] - 1)
    both = talent.merge(following, on=KEYS, suffixes=("_talent", ""))
    both = both[both["PA"] >= min_pa]
    curves = {}
    for column in RUN_COLUMNS:
        # Runs gained or lost next season compared with what talent alone predicts.
        gained = both[column] - both[f"{column}_talent"] * both["PA"] / PA_PER_SEASON
        table = pd.DataFrame(
            {"age": both["age"].astype(int) - 1, "PA": both["PA"], "gained": gained}
        )
        curve = table.groupby("age", as_index=False).agg(
            n_pairs=("PA", "size"), PA=("PA", "sum"), gained=("gained", "sum")
        )
        curve = curve[curve["n_pairs"] >= min_players]
        curve = curve.assign(delta=curve["gained"] / curve["PA"] * PA_PER_SEASON)
        curves[column] = smooth_curve(curve, AGES)
    return pd.DataFrame(curves)


def fit_aging_and_talent(
    seasons: pd.DataFrame, rounds: int = ROUNDS
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Fit the aging curves and the pull toward average so that they agree.

    Talent needs the aging curve, to bring older seasons up to date, and the aging
    curve needs talent, to remove luck. Starting from the delta method, each round
    updates both, moving the curve halfway so it settles instead of bouncing. With
    rounds=0 the delta method is used as it is.

    Returns the aging table and the regression amounts.
    """
    pairs = season_pairs(seasons)
    aging = pd.DataFrame({c: smooth_curve(aging_curve(pairs, c), AGES) for c in RUN_COLUMNS})
    regression = fit_regression(seasons, aging=aging)
    for _ in range(rounds):
        talent = talent_estimates(weighted_totals(seasons, aging), regression)
        aging = (aging + aging_from_talent(seasons, talent)) / 2
        regression = fit_regression(seasons, aging=aging)
    return aging, regression
