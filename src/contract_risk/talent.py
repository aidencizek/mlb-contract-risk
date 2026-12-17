"""Starting talent: a Marcel-style estimate of how good a hitter is right now."""

from collections.abc import Iterable

import numpy as np
import pandas as pd

from contract_risk.aging import PA_PER_SEASON
from contract_risk.data import COMPONENTS

KEYS = ["player_ID", "year_ID"]
RUN_COLUMNS = [f"{name}_runs" for name in COMPONENTS]
SEASON_WEIGHTS = (5, 4, 3)


def weighted_totals(seasons: pd.DataFrame, aging: pd.DataFrame | None = None) -> pd.DataFrame:
    """Total each player's PA and runs over three years, counting recent years more.

    The row for year_ID covers that season (weight 5), the one before it (4) and the
    one before that (3). A player who missed a season still gets a row for it, built
    from his earlier seasons.

    `aging` holds the expected yearly change in each run column, indexed by age.
    When given, older seasons are first adjusted for the aging that has happened since.
    """
    columns = ["PA", *RUN_COLUMNS]
    parts = []
    for years_ago, weight in enumerate(SEASON_WEIGHTS):
        part = seasons[KEYS + columns].copy()
        if aging is not None:
            for year in range(years_ago):
                change = aging.loc[seasons["age"].astype(int) + year, RUN_COLUMNS]
                part[RUN_COLUMNS] += change.to_numpy() * part[["PA"]].to_numpy() / PA_PER_SEASON
        part[columns] *= weight
        part["year_ID"] += years_ago
        parts.append(part)
    totals = pd.concat(parts).groupby(KEYS, as_index=False).sum()
    return totals[totals["year_ID"] <= seasons["year_ID"].max()].reset_index(drop=True)


def talent_estimates(totals: pd.DataFrame, regression: dict[str, int]) -> pd.DataFrame:
    """Estimate talent in runs per 600 PA for each component.

    Each estimate is pulled toward average (zero) by adding regression[component] PA
    of average performance, so players with little playing time are pulled hardest.
    """
    talent = totals[KEYS].copy()
    for column, extra_pa in regression.items():
        talent[column] = totals[column] / (totals["PA"] + extra_pa) * PA_PER_SEASON
    return talent


def fit_regression(
    seasons: pd.DataFrame,
    candidates: Iterable[int] = range(100, 5001, 100),
    aging: pd.DataFrame | None = None,
) -> dict[str, int]:
    """Find how hard to pull each component toward average.

    Tries every candidate and keeps the one whose talent estimates best predict the
    next season, measured by squared error weighted by next-season PA. When `aging`
    is given, the prediction includes one more year of aging.
    """
    totals = weighted_totals(seasons, aging)
    following = seasons.assign(year_ID=seasons["year_ID"] - 1)
    both = totals.merge(following, on=KEYS, suffixes=("", "_next"))
    both = both[both["PA_next"] > 0]

    best = {}
    for column in RUN_COLUMNS:
        actual = both[f"{column}_next"] / both["PA_next"] * PA_PER_SEASON
        if aging is not None:
            actual -= (both["age"].astype(int) - 1).map(aging[column])
        errors = {}
        for extra_pa in candidates:
            predicted = talent_estimates(both, {column: extra_pa})[column]
            errors[extra_pa] = np.average((actual - predicted) ** 2, weights=both["PA_next"])
        best[column] = min(errors, key=errors.get)
    return best
