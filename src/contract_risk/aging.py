"""Year-to-year aging: how a hitter's WAR and playing time change with age."""

from collections.abc import Iterable

import numpy as np
import pandas as pd

PAIR_COLUMNS = [
    "player_ID",
    "year_ID",
    "age",
    "PA",
    "WAR",
    "bat_runs",
    "br_runs",
    "def_runs",
    "games_share",
]
PA_PER_SEASON = 600


def season_pairs(seasons: pd.DataFrame) -> pd.DataFrame:
    """Match each player-season with the same player's next season.

    Only back-to-back seasons are paired (year t with year t+1). A player who
    missed an entire year gets no pair across the gap. Columns from the first
    season end in _1 and columns from the next season end in _2; year_ID is
    the first season.

    Expects the output of modern_seasons(), which adds games_share.
    """
    first = seasons[PAIR_COLUMNS]
    second = seasons[PAIR_COLUMNS].assign(year_ID=seasons["year_ID"] - 1)
    return first.merge(second, on=["player_ID", "year_ID"], suffixes=("_1", "_2"))


def aging_curve(
    pairs: pd.DataFrame, value: str = "WAR", min_pa: int = 100, min_pairs: int = 30
) -> pd.DataFrame:
    """Average year-to-year change in a stat per 600 PA, by age.

    `value` is the stat to measure: "WAR" or a component such as "bat_runs".

    Each row describes the step from age to age + 1 :
        delta     - PA-weighted mean change in the stat per 600 PA
        sd        - PA-weighted standard deviation of that change
        n_pairs   - how many back-to-back seasons went into it

    Both seasons need at least min_pa plate appearances. Each pair is weighted by the
    harmonic mean of its two PA totals, which is pulled toward the smaller one. Ages
    with fewer than min_pairs are dropped as too noisy.
    """
    both = pairs[(pairs["PA_1"] >= min_pa) & (pairs["PA_2"] >= min_pa)].copy()
    rate_1 = both[f"{value}_1"] / both["PA_1"] * PA_PER_SEASON
    rate_2 = both[f"{value}_2"] / both["PA_2"] * PA_PER_SEASON
    both["delta"] = rate_2 - rate_1
    both["weight"] = 2 * both["PA_1"] * both["PA_2"] / (both["PA_1"] + both["PA_2"])
    both["w_delta"] = both["weight"] * both["delta"]
    both["w_delta_sq"] = both["weight"] * both["delta"] ** 2
    both["age"] = both["age_1"].astype(int)

    curve = both.groupby("age", as_index=False).agg(
        n_pairs=("delta", "size"),
        weight=("weight", "sum"),
        w_delta=("w_delta", "sum"),
        w_delta_sq=("w_delta_sq", "sum"),
    )
    curve = curve[curve["n_pairs"] >= min_pairs].copy()
    curve["delta"] = curve["w_delta"] / curve["weight"]
    variance = curve["w_delta_sq"] / curve["weight"] - curve["delta"] ** 2
    curve["sd"] = np.sqrt(variance.clip(lower=0))
    return curve[["age", "n_pairs", "delta", "sd"]].reset_index(drop=True)


def smooth_curve(curve: pd.DataFrame, ages: Iterable[int]) -> pd.Series:
    """Fit a quadratic through an aging curve and read it off at the given ages.

    Ages with more pairs count for more in the fit. Returns the smoothed yearly
    change indexed by age. Ages outside the curve are extrapolated.
    """
    # polyfit multiplies each error by w before squaring, so sqrt(n) weights by n.
    fit = np.polynomial.Polynomial.fit(
        curve["age"], curve["delta"], deg=2, w=np.sqrt(curve["n_pairs"])
    )
    index = pd.Index(ages, name="age")
    return pd.Series(fit(index.to_numpy(dtype=float)), index=index, name="delta")


def unexpected_changes(
    pairs: pd.DataFrame, expected: pd.Series, value: str = "WAR", min_pa: int = 400
) -> pd.DataFrame:
    """Each player's yearly change in a stat per 600 PA, minus what aging predicts.

    `expected` is the output of smooth_curve() for the same stat. Both seasons need
    at least min_pa plate appearances. year_ID is the first season of the pair.
    """
    both = pairs[(pairs["PA_1"] >= min_pa) & (pairs["PA_2"] >= min_pa)]
    rate_1 = both[f"{value}_1"] / both["PA_1"] * PA_PER_SEASON
    rate_2 = both[f"{value}_2"] / both["PA_2"] * PA_PER_SEASON
    aging = both["age_1"].astype(int).map(expected)
    return both[["player_ID", "year_ID"]].assign(change=rate_2 - rate_1 - aging)


def drift_and_luck(changes: pd.DataFrame) -> pd.Series:
    """Split unexpected changes into lasting talent drift and one-season luck.

    A lucky season pushes the change into it up and the change out of it down by the
    same amount, so luck makes back-to-back changes move in opposite directions.
    Talent drift does not. With cov the covariance of back-to-back changes:
        luck variance = -cov
        drift variance = var + 2 * cov

    Returns both as standard deviations per 600 PA, plus n, the number of
    three-season runs used.
    """
    following = changes.assign(year_ID=changes["year_ID"] - 1)
    runs = changes.merge(following, on=["player_ID", "year_ID"], suffixes=("_1", "_2"))
    matrix = np.cov(runs["change_1"], runs["change_2"])
    var = (matrix[0, 0] + matrix[1, 1]) / 2
    cov = matrix[0, 1]
    return pd.Series(
        {
            "drift": np.sqrt(max(var + 2 * cov, 0)),
            "luck": np.sqrt(max(-cov, 0)),
            "n": len(runs),
        }
    )
