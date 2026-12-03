"""Year-to-year aging: how a hitter's WAR and playing time change with age."""

import numpy as np
import pandas as pd

PAIR_COLUMNS = ["player_ID", "year_ID", "age", "PA", "WAR", "games_share"]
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


def aging_curve(pairs: pd.DataFrame, min_pa: int = 100, min_pairs: int = 30) -> pd.DataFrame:
    """Average year-to-year change in WAR per 600 PA, by age.

    Each row describes the step from age to age + 1 :
        delta     - PA-weighted mean change in WAR per 600 PA
        sd        - PA-weighted standard deviation of that change
        n_pairs   - how many back-to-back seasons went into it

    Both seasons need at least min_pa plate appearances. Each pair is weighted by the
    harmonic mean of its two PA totals, which is pulled toward the smaller one. Ages
    with fewer than min_pairs are dropped as too noisy.
    """
    both = pairs[(pairs["PA_1"] >= min_pa) & (pairs["PA_2"] >= min_pa)].copy()
    rate_1 = both["WAR_1"] / both["PA_1"] * PA_PER_SEASON
    rate_2 = both["WAR_2"] / both["PA_2"] * PA_PER_SEASON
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
