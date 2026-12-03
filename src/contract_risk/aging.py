"""Year-to-year aging: how a hitter's WAR and playing time change with age."""

import pandas as pd

PAIR_COLUMNS = ["player_ID", "year_ID", "age", "PA", "WAR", "games_share"]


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
