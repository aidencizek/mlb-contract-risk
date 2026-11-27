"""Load and clean Baseball Reference batting WAR data."""

import pandas as pd


def build_player_seasons(raw: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-team stints into one row per position player per season.

    Counting stats (G, PA, WAR) are summed across stints. Baseball Reference lists
    a player's salary on only one stint, so salary uses max. It skips NaN, and it
    stays NaN when no salary is known (sum would wrongly turn that into 0).
    """
    hitters = raw[raw["pitcher"] == "N"]
    return hitters.groupby(["player_ID", "name_common", "year_ID"], as_index=False).agg(
        G=("G", "sum"),
        PA=("PA", "sum"),
        WAR=("WAR", "sum"),
        salary=("salary", "max"),
        n_teams=("team_ID", "nunique"),
    )
