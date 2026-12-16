"""Playing time: how much of next season a hitter actually plays."""

import pandas as pd

HISTORY_COLUMNS = ["player_ID", "year_ID", "age", "WAR", "games_share"]


def add_missed_seasons(seasons: pd.DataFrame) -> pd.DataFrame:
    """Add a games_share of 0 for the first full season each player missed.

    Baseball Reference has no row for a season a player missed, whether he was hurt,
    released or retired. Each gap gets one new row, for the year right after he last
    played, and it keeps the WAR and playing time of that last season.

    Adds last_share, the games_share of the most recent season played. Expects the
    output of modern_seasons().
    """
    played = seasons[HISTORY_COLUMNS].assign(last_share=seasons["games_share"])
    missed = played.assign(year_ID=played["year_ID"] + 1, age=played["age"] + 1, games_share=0.0)
    both = pd.concat([played, missed], ignore_index=True)
    both = both.drop_duplicates(["player_ID", "year_ID"], keep="first")
    return both[both["year_ID"] <= played["year_ID"].max()].reset_index(drop=True)


def next_season_shares(seasons: pd.DataFrame) -> pd.DataFrame:
    """Pair every season, missed ones included, with the next season's games_share.

    next_share is 0 when the player did not appear the next year. The latest season
    is dropped because the year after it has not been played yet.
    """
    history = add_missed_seasons(seasons)
    following = history[["player_ID", "year_ID", "games_share"]].rename(
        columns={"games_share": "next_share"}
    )
    following["year_ID"] -= 1
    paired = history.merge(following, on=["player_ID", "year_ID"], how="left")
    paired["next_share"] = paired["next_share"].fillna(0.0)
    return paired[paired["year_ID"] < history["year_ID"].max()].reset_index(drop=True)
