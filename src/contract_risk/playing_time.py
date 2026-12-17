"""Playing time: how much of next season a hitter actually plays."""

import numpy as np
import pandas as pd

from contract_risk.talent import KEYS, RUN_COLUMNS

RECENT_SHARE_EDGES = [0.25, 0.50, 0.75, 0.90]
TALENT_EDGES = [-5, 5, 15]
MIN_MATCHES = 50


def add_missed_seasons(seasons: pd.DataFrame) -> pd.DataFrame:
    """Add a games_share of 0 for the first full season each player missed.

    Baseball Reference has no row for a season a player missed, whether he was hurt,
    released or retired. Each gap gets one new row, for the year right after he last
    played. Expects the output of modern_seasons().
    """
    played = seasons[[*KEYS, "age", "games_share"]]
    missed = played.assign(year_ID=played["year_ID"] + 1, age=played["age"] + 1, games_share=0.0)
    both = pd.concat([played, missed], ignore_index=True)
    both = both.drop_duplicates(KEYS, keep="first")
    return both[both["year_ID"] <= played["year_ID"].max()].reset_index(drop=True)


def recent_share(this_year, last_year):
    """Average two seasons of games_share, counting the more recent one double."""
    return (2 * this_year + last_year) / 3


def next_season_shares(seasons: pd.DataFrame) -> pd.DataFrame:
    """Pair every season, missed ones included, with the next season's games_share.

    next_share is 0 when the player did not appear the next year. recent_share also
    counts the season before; a player with no season before uses this one alone.

    The latest season is dropped because the year after it has not been played yet.
    """
    history = add_missed_seasons(seasons)
    shares = history[[*KEYS, "games_share"]]
    following = shares.rename(columns={"games_share": "next_share"})
    following["year_ID"] -= 1
    previous = shares.rename(columns={"games_share": "previous_share"})
    previous["year_ID"] += 1

    paired = history.merge(following, on=KEYS, how="left").merge(previous, on=KEYS, how="left")
    paired["next_share"] = paired["next_share"].fillna(0.0)
    before = paired["previous_share"].fillna(paired["games_share"])
    paired["recent_share"] = recent_share(paired["games_share"], before)
    paired = paired.drop(columns="previous_share")
    return paired[paired["year_ID"] < history["year_ID"].max()].reset_index(drop=True)


def match_group(games_share, recent, talent) -> np.ndarray:
    """Give players in a similar situation the same group number.

    The hundreds digit is whether he played this season, the tens digit is his recent
    playing time, and the ones digit is his talent in runs above average per 600 PA.
    Good players rarely miss a full season, so those who did share one talent group.
    """
    played = np.asarray(games_share) > 0
    tier = np.digitize(talent, TALENT_EDGES)
    tier = np.where(played, tier, np.minimum(tier, 1))
    return 100 * played + 10 * np.digitize(recent, RECENT_SHARE_EDGES) + tier


def comparable_seasons(seasons: pd.DataFrame, talent: pd.DataFrame) -> pd.DataFrame:
    """Build the table of real seasons that draw_next_shares() draws from.

    `talent` is the output of talent_estimates().
    """
    total = talent[KEYS].assign(talent=talent[RUN_COLUMNS].sum(axis=1))
    pool = next_season_shares(seasons).merge(total, on=KEYS)
    pool["group"] = match_group(pool["games_share"], pool["recent_share"], pool["talent"])
    return pool[["age", "group", "next_share"]]


def draw_next_shares(
    pool: pd.DataFrame, age: int, groups: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Draw next season's games_share for many simulated players of the same age.

    Each player gets the next season of a random real player from the same match_group
    and within a year of his age. When there are fewer than MIN_MATCHES of those, the
    age range widens until there are enough or the whole group is used.
    """
    draws = np.empty(len(groups))
    for group in np.unique(groups):
        matches = pool[pool["group"] == group]
        if matches.empty:
            raise ValueError(f"no real seasons in group {group}")
        years_apart = (matches["age"] - age).abs()
        enough = min(MIN_MATCHES, len(matches))
        window = max(1, years_apart.nsmallest(enough).max())
        shares = matches.loc[years_apart <= window, "next_share"].to_numpy()
        chosen = groups == group
        draws[chosen] = rng.choice(shares, size=chosen.sum())
    return draws
