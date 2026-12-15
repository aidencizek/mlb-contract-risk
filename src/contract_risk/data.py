"""Load and clean Baseball Reference batting WAR data."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from pybaseball import bwar_bat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MODERN_START = 1995
FULL_SEASON_GAMES = 162
SHORT_SEASON_GAMES = {1995: 144, 2020: 60}
COMPONENTS = {
    "bat": ["runs_bat"],
    "br": ["runs_br", "runs_dp"],
    "def": ["runs_defense", "runs_position"],
}
RAW_RUN_COLUMNS = [col for cols in COMPONENTS.values() for col in cols] + ["runs_replacement"]


def download_bwar_bat() -> pd.DataFrame:
    """Download every column of Baseball Reference's batting WAR file.

    The default bwar_bat() call returns 17 columns; return_all=True adds age
    and the offensive/defensive WAR splits.
    """
    return bwar_bat(return_all=True)


def load_bwar_bat(
    cache_dir: Path = RAW_DIR,
    refresh: bool = False,
    fetch: Callable[[], pd.DataFrame] = download_bwar_bat,
) -> pd.DataFrame:
    """Return Baseball Reference batting WAR, downloading only when needed.

    The first call downloads the data and saves it to cache_dir/bwar_bat.parquet.
    Later calls read that file instead. Pass refresh=True to download again.
    `fetch` is the download function; tests swap in a fake so they never hit
    the network.
    """
    path = Path(cache_dir) / "bwar_bat.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)

    df = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def build_player_seasons(raw: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-team stints into one row per position player per season.

    Counting stats (G, PA, WAR) are summed across stints. Baseball Reference lists
    a player's salary on only one stint, so salary uses max: it skips NaN, and it
    stays NaN when no salary is known (sum would wrongly turn that into 0).
    Age (as of June 30) is the same on every stint, so the first one is kept.

    Run columns are combined into the model's components: bat_runs, br_runs, and
    def_runs (runs above average), plus rep_runs (replacement-level runs).
    """
    hitters = raw[raw["pitcher"] == "N"]
    seasons = hitters.groupby(["player_ID", "name_common", "year_ID"], as_index=False).agg(
        age=("age", "first"),
        G=("G", "sum"),
        PA=("PA", "sum"),
        WAR=("WAR", "sum"),
        salary=("salary", "max"),
        n_teams=("team_ID", "nunique"),
        **{col: (col, "sum") for col in RAW_RUN_COLUMNS},
    )
    for name, cols in COMPONENTS.items():
        seasons[f"{name}_runs"] = seasons[cols].sum(axis=1)
    seasons["rep_runs"] = seasons["runs_replacement"]
    return seasons.drop(columns=RAW_RUN_COLUMNS)


def modern_seasons(seasons: pd.DataFrame, start_year: int = MODERN_START) -> pd.DataFrame:
    """Keep seasons from start_year on and add each season's schedule length.

    1995 (strike) and 2020 (pandemic) were shortened, so raw games played can't
    be compared across years. games_share = G / season_games can. Traded players
    occasionally exceed 1.0 because teams had played different numbers of games.
    """
    if start_year < MODERN_START:
        raise ValueError(f"start_year must be >= {MODERN_START}; earlier schedule lengths vary")

    out = seasons[seasons["year_ID"] >= start_year].copy()
    out["season_games"] = (
        out["year_ID"].map(SHORT_SEASON_GAMES).fillna(FULL_SEASON_GAMES).astype(int)
    )
    out["games_share"] = out["G"] / out["season_games"]
    return out
