"""Load and clean Baseball Reference batting WAR data."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from pybaseball import bwar_bat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def load_bwar_bat(
    cache_dir: Path = RAW_DIR,
    refresh: bool = False,
    fetch: Callable[[], pd.DataFrame] = bwar_bat,
) -> pd.DataFrame:
    """Return Baseball Reference batting WAR downloading only when needed.

    The first call downloads the data and saves it to cache_dir/bwar_bat.parquet.
    Later calls read that file instead. Pass refresh=True to download again. `fetch`
    is the download function; tests swap in a fake so they never hit the network.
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
    a player's salary on only one stint, so salary uses mas: it skips NaN, and it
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
