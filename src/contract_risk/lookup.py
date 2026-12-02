"""Find Baseball Reference player IDs by name.

Usage: python -m contract_risk.lookup soto
"""

import sys
import unicodedata

import pandas as pd

from contract_risk.data import load_bwar_bat


def strip_accents(text: str) -> str:
    """'Rodriguez' -> 'Rodriguez', so searches match with or without accents."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def find_players(raw: pd.DataFrame, query: str) -> pd.DataFrame:
    """Every player whose name contains query, newest careers first."""
    names = raw["name_common"].fillna("").map(strip_accents)
    matches = raw[names.str.contains(strip_accents(query), case=False, regex=False)]
    return (
        matches.sort_values("year_ID")
        .groupby(["player_ID", "name_common"], as_index=False)
        .agg(
            first_year=("year_ID", "min"),
            last_year=("year_ID", "max"),
            last_team=("team_ID", "last"),
        )
        .sort_values("last_year", ascending=False)
    )


if __name__ == "__main__":
    query = " ".join(sys.argv[1:])
    if not query:
        raise SystemExit("usage: python -m contract_risk.lookup <name>")
    print(find_players(load_bwar_bat(), query).to_string(index=False))
