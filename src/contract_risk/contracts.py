"""Load and validate the hand-entered free agent contracts file."""

from pathlib import Path

import pandas as pd

from contract_risk.data import PROJECT_ROOT, load_bwar_bat

CONTRACTS_PATH = PROJECT_ROOT / "data" / "contracts" / "free_agents.csv"

REQUIRED_COLUMNS = [
    "player_ID",
    "name",
    "first_season",
    "team",
    "years",
    "total_usd",
    "deferred_usd",
    "opt_out_after",
    "option_type",
    "option_usd",
    "option_buyout_usd",
    "source_url",
    "notes",
]
REQUIRED_NUMBERS = ["first_season", "years", "total_usd", "deferred_usd"]

FIRST_SEASON_MIN = 2015
FIRST_SEASON_MAX = 2027
MIN_YEARS = 2
MIN_TOTAL_USD = 20_000_000
OPTION_TYPES = {"club", "player", "mutual"}


def load_contracts(path: Path = CONTRACTS_PATH) -> pd.DataFrame:
    """Read the contracts CSV, keeping text columns as text.

    opt_out_after is read as text on purpose: a single opt-out like 2023 would
    otherwise become the float 2023.0, and "2022;2023" would be a string, so the
    same column would hold two different types.
    """
    return pd.read_csv(path, dtype={"player_ID": str, "opt_out_after": str, "option_type": str})


def parse_opt_outs(value) -> list[int]:
    """Turn "2022;2023" into [2022, 2023]. Blank means no opt-outs."""
    if pd.isna(value) or str(value).strip() == "":
        return []
    return [int(season) for season in str(value).split(";")]


def validate_contracts(
    contracts: pd.DataFrame, known_player_ids: set[str] | None = None
) -> list[str]:
    """Return every problem found in the contracts table. An empty list means clean.

    Line numbers match the CSV file: line 1 is the header, so the first contract is line 2.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in contracts.columns]
    if missing:
        return [f"missing columns: {', '.join(missing)}"]

    problems = []
    for i, row in contracts.iterrows():
        where = f"line {i + 2} ({row['name']})"

        player_id = row["player_ID"]
        if pd.isna(player_id) or not str(player_id).strip():
            problems.append(f"{where}: player_ID is blank")
        elif known_player_ids is not None and player_id not in known_player_ids:
            problems.append(f"{where}: player_ID {player_id!r} not found in bWAR data")

        blank = [col for col in REQUIRED_NUMBERS if pd.isna(row[col])]
        if blank:
            problems.append(f"{where}: blank {', '.join(blank)}")
            continue

        first, years = int(row["first_season"]), int(row["years"])
        last = first + years - 1

        if not FIRST_SEASON_MIN <= first <= FIRST_SEASON_MAX:
            problems.append(
                f"{where}: first_season {first} outside {FIRST_SEASON_MIN}-{FIRST_SEASON_MAX}"
            )
        if years < MIN_YEARS:
            problems.append(f"{where}: years is {years}, minimum is {MIN_YEARS}")
        if row["total_usd"] < MIN_TOTAL_USD:
            problems.append(f"{where}: total_usd {row['total_usd']:,.0f} is under $20M")
        if not 0 <= row["deferred_usd"] <= row["total_usd"]:
            problems.append(f"{where}: deferred_usd must be between 0 and total_usd")

        try:
            opt_outs = parse_opt_outs(row["opt_out_after"])
        except ValueError:
            problems.append(f"{where}: opt_out_after must be years separated by ';'")
            opt_outs = []
        for season in opt_outs:
            if not first <= season < last:
                problems.append(
                    f"{where}: opt_out_after {season} must be between {first} and {last - 1}"
                )

        option = row["option_type"]
        if pd.notna(option):
            if option not in OPTION_TYPES:
                problems.append(f"{where}: option_type {option!r} must be one of {OPTION_TYPES}")
            elif pd.isna(row["option_usd"]):
                problems.append(f"{where}: option_type is set but option_usd is blank")

        if pd.isna(row["source_url"]):
            problems.append(f"{where}: source_url is blank")

    dupes = contracts[contracts.duplicated(["player_ID", "first_season"], keep=False)]
    for i in dupes.index:
        problems.append(
            f"line {i + 2}: duplicate contract for {contracts.at[i, 'player_ID']} "
            f"starting {contracts.at[i, 'first_season']}"
        )
    return problems


if __name__ == "__main__":
    contracts = load_contracts()
    problems = validate_contracts(contracts, set(load_bwar_bat()["player_ID"]))
    print(f"{len(contracts)} contracts checked, {len(problems)} problems")
    for problem in problems:
        print(f"  - {problem}")
    raise SystemExit(1 if problems else 0)
