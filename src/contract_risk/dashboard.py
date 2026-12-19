"""Data preparation for the dashboard and charts, kept separate so it can be tested."""

import numpy as np
import pandas as pd

from contract_risk.careers import CareerModel, fit_career_model
from contract_risk.contracts import parse_opt_outs
from contract_risk.market import contract_seasons, price_per_war, salary_growth

PRICE_CLASSES = 3


def fit_market(
    seasons: pd.DataFrame, contracts: pd.DataFrame
) -> tuple[CareerModel, float, int, float]:
    """Fit the model on every season and price a win from the latest contracts.

    Returns the model, yearly price growth, the coming season, and that season's price.
    """
    model = fit_career_model(seasons)
    growth = salary_growth(seasons)
    price_season = int(seasons["year_ID"].max()) + 1
    latest = contracts[contracts["first_season"] > price_season - PRICE_CLASSES]
    table = contract_seasons(latest, model, np.random.default_rng(0))
    return model, growth, price_season, price_per_war(table, price_season, growth)


def price_in(season: int, price: float, price_season: int, growth: float) -> float:
    """Market price of a win in `season`, given its price in `price_season`."""
    return price * (1 + growth) ** (season - price_season)


def custom_contract(
    player_id: str,
    name: str,
    first_season: int,
    years: int,
    total_usd: float,
    opt_out_after: list[int] | None = None,
) -> pd.Series:
    """A contract built in the dashboard, with the same fields as the contracts file."""
    return pd.Series(
        {
            "player_ID": player_id,
            "name": name,
            "first_season": first_season,
            "years": years,
            "total_usd": total_usd,
            "deferred_usd": 0.0,
            "opt_out_after": ";".join(str(s) for s in sorted(opt_out_after or [])) or None,
            "option_type": None,
            "option_usd": np.nan,
            "option_buyout_usd": np.nan,
        }
    )


def without_opt_outs(contract: pd.Series) -> pd.Series:
    """The same contract with its opt-outs removed, to show what they cost the team."""
    changed = contract.copy()
    changed["opt_out_after"] = None
    return changed


def describe_terms(contract: pd.Series) -> str:
    """One line describing a contract, such as "10 years, $300.0M (2019-28), opt-out after 2023"."""
    first, years = int(contract["first_season"]), int(contract["years"])
    total = contract["total_usd"] / 1e6
    parts = [f"{years} years, ${total:,.1f}M ({first}-{(first + years - 1) % 100:02d})"]
    opt_outs = parse_opt_outs(contract["opt_out_after"])
    if opt_outs:
        parts.append("opt-out after " + ", ".join(str(s) for s in opt_outs))
    if contract["deferred_usd"] > 0:
        parts.append(f"${contract['deferred_usd'] / 1e6:,.1f}M deferred")
    if pd.notna(contract["option_type"]):
        parts.append(f"{contract['option_type']} option ${contract['option_usd'] / 1e6:,.1f}M")
    return ", ".join(parts)


def actual_war(seasons: pd.DataFrame, contract: pd.Series) -> tuple[float, int]:
    """WAR produced so far under a contract, and how many of its seasons have been played."""
    first = int(contract["first_season"])
    last = min(first + int(contract["years"]) - 1, int(seasons["year_ID"].max()))
    played = seasons[
        (seasons["player_ID"] == contract["player_ID"]) & seasons["year_ID"].between(first, last)
    ]
    return played["WAR"].sum(), max(last - first + 1, 0)
