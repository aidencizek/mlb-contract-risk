"""Market price: what teams pay free agents for one expected win."""

import numpy as np
import pandas as pd

from contract_risk.careers import CareerModel, simulate_careers

DISCOUNT_RATE = 0.05
GROWTH_START = 2010
TOP_SALARIES = 100
DEFERRAL_YEARS = 10


def salary_growth(
    seasons: pd.DataFrame, start_year: int = GROWTH_START, top: int = TOP_SALARIES
) -> float:
    """Yearly growth in the average salary of the highest-paid hitters.

    Baseball Reference is missing many smaller salaries, and how many changes from
    year to year, so only the top salaries are compared.
    """
    recent = seasons[seasons["year_ID"] >= start_year]
    average = recent.groupby("year_ID")["salary"].apply(lambda s: s.nlargest(top).mean())
    slope = np.polyfit(average.index, np.log(average), 1)[0]
    return np.exp(slope) - 1


def deferral_factor(contract: pd.Series, discount: float = DISCOUNT_RATE) -> float:
    """What each dollar of salary is worth once deferred money is counted as paid late.

    The exact payment dates are not in the contracts file, so every deferred dollar is
    assumed to be paid DEFERRAL_YEARS after the season it was earned.
    """
    deferred = contract["deferred_usd"] / contract["total_usd"]
    return 1 - deferred * (1 - (1 + discount) ** -DEFERRAL_YEARS)


def contract_seasons(
    contracts: pd.DataFrame, model: CareerModel, rng: np.random.Generator
) -> pd.DataFrame:
    """List every season of every contract with its salary and expected WAR.

    Expected WAR is the average of the simulated careers, using only what was known
    when the contract was signed. Salary is spread evenly over the contract and reduced
    for deferred money.
    """
    parts = []
    for i, row in contracts.iterrows():
        careers = simulate_careers(model, row["player_ID"], row["first_season"], row["years"], rng)
        part = pd.DataFrame({"contract": i, "year": range(1, row["years"] + 1)})
        part["season"] = row["first_season"] + part["year"] - 1
        part["salary"] = row["total_usd"] * deferral_factor(row) / row["years"]
        part["war"] = careers.expected_war.mean(axis=0)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def price_per_war(
    table: pd.DataFrame, season: int, growth: float, discount: float = DISCOUNT_RATE
) -> float:
    """Price of one win in `season`, in dollars.

    `table` is the output of contract_seasons(). This is the price at which the
    contracts, taken together, cost exactly what their expected WAR is worth. The
    price grows by `growth` each season, and later seasons are discounted.
    """
    today = (1 + discount) ** -table["year"].astype(float)
    relative_price = (1 + growth) ** (table["season"] - season).astype(float)
    return (table["salary"] * today).sum() / (table["war"] * relative_price * today).sum()


def price_range(
    table: pd.DataFrame,
    season: int,
    growth: float,
    rng: np.random.Generator,
    n_samples: int = 1_000,
) -> tuple[float, float]:
    """90 percent range for the price, from redrawing the contracts with replacement."""
    groups = [group for _, group in table.groupby("contract")]
    prices = []
    for _ in range(n_samples):
        sample = pd.concat([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        prices.append(price_per_war(sample, season, growth))
    low, high = np.quantile(prices, [0.05, 0.95])
    return low, high
