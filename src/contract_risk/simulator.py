"""Turn simulated careers into the range of surplus values for a contract."""

import numpy as np
import pandas as pd

from contract_risk.careers import CareerModel, Careers, simulate_careers
from contract_risk.contracts import parse_opt_outs
from contract_risk.market import DISCOUNT_RATE, deferral_factor

N_PATHS = 10_000


def projected_value(future: np.ndarray, talent: np.ndarray, share: np.ndarray) -> np.ndarray:
    """Estimate each career's future value from what is known about the player now.

    A simulated career already contains its own future, which nobody making a decision
    could see. Regressing future value on current talent and playing time gives the
    average future of players in the same position.
    """
    known = np.column_stack([np.ones_like(talent), talent, share, talent**2, talent * share])
    return known @ np.linalg.lstsq(known, future, rcond=None)[0]


def value_contract(
    contract: pd.Series,
    careers: Careers,
    price: float,
    growth: float,
    discount: float = DISCOUNT_RATE,
) -> pd.DataFrame:
    """Apply a contract's salary, opt-outs and option to every simulated career.

    `price` is the market price of one win in the contract's first season. When the
    contract has a club option, careers must include one season beyond the last
    guaranteed one.

    Returns one row per career: surplus in today's dollars, WAR while under contract,
    seasons under contract, and whether he opted out.
    """
    years = int(contract["years"])
    n_paths, n_seasons = careers.war.shape
    when = np.arange(1, n_seasons + 1)
    today = (1 + discount) ** -when.astype(float)
    win_value = price * (1 + growth) ** (when - 1) * today
    expected_value = careers.expected_war * win_value

    # The guaranteed total includes the buyout, which is only paid if the option is declined.
    buyout = np.nan_to_num(float(contract["option_buyout_usd"]))
    salary = np.zeros(n_seasons)
    salary[:years] = (contract["total_usd"] - buyout) * deferral_factor(contract, discount) / years
    salary *= today

    seasons = np.full(n_paths, years)
    for season in parse_opt_outs(contract["opt_out_after"]):
        done = season - int(contract["first_season"]) + 1
        future = expected_value[:, done:years].sum(axis=1)
        market = projected_value(future, careers.talent[:, done - 1], careers.share[:, done - 1])
        leaves = (seasons == years) & (
            market > salary[done:years].sum() + buyout * today[years - 1]
        )
        seasons[leaves] = done
    opted_out = seasons < years

    cost = np.append(0, salary.cumsum())[seasons]
    if contract["option_type"] == "club":
        option_cost = contract["option_usd"] * today[years]
        now = careers.talent[:, years - 1], careers.share[:, years - 1]
        worth = projected_value(expected_value[:, years], *now)
        kept = ~opted_out & (worth > option_cost - buyout * today[years - 1])
        seasons[kept] = years + 1
        cost[kept] += option_cost
    cost[seasons == years] += buyout * today[years - 1]

    under_contract = when <= seasons[:, None]
    return pd.DataFrame(
        {
            "surplus": (careers.war * win_value * under_contract).sum(axis=1) - cost,
            "war": (careers.war * under_contract).sum(axis=1),
            "seasons": seasons,
            "opted_out": opted_out,
        }
    )


def simulate_contract(
    contract: pd.Series,
    model: CareerModel,
    price: float,
    growth: float,
    rng: np.random.Generator,
    n_paths: int = N_PATHS,
) -> pd.DataFrame:
    """Simulate a contract. Returns one row per career, as in value_contract()."""
    first, years = int(contract["first_season"]), int(contract["years"])
    seasons = years + (contract["option_type"] == "club")
    careers = simulate_careers(model, contract["player_ID"], first, seasons, rng, n_paths)
    return value_contract(contract, careers, price, growth)


def summarize(results: pd.DataFrame) -> pd.Series:
    """Describe the range of outcomes: surplus percentiles and the main risks."""
    low, middle, high = results["surplus"].quantile([0.1, 0.5, 0.9])
    return pd.Series(
        {
            "mean": results["surplus"].mean(),
            "p10": low,
            "median": middle,
            "p90": high,
            "chance_of_loss": (results["surplus"] < 0).mean(),
            "chance_of_opt_out": results["opted_out"].mean(),
            "war": results["war"].mean(),
        }
    )
