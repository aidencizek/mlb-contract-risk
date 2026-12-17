"""Check the model against history: project past free agents, then score the projections.

Usage: python -m contract_risk.backtest
"""

import numpy as np
import pandas as pd

from contract_risk.careers import CareerModel, Careers, fit_career_model, simulate_careers
from contract_risk.contracts import load_contracts
from contract_risk.data import (
    FULL_SEASON_GAMES,
    SHORT_SEASON_GAMES,
    build_player_seasons,
    load_bwar_bat,
    modern_seasons,
)
from contract_risk.fitting import ROUNDS

FIT_THROUGH = 2014
LAST_CLASS = 2020
N_PATHS = 10_000
NAIVE_DECLINE = 0.5


def schedule_share(years: np.ndarray) -> np.ndarray:
    """Length of each season's schedule, where 1.0 is 162 games."""
    games = [SHORT_SEASON_GAMES.get(year, FULL_SEASON_GAMES) for year in years]
    return np.array(games) / FULL_SEASON_GAMES


def total_war(careers: Careers, schedule: np.ndarray) -> np.ndarray:
    """Each career's total WAR when some seasons were shortened.

    Expected WAR shrinks with the schedule. Luck shrinks with its square root.
    """
    luck = careers.war - careers.expected_war
    return (careers.expected_war * schedule + luck * np.sqrt(schedule)).sum(axis=1)


def crps(simulated: np.ndarray, actual: float) -> float:
    """Continuous ranked probability score: how far a forecast was from what happened.

    Lower is better. It rewards ranges that are narrow and in the right place. For a
    single-number forecast it equals the absolute error, so the two can be compared.
    """
    ordered = np.sort(simulated)
    n = len(ordered)
    # Average distance between two simulated careers, from their sorted order.
    spread = 2 * (ordered * (2 * np.arange(1, n + 1) - n - 1)).sum() / n**2
    return np.abs(ordered - actual).mean() - spread / 2


def backtest(
    contracts: pd.DataFrame,
    model: CareerModel,
    rng: np.random.Generator,
    n_paths: int = N_PATHS,
) -> pd.DataFrame:
    """Compare projected and actual WAR over the completed seasons of each contract.

    Every guaranteed season counts, even after an opt-out, release or retirement:
    the forecast is about the player, and a season he did not play is worth 0 WAR.
    """
    actual_war = model.seasons.set_index(["player_ID", "year_ID"])["WAR"]
    last_season = model.seasons["year_ID"].max()
    rows = []
    for _, contract in contracts.iterrows():
        player, first = contract["player_ID"], int(contract["first_season"])
        seasons = np.arange(first, min(first + int(contract["years"]) - 1, last_season) + 1)
        schedule = schedule_share(seasons)
        careers = simulate_careers(model, player, first, len(seasons), rng, n_paths)
        simulated = total_war(careers, schedule)
        actual = sum(actual_war.get((player, season), 0.0) for season in seasons)
        # Last season's WAR, less half a win each year, with no missed time.
        naive = actual_war.get((player, first - 1), 0.0) - NAIVE_DECLINE * (seasons - first + 1)
        low, high = np.quantile(simulated, [0.1, 0.9])
        rows.append(
            {
                "name": contract["name"],
                "first_season": first,
                "seasons": len(seasons),
                "actual": actual,
                "projected": simulated.mean(),
                "p10": low,
                "p90": high,
                "inside": low <= actual <= high,
                "crps": crps(simulated, actual),
                "naive": (naive * schedule).sum(),
            }
        )
    return pd.DataFrame(rows)


def score(results: pd.DataFrame) -> pd.Series:
    """Summarize a backtest. The naive scores are for the simple projection to beat."""
    return pd.Series(
        {
            "contracts": len(results),
            "actual_war": results["actual"].sum(),
            "projected_war": results["projected"].sum(),
            "inside_80_range": results["inside"].mean(),
            "crps": results["crps"].mean(),
            "naive_war": results["naive"].sum(),
            "naive_crps": (results["naive"] - results["actual"]).abs().mean(),
        }
    )


if __name__ == "__main__":
    seasons = modern_seasons(build_player_seasons(load_bwar_bat()))
    contracts = load_contracts()
    past = contracts[contracts["first_season"] <= LAST_CLASS]
    scores = {}
    for name, rounds in {"corrected": ROUNDS, "delta": 0}.items():
        model = fit_career_model(seasons, fit_through=FIT_THROUGH, aging_rounds=rounds)
        scores[name] = score(backtest(past, model, np.random.default_rng(0)))
    print(pd.DataFrame(scores).round(2).to_string())
