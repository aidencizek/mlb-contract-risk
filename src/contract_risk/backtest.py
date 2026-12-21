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
THREE_YEAR_WEIGHTS = (5, 4, 3)
N_SAMPLES = 5_000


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
        before = [actual_war.get((player, first - lag), 0.0) for lag in (1, 2, 3)]
        decline = NAIVE_DECLINE * (seasons - first + 1)
        naive = before[0] - decline
        # A harder baseline: a weighted average of his last three seasons, less the same decline.
        three_year = np.average(before, weights=THREE_YEAR_WEIGHTS) - decline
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
                "three_year": (three_year * schedule).sum(),
            }
        )
    return pd.DataFrame(rows)


def average_miss(results: pd.DataFrame, column: str) -> float:
    """Average distance between a single-number projection and actual WAR."""
    return (results[column] - results["actual"]).abs().mean()


def score(results: pd.DataFrame) -> pd.Series:
    """Summarize a backtest.

    The misses compare single-number projections with each other. CRPS scores the
    model's whole range, and can be compared with the miss of a single-number projection.
    """
    return pd.Series(
        {
            "contracts": len(results),
            "actual_war": results["actual"].sum(),
            "projected_war": results["projected"].sum(),
            "inside_80_range": results["inside"].mean(),
            "crps": results["crps"].mean(),
            "model_miss": average_miss(results, "projected"),
            "three_year_miss": average_miss(results, "three_year"),
            "naive_miss": average_miss(results, "naive"),
        }
    )


def score_ranges(
    results: pd.DataFrame, rng: np.random.Generator, n_samples: int = N_SAMPLES
) -> pd.DataFrame:
    """95 percent range for each score, from redrawing the contracts with replacement.

    `miss_saved` is how much smaller the model's miss is than the three-year average's.
    If its range includes zero, the two cannot be told apart.
    """
    actual = results["actual"]
    saved = (results["three_year"] - actual).abs() - (results["projected"] - actual).abs()
    values = pd.DataFrame(
        {
            "inside_80_range": results["inside"].astype(float),
            "projected_minus_actual": results["projected"] - actual,
            "miss_saved": saved,
        }
    )
    draws = rng.integers(len(values), size=(n_samples, len(values)))
    low, high = np.quantile(values.to_numpy()[draws].mean(axis=1), [0.025, 0.975], axis=0)
    return pd.DataFrame({"score": values.mean(), "low": low, "high": high})


if __name__ == "__main__":
    seasons = modern_seasons(build_player_seasons(load_bwar_bat()))
    contracts = load_contracts()
    # Each set is projected by a model fitted only on the seasons before it.
    test_sets = {
        "2015-2020": (FIT_THROUGH, LAST_CLASS),
        "2021-2026": (LAST_CLASS, seasons["year_ID"].max()),
    }
    scores = {}
    for name, (fit_through, last_class) in test_sets.items():
        signed = contracts[contracts["first_season"].between(fit_through + 1, last_class)]
        for aging, rounds in {"delta": 0, "corrected": ROUNDS}.items():
            model = fit_career_model(seasons, fit_through=fit_through, aging_rounds=rounds)
            results = backtest(signed, model, np.random.default_rng(0))
            scores[name, aging] = score(results)
            if aging == "delta":
                print(f"{name}, with 95% ranges")
                print(score_ranges(results, np.random.default_rng(0)).round(2).to_string(), "\n")
    print(pd.DataFrame(scores).round(2).to_string())
