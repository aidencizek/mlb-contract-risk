"""Save the charts used in docs/results.md

Usage: python -m contract_risk.charts
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from contract_risk.backtest import FIT_THROUGH, LAST_CLASS, backtest
from contract_risk.careers import CareerModel, fit_career_model
from contract_risk.contracts import load_contracts
from contract_risk.dashboard import fit_market, price_in, without_opt_outs
from contract_risk.data import PROJECT_ROOT, build_player_seasons, load_bwar_bat, modern_seasons
from contract_risk.simulator import simulate_contract, summarize

IMAGES = PROJECT_ROOT / "docs" / "images"
BLUE, ORANGE, RANGE = "#257de0", "#f47230", "#c9c9c9"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SOURCE = "Data: Baseball Reference. Model: MLB Contract Risk Engine."


def new_chart(title: str, subtitle: str, height: float) -> tuple[Figure, Axes]:
    """An empty chart with the shared title, source line and axis style."""
    figure = Figure(figsize=(9, height), layout="constrained")
    figure.get_layout_engine().set(rect=(0.01, 0.3 / height, 0.98, 1 - 1.15 / height))
    figure.text(0.02, 1 - 0.2 / height, title, size=15, weight="bold", color=INK, va="top")
    figure.text(0.02, 1 - 0.55 / height, subtitle, size=10.5, color=MUTED, va="top")
    figure.text(0.02, 0.1 / height, SOURCE, size=8, color=MUTED)
    axes = figure.add_subplot()
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, colors=MUTED)
    axes.set_axisbelow(True)
    return figure, axes


def surplus_table(
    contracts: pd.DataFrame, model: CareerModel, growth: float, price_season: int, price: float
) -> pd.DataFrame:
    """Simulated surplus of each contract, in millions of dollars, from best to worst."""
    rows = []
    for _, contract in contracts.iterrows():
        first_price = price_in(int(contract["first_season"]), price, price_season, growth)
        rng = np.random.default_rng(0)
        summary = summarize(simulate_contract(contract, model, first_price, growth, rng))
        summary[["mean", "p10", "median", "p90"]] /= 1e6
        terms = f"{contract['years']} yr, ${contract['total_usd'] / 1e6:g}M"
        rows.append({"name": contract["name"], "terms": terms, **summary})
    return pd.DataFrame(rows).sort_values("mean", ascending=False, ignore_index=True)


def plot_surplus(surplus: pd.Series, title: str, subtitle: str) -> Figure:
    """Histogram of one contract's simulated surplus, in millions of dollars."""
    figure, axes = new_chart(title, subtitle, height=5)
    axes.hist(surplus, bins=70, color=BLUE, edgecolor="white", linewidth=0.8)
    top = axes.get_ylim()[1]
    axes.axvline(0, ymax=0.9, color=INK, linewidth=1)
    marks = {"1 in 10 worse": 0.1, "Median": 0.5, "1 in 10 better": 0.9}
    for label, quantile in marks.items():
        value = surplus.quantile(quantile)
        axes.axvline(value, ymax=0.9, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
        money = f"{'-' if value < 0 else ''}${abs(value):.0f}M"
        axes.text(value, top, f"{label}\n{money}", ha="center", va="center", size=9.5, color=INK)
    axes.set_ylim(0, top * 1.06)
    axes.set_xlim(*surplus.quantile([0.002, 0.998]))
    axes.set_yticks([])
    axes.set_xlabel("Surplus to the team ($M, today's dollars)", color=MUTED)
    return figure


def plot_ranges(table: pd.DataFrame, title: str, subtitle: str) -> Figure:
    """Average surplus and 80 percent range of several contracts, best at the top."""
    figure, axes = new_chart(title, subtitle, height=1.9 + 0.33 * len(table))
    rows = np.arange(len(table))
    axes.axvline(0, color=INK, linewidth=1)
    axes.hlines(rows, table["p10"], table["p90"], color=RANGE, linewidth=5)
    axes.scatter(table["mean"], rows, s=75, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    axes.set_yticks(rows, table["name"] + " (" + table["terms"] + ")", color=INK)
    axes.set_ylim(len(table) - 0.4, -0.6)
    axes.grid(axis="x", color=GRID)
    axes.set_xlabel("Surplus to the team ($M, today's dollars)", color=MUTED)
    return figure


def plot_backtest(results: pd.DataFrame, title: str, subtitle: str) -> Figure:
    """Projected and actual WAR of past contracts, with each one's 80 percent range."""
    figure, axes = new_chart(title, subtitle, height=6.5)
    axes.vlines(results["projected"], results["p10"], results["p90"], color=RANGE, linewidth=3)
    for inside, color, label in [(True, BLUE, "Inside"), (False, ORANGE, "Outside")]:
        group = results[results["inside"] == inside]
        name = f"{label} the 80% range ({len(group)})"
        style = {"s": 60, "edgecolor": "white", "linewidth": 1.2, "zorder": 3}
        axes.scatter(group["projected"], group["actual"], color=color, label=name, **style)
    end = results["projected"].max()
    line = {"color": MUTED, "linewidth": 1.5, "linestyle": (0, (4, 3))}
    axes.plot([0, end], [0, end], label="Actual = projected", **line)
    axes.grid(color=GRID)
    axes.set_xlabel("Projected WAR", color=MUTED)
    axes.set_ylabel("Actual WAR", color=MUTED)
    axes.legend(loc="upper left", frameon=False, labelcolor=INK)
    return figure


def main(folder: Path = IMAGES) -> None:
    """Save every chart and print the numbers quoted in docs/results.md."""
    folder.mkdir(parents=True, exist_ok=True)
    seasons = modern_seasons(build_player_seasons(load_bwar_bat()))
    contracts = load_contracts()
    model, growth, price_season, price = fit_market(seasons, contracts)

    soto = contracts[(contracts["name"] == "Juan Soto") & (contracts["first_season"] == 2025)]
    soto = soto.iloc[0]
    first_price = price_in(2025, price, price_season, growth)
    signed, kept = (
        simulate_contract(contract, model, first_price, growth, np.random.default_rng(0))
        for contract in (soto, without_opt_outs(soto))
    )
    plot_surplus(
        signed["surplus"] / 1e6,
        "Juan Soto's $765M contract could end hundreds of millions either way",
        "Surplus value to the Mets in 10,000 simulated careers, 2025-39",
    ).savefig(folder / "soto.png", dpi=200)
    cost = (kept["surplus"] - signed["surplus"]).mean() / 1e6
    print(f"Juan Soto's opt-outs cost the team ${cost:.1f}M\n")

    recent = contracts[contracts["first_season"] >= price_season - 1]
    table = surplus_table(recent, model, growth, price_season, price)
    plot_ranges(
        table,
        "Every recent signing could turn out well or badly",
        f"Average surplus (dot) and 80% range (bar), contracts starting in "
        f"{price_season - 1} and {price_season}",
    ).savefig(folder / "signings.png", dpi=200)
    print(table.round(2).to_string(), "\n")

    past = contracts[contracts["first_season"] <= LAST_CLASS]
    past_model = fit_career_model(seasons, fit_through=FIT_THROUGH)
    results = backtest(past, past_model, np.random.default_rng(0))
    plot_backtest(
        results,
        f"{results['inside'].sum()} of {len(results)} past contracts landed inside the range",
        f"Free agents signed {FIT_THROUGH + 1}-{LAST_CLASS}, with the model fitted only on "
        f"seasons through {FIT_THROUGH}",
    ).savefig(folder / "backtest.png", dpi=200)
    print(f"Saved 3 charts to {folder}")


if __name__ == "__main__":
    main()
