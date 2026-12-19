import numpy as np
import pandas as pd
import pytest

from contract_risk import charts

RESULTS = pd.DataFrame(
    {
        "projected": [5.0, 2.0],
        "actual": [4.0, 9.0],
        "p10": [1.0, 0.0],
        "p90": [8.0, 4.0],
        "inside": [True, False],
    }
)


def test_surplus_table_ranks_contracts_in_millions(monkeypatch):
    def fake_simulation(contract, model, price, growth, rng):
        surplus = np.full(10, contract["total_usd"] * -1.0)
        return pd.DataFrame({"surplus": surplus, "war": 1.0, "opted_out": False})

    monkeypatch.setattr(charts, "simulate_contract", fake_simulation)
    contracts = pd.DataFrame(
        {"name": ["A", "B"], "first_season": 2027, "years": 2, "total_usd": [40e6, 20.5e6]}
    )
    table = charts.surplus_table(contracts, None, 0.04, 2027, 18e6)
    assert table["name"].tolist() == ["B", "A"]
    assert table["mean"].tolist() == pytest.approx([-20.5, -40.0])
    assert table["terms"].tolist() == ["2 yr, $20.5M", "2 yr, $40M"]


def test_backend_legend_counts_results_inside_the_range():
    figure = charts.plot_backtest(RESULTS, "Title", "Subtitle")
    labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert labels[:2] == ["Inside the 80% range (1)", "Outside the 80% range (1)"]


def test_ranges_put_the_best_contract_at_the_top():
    table = pd.DataFrame(
        {"name": ["B", "A"], "terms": "x", "mean": [5, -5], "p10": [0, -9], "p90": [9, 0]}
    )
    axes = charts.plot_ranges(table, "Title", "Subtitle").axes[0]
    bottom, top = axes.get_ylim()
    assert bottom > top  # Row 0, the best contract, is drawn at the top.


def test_surplus_chart_labels_the_median(tmp_path):
    figure = charts.plot_surplus(pd.Series(np.arange(-60.0, 41.0)), "Title", "Subtitle")
    assert "Median\n-$10M" in [text.get_text() for text in figure.axes[0].texts]
    figure.savefig(tmp_path / "chart.png")
    assert (tmp_path / "chart.png").stat().st_size > 0
