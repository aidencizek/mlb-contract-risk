"""MLB Contract Risk Engine: an interactive view of the surplus-value simulation.

Run locally with: streamlit run streamlit_app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from contract_risk.backtest import FIT_THROUGH, LAST_CLASS, backtest, score
from contract_risk.careers import fit_career_model
from contract_risk.contracts import load_contracts, parse_opt_outs
from contract_risk.dashboard import (
    actual_war,
    custom_contract,
    describe_terms,
    price_in,
    without_opt_outs,
)
from contract_risk.data import build_player_seasons, load_bwar_bat, modern_seasons
from contract_risk.market import contract_seasons, price_per_war, salary_growth
from contract_risk.simulator import simulate_contract, summarize

st.set_page_config(page_title="MLB Contract Risk Engine", page_icon="⚾️", layout="wide")


@st.cache_data(show_spinner="Loading Baseball Reference seasons...")
def load_seasons() -> pd.DataFrame:
    return modern_seasons(build_player_seasons(load_bwar_bat()))


@st.cache_resource(show_spinner="Fitting the career model...")
def load_market():
    """Fit the model on every season and price a win from the latest contracts."""
    seasons = load_seasons()
    model = fit_career_model(seasons)
    growth = salary_growth(seasons)
    price_season = int(seasons["year_ID"].max()) + 1
    contracts = load_contracts()
    latest = contracts[contracts["first_season"] > price_season - 3]
    table = contract_seasons(latest, model, np.random.default_rng(0))
    return model, growth, price_season, price_per_war(table, price_season, growth)


@st.cache_data(show_spinner="Simulating 10,000 careers...")
def simulate(contract: pd.Series) -> pd.DataFrame:
    model, growth, price_season, price = load_market()
    first_price = price_in(int(contract["first_season"]), price, price_season, growth)
    return simulate_contract(contract, model, first_price, growth, np.random.default_rng(0))


@st.cache_data(show_spinner="Running the backtest...")
def run_backtest() -> pd.DataFrame:
    model = fit_career_model(load_seasons(), fit_through=FIT_THROUGH)
    contracts = load_contracts()
    return backtest(
        contracts[contracts["first_season"] <= LAST_CLASS], model, np.random.default_rng(0)
    )


def millions(value: float, digits: int = 0) -> str:
    """Format dollars as millions, such as -$89M."""
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value) / 1e6:,.{digits}f}M"


def show_results(contract: pd.Series) -> None:
    """Summary numbers and the surplus distribution for one contract."""
    results = simulate(contract)
    summary = summarize(results)
    st.caption(describe_terms(contract))

    columns = st.columns(6)
    columns[0].metric("Average surplus", millions(summary["mean"]))
    columns[1].metric("Bad case (10th pct)", millions(summary["p10"]))
    columns[2].metric("Median", millions(summary["median"]))
    columns[3].metric("Good case (90th pct)", millions(summary["p90"]))
    columns[4].metric("Chance the team loses", f"{summary['chance_of_loss']:.0%}")
    columns[5].metric("Expected WAR", f"{summary['war']:.1f}")

    surplus = results["surplus"] / 1e6
    figure = px.histogram(surplus, nbins=80, labels={"value": "Surplus to the team ($M)"})
    figure.update_traces(marker_color="#4C78A8")
    figure.add_vline(x=0, line_color="black")
    for value, label in [
        (summary["p10"], "10th"),
        (summary["median"], "median"),
        (summary["p90"], "90th"),
    ]:
        figure.add_vline(x=value / 1e6, line_dash="dash", line_color="gray", annotation_text=label)
    figure.update_layout(showlegend=False, yaxis_title="Simulated careers", bargap=0.02)
    st.plotly_chart(figure, width="stretch")

    if parse_opt_outs(contract["opt_out_after"]):
        kept = summarize(simulate(without_opt_outs(contract)))
        st.markdown(
            f"**Opt-outs.** He opts out in {summary['chance_of_opt_out']:.0%} of careers, almost "
            f"always the good ones. Without them the average surplus would be "
            f"{millions(kept['mean'])}, so the opt-outs cost the team "
            f"**{millions(kept['mean'] - summary['mean'])}**."
        )


seasons = load_seasons()
model, growth, price_season, price = load_market()

st.title("MLB Contract Risk Engine")
st.markdown(
    "Simulates 10,000 possible careers for a free-agent hitter and prices each one, so a "
    "contract shows its **full range of outcomes**, not a single number."
)
st.caption(
    f"Seasons through {price_season - 1}. One win costs {millions(price, 1)} in {price_season}, "
    f"rising {growth:.1%} a year. Surplus is in today's dollars, discounted 5% a year."
)

signed, build, history = st.tabs(["Signed contracts", "Build a contract", "Backtest"])

with signed:
    contracts = load_contracts().sort_values(["first_season", "total_usd"], ascending=False)
    labels = contracts["name"] + " (" + contracts["first_season"].astype(str) + ")"
    choice = st.selectbox("Contract", contracts.index, format_func=labels.get)
    contract = contracts.loc[choice]
    show_results(contract)
    war, played = actual_war(seasons, contract)
    if played:
        st.info(
            f"{played} of {int(contract['years'])} seasons played so far, worth "
            f"{war:.1f} WAR. The projection uses only seasons before {int(contract['first_season'])}."
        )

with build:
    recent = seasons[seasons["year_ID"] == price_season - 1].sort_values("WAR", ascending=False)
    players = dict(zip(recent["player_ID"], recent["name_common"], strict=True))
    left, right = st.columns(2)
    player_id = left.selectbox("Player", list(players), format_func=players.get)
    years = left.slider("Years", 2, 12, 5)
    total = right.number_input("Total guarantee ($M)", 20.0, 800.0, 100.0, step=5.0)
    seasons_covered = list(range(price_season, price_season + years - 1))
    opt_outs = right.multiselect("Player may opt out after", seasons_covered)
    show_results(
        custom_contract(player_id, players[player_id], price_season, years, total * 1e6, opt_outs)
    )

with history:
    st.markdown(
        f"The model was fitted only on seasons through {FIT_THROUGH}, then used to project "
        f"every free agent signed from {FIT_THROUGH + 1} to {LAST_CLASS}."
    )
    results = run_backtest()
    summary = score(results)
    columns = st.columns(3)
    columns[0].metric(
        "Inside the 80% range", f"{summary['inside_80_range']:.0%}", help="Target: 80%"
    )
    columns[1].metric(
        "Projected vs actual WAR", f"{summary['projected_war']:.0f} vs {summary['actual_war']:.0f}"
    )
    columns[2].metric(
        "Error (CRPS)",
        f"{summary['crps']:.2f}",
        f"{summary['crps'] - summary['naive_crps']:.2f} vs naive",
        delta_color="inverse",
    )
    # Each contract's 80% range as a vertical bar, with a gap (NaN) between bars.
    bars_x = np.repeat(results["projected"].to_numpy(), 3)
    bars_y = np.column_stack([results["p10"], results["p90"], np.full(len(results), np.nan)])
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=bars_x,
            y=bars_y.ravel(),
            mode="lines",
            line={"color": "lightgray", "width": 3},
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=results["projected"],
            y=results["actual"],
            mode="markers",
            text=results["name"] + " (" + results["first_season"].astype(str) + ")",
            marker={"color": np.where(results["inside"], "#4C78A8", "#E45756"), "size": 8},
            hovertemplate="%{text}<br>Projected %{x:.1f}, actual %{y:.1f} WAR<extra></extra>",
        )
    )
    top = results[["p90", "actual"]].max().max()
    figure.add_trace(
        go.Scatter(x=[0, top], y=[0, top], mode="lines", line={"dash": "dot", "color": "gray"})
    )
    figure.update_layout(
        showlegend=False,
        xaxis_title="Projected WAR",
        yaxis_title="Actual WAR",
        height=500,
    )
    st.plotly_chart(figure, width="stretch")
    st.caption(
        "Each gray bar is a contract's 80% range. Red points fell outside it. Points below "
        "the dotted line did worse than projected."
    )
