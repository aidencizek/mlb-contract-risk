# MLB Contract Risk Engine

![CI](https://github.com/aidencizek/mlb-contract-risk/actions/workflows/ci.yml/badge.svg)

Most public contract models give one number: *"this player is worth $25M/year."*
Front offices care about the **range of outcomes**: How likely is this deal to go underwater? What does the downside look like in year 5?

This project simulates thousands of possible career paths for a free agent, using aging curves, injury and missed-time risk, and
market growth, to produce a **distribution of surplus value** for any proposed contract.

## Status
🚧 In development. v1 targets free-agent position players.

## Planned v1
- [ ] Data pipeline (pybaseball + historical contracts)
- [ ] Aging curve model
- [ ] Missed-time / injury model
- [ ] Monte Carlo contract simulator
- [ ] Backtest on 2015-2020 free agent classes
- [ ] Streamlit dashboard

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Roadmap
Pitchers · opt-out and buyout valuation · extension vs. arbitration tool