# MLB Contract Risk Engine

![CI](https://github.com/aidencizek/mlb-contract-risk/actions/workflows/ci.yml/badge.svg)

Most public contract models give one number: *"this player is worth $25M/year."*
Front offices care about the **range of outcomes**: How likely is this deal to go underwater? What does the downside look like in year 5?

This project simulates thousands of possible career paths for a free agent, using aging curves, injury and missed-time risk, and
market growth, to produce a **distribution of surplus value** for any proposed contract.

## Results

![Surplus ranges for recent signings](docs/images/signings.png)

Every recent signing could end in a gain or a loss. The findings, including where the model falls short,
are in [docs/results.md](docs/results.md).

## How It Works

Each player has an uncertain **true talent**, split into batting, baserunning and defense, that ages from season to season.
Each simulated season equals that talent multiplied by playing time, plus single-season luck. The resulting WAR is priced
at the market rate per win and compared with the contract, including opt-outs, options, and deferred money. The full
specification is in [docs/model.md](docs/model.md).

## Backtest

The model was tested on two groups of past free-agent hitters, each time fitted only
on the seasons before they signed:

| | 2015-2020 (53 contracts) | 2021-2026 (71 contracts) |
|---|---|---|
| Projected vs actual WAR | 312 vs 268 | 382 vs 356 |
| Actual inside the 80% range | 70% | 69% |
| Average miss: model | 4.3 WAR | 3.5 WAR |
| Average miss: weighted 3-year average | 5.0 WAR | 3.5 WAR |
| Average miss: last season only | 6.1 WAR | 4.5 WAR |

As a single number, the projection is about as good as a weighted 3-year average on
recent contracts. What the model adds is the range of outcomes, which is slightly
too narrow.
Details are in [docs/model.md](docs/model.md#12-validation).

## Status
v1 is complete and covers free-agent position players.

## v1
- [x] Data pipeline (Baseball Reference WAR via pybaseball, cached locally)
- [x] Free-agent contract dataset, 2015-2027, with validator
- [x] Delta-method aging curve
- [x] Aging curves by component, with smoothing
- [x] Talent drift vs. single-season luck
- [x] Playing-time and missed-time model
- [x] Starting talent (Marcel-style projection)
- [x] Aging curve corrected for luck
- [x] Market price per WAR
- [x] Monte Carlo contract simulator with opt-outs and options
- [x] Backtest on 2015-2020 free-agent classes
- [x] Streamlit dashboard
- [x] Results write-up with charts

## Project Structure
```
src/contract_risk/
  data.py           Download, cache and clean Baseball Reference WAR
  contracts.py      Load and validate the contracts dataset
  lookup.py         Find Baseball Reference player IDs by name
  aging.py          Year-to-year aging curves
  playing_time.py   How much of next season a player plays
  talent.py         Marcel-style starting talent
  fitting.py        Fits aging and talent together
  careers.py        Simulates future seasons of WAR
  market.py         Market price per WAR and its growth
  simulator.py      Surplus-value distribution for a contract
  backtest.py       Scores past projections against what happened
  dashboard.py      Data preparation for the dashboard
  charts.py         Charts for the results page
streamlit_app.py    Interactive dashboard
data/contracts/     Hand-entered free-agent contracts
docs/               Model specification and results
tests/              Unit tests (pytest)
```

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,app]"
pytest
streamlit run streamlit_app.py
```

## Data

WAR data comes from [Baseball Reference](https://www.baseball-reference.com/) and is
downloaded on first use, not stored in this repository. Contract terms were entered
by hand from public sources, linked in `data/contracts/free_agents.csv`.

## Roadmap
Pitchers · Statcast skill indicators · NPB/KBO signings · extension vs. arbitration tool
