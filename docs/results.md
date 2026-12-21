# Results

What the model says about recent free-agent contracts, and how well it has done on past ones.
**Surplus** is the market value of a player's WAR minus what he is paid, in today's dollars.
Results use seasons through 2026 and contracts entered as of December 2026.

## One contract, 10,000 careers

![Surplus distribution for Juan Soto's contract](images/soto.png)

Juan Soto's 15-year, $765M contract loses the Mets $26M on average, about 3 percent of its price.
The average hides the risk: one career in ten loses more than $324M, and one in ten gains more
than $290M.

His opt-out makes the deal worse for the team. He uses it in 16 percent of careers, mostly the
good ones, which costs the Mets about $17M on average.

## Recent signings

![Surplus ranges for recent signings](images/signings.png)

- **Best average:** Seiya Suzuki (+$22M), Tyler Stephenson (+$21M) and Mike Yastrzemski (+$19M).
- **Worst average:** Kyle Schwarber (-$67M), Pete Alonso (-$61M) and Bo Bichette (-$35M).
- **No sure things:** all 20 ranges include both a gain and a loss. Even Schwarber's contract
comes out ahead in 19 percent of careers.

The price of a win comes from contracts starting in 2025 to 2027, including these, so surplus
shows which deals look better or worse than the market, not whether the market is right.

## Does it work?

![Backtest of 2015-2020 free agents](images/backtest.png)

The model was fitted only on seasons through 2014, then used to project 53 free
agents who signed from 2015 to 2020. Its average miss was 4.3 WAR per contract,
against 5.0 for a weighted average of each player's last three seasons.

A second test used 71 contracts from 2021 to 2026, with the model fitted through
2020. There the two tied at 3.5 WAR. The model's value is the range of outcomes,
not a better single guess.

## Where it falls short

- **Ranges are too narrow.** About 70 percent of results landed inside the 80 percent range in both tests.
- **It was too optimistic.** It projected 312 WAR for the 2015-2020 group, and the players produced 268.
- **It missed some stars badly.** Jason Heyward (28 projected, 11 actual) and Anthony Rendon
(22 projected, 4 actual) fell short, while Nelson Cruz (3 projected, 17 actual) beat his range.

The method and its other limits are in [model.md](model.md). To rebuild the charts, run
`python -m contract_risk.charts`.