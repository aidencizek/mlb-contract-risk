# Model Specification (v1)

This document describes how the MLB Contract Risk Engine turns a player's history
and a contract's terms into a distribution of surplus value. Each section states
what is estimated, how, and why that approach was chosen.

## 1. Purpose

Public contract models usually report a single number, such as a player's projected
value per year. A front office making a five- or ten-year commitment needs the full
range of outcomes: the chance the deal loses value, how bad the downside gets, and
how opt-outs shift risk onto the team. The engine answers this by simulating 10,000
possible careers for the player and pricing each one.

## 2. Data

**Seasons.** Baseball Reference batting WAR via `pybaseball`, 1995 to present,
position players only. Multi-team seasons are combined into one row. Playing time is
measured as `games_share` (games played divided by scheduled games), so the shortened
1995 (144 games) and 2020 (60 games) seasons compare fairly with full ones.

**Contracts.** `data/contracts/free_agents.csv`, entered by hand and checked by
`contract_risk.contracts`. A contract is included when it was signed by a free-agent
position player, guarantees at least 2 years and at least 20 million dollars, and
starts between 2015 and 2027. Each row records the deal as signed, including opt-outs,
options, buyouts, and deferred money.

Excluded in v1: pitchers; players signed from NPB or KBO with no MLB history, since
the model projects from MLB seasons; and two-way players, whose contract pays for
pitching that batting WAR does not measure.

## 3. Overview

The model has two layers:

1. **True talent** is a player's underlying skill. It is never observed directly,
and it changes each year through aging plus random drift.
2. **Observed seasons** equal talent multiplied by playing time, plus single-season
luck.

Each simulated path starts from the player's estimated talent at signing, steps it
forward one season at a time, draws playing time and luck, and converts the resulting
WAR into dollars.

## 4. Components

WAR is split into three components, each measured in runs above average per 600
plate appearances (PA), because they age at different rates:

| Component | Baseball Reference columns | Why it is separate |
|---|---|---|
| Batting | `runs_bat` | Improves until about age 26, then declines faster each year; the largest source of decline |
| Baserunning | `runs_br`, `runs_dp` | Declines slightly from the mid-20s |
| Defense | `runs_defense`, `runs_position` | Declines gradually from the mid-20s; position changes move both columns together |

A season's WAR is its runs above replacement divided by runs per win (RPW):

$$\text{WAR} = \frac{1}{\text{RPW}} \cdot \frac{PA}{600} \left( r_{\text{bat}} + r_{\text{br}} + r_{\text{def}} + r_{\text{rep}} \right)$$

where $r_{\text{rep}}$ is replacement-level runs per 600 PA. Both RPW and
$r_{\text{rep}}$ are measured from regulars (400+ PA) in the latest three seasons.

## 5. Starting Talent

Talent at signing uses a Marcel-style projection (Tango). For each component $c$,
the last three seasons are weighted 5, 4, and 3 by PA, and the result is pulled
toward league average (zero) by mixing in $R_c$ plate appearances of average
performance:

$$\hat{r}_c = \frac{\sum_{k=1}^{3} w_k \, PA_k \, r_{c,k}}{\sum_{k=1}^{3} w_k \, PA_k + R_c}, \qquad w = (5, 4, 3)$$

Noisier components receive a larger $R_c$. Each $R_c$ is chosen to minimize
next-season prediction error, using 1995-2014 seasons for the backtest and all
seasons for current evaluations.

Older seasons are first adjusted for the aging that has happened since, using the curve from section 6.

The estimate is uncertain, so each simulated career starts from a different draw of talent
around it. The size of that uncertainty is measured, not assumed: next season's rate misses the estimate
because the estimate was off, talent drifted, or the season was lucky (section 7). What drift and luck
do not explain is the estimate's own error, about 7 runs per 600 PA for batting, 1.3 for baserunning
and 5 for defense.

## 6. Aging

Each season, talent moves by an age-specific average change plus random drift:

$$r_{c,t+1} = r_{c,t} + \Delta_c(a_t) + \eta_{c,t}, \qquad \eta_{c,t} \sim \mathcal{N}(0, \tau_c^2)$$

$\Delta_c(a)$ comes from the delta method (Lichtman). Every pair of back-to-back
seasons with at least 100 PA in both contributes its change in rate, weighted by the
harmonic mean of the two PA totals:

$$h = \frac{2 \, PA_1 \, PA_2}{PA_1 + PA_2}$$

The raw curve is noisy from one age to the next, so it is smoothed with a quadratic
fit in age, weighted by the number of pairs at each age.

In theory the delta method overstates decline, because players coming off lucky
seasons keep their jobs and then fall back. A corrected curve compares next season's
rate with estimated talent instead, refitting the two together until they agree. In
the backtest (section 12), however, the corrected curve projected far too much WAR
and the plain delta method was more accurate, so the model uses the delta method. The
corrected curve is kept for comparison.

## 7. Separating Drift from Luck

An observed rate is talent plus luck, $y_t = r_t + \varepsilon_t$, with
$\text{Var}(\varepsilon_t) = \sigma^2$. After removing $\Delta(a)$, its year-to-year change is

$$d_t = \eta_t + \varepsilon_{t+1} - \varepsilon_t$$

so $\text{Var}(d_t) = \tau^2 + 2\sigma^2$. Two consecutive changes share the middle
season's luck with opposite signs, so $\text{Cov}(d_t, d_{t+1}) = -\sigma^2$.
Together:

$$\sigma^2 = -\text{Cov}(d_t, d_{t+1}), \qquad \tau^2 = \text{Var}(d_t) + 2\,\text{Cov}(d_t, d_{t+1})$$

Both are estimated for each component from runs of three straight seasons with at
least 400 PA each, so $\sigma$ describes the luck in a full season.

## 8. Playing Time

Next season's `games_share` is drawn from real seasons that followed a similar
situation: the same age (within one year), whether the player played this season, a
similar two-season average of `games_share` with the recent season counted double,
and similar estimated talent. The age range widens when fewer than 50 seasons match.
Missed seasons count as a `games_share` of zero. Drawing from real seasons keeps the actual
pattern of injuries, including the rare lost season, without assuming a bell curve.
Weaker players lose playing time because the matched historical players did. PA equals
`games_share` multiplied by the player's PA per game over the last three seasons, times 162.

## 9. Season Outcome

With $v_t$ the player's total talent in WAR per 600 PA:

$$\text{WAR}_t = \frac{PA_t}{600} \, v_t + \sigma_{\text{WAR}} \sqrt{\frac{PA_t}{600}} \; z_t, \qquad z_t \sim \mathcal{N}(0, 1)$$

$\sigma_{\text{WAR}}$ combines the component luck terms. Luck is included because
the backtest compares against the WAR players actually accumulated.

## 10. Valuation

The team's surplus on one path is

$$S = \sum_{t=1}^{T} \frac{\text{WAR}_t \, P_t - \text{Salary}_t}{(1 + d)^t}, \qquad P_t = P_1 (1 + g)^{t-1}$$

- $P_1$ is the market price of one win in the contract's first season. It is the price
at which free-agent contracts from the latest three classes, taken together, cost exactly
what their expected WAR is worth. Expected WAR comes from this same model.
- $g$ is the yearly growth in that price, measured from the average salary of the 100
highest-paid hitters since 2010.
- $d$ is the team's discount rate, set at 5 percent, with results also shown at
other rates.
- Salary is spread evenly over the guaranteed years. Payment dates for deferred money
are not in the data, so each deferred dollar is assumed to be paid 10 years after the
season it was earned.
- **Opt-outs.** At each opt-out, the player leaves if his projected market value for
the remaining years exceeds his remaining salary. The projection is a regression,
across all simulated paths, of future value on current talent and playing time, so
the decision never uses the path's own future. Player options are treated as opt-outs.
- **Club options** are exercised when projected value exceeds the option price minus
the buyout, since declining also costs money. The guaranteed total is assumed to
include the buyout. **Mutual options** are treated as declined, as they almost always
are in practice.

Opt-outs make the risk one-sided: the player leaves on the good paths and stays on
the bad ones. A single-number model cannot show this.

## 11. Parameters

| Parameter | Meaning | How it is estimated | Step |
|---|---|---|---|
| RPW, $r_{\text{rep}}$ | Runs per win, replacement runs | Baseball Reference seasons | 5 |
| $\Delta_c(a)$ | Average aging by component | Delta method, quadratic smoothing | 5 |
| $\tau_c$, $\sigma_c$ | Talent drift, season luck | Covariance of consecutive changes | 5 |
| Talent error | Uncertainty in starting talent | Next-season miss not explained by drift or luck | 5 |
| `games_share` draws | Playing time | Matched historical seasons | 5 |
| $R_c$ | Pull toward average | Grid search on next-season error | 5 |
| $P_1$, $g$ | Price of a win and its growth | Recent free-agent contracts; top-100 salaries | 6 |
| $d$ | Discount rate | Assumption (5 percent) | 7 |

## 12. Validation

The model is backtested on two groups of free-agent contracts: those signed from 2015 to
2020, and those signed from 2021 to 2026.

- **No look-ahead.** Model parameters are estimated only from seasons before each group
signed: through 2014 for the first and through 2020 for the second. Current evaluations
use all seasons.
- **What is scored.** Predicted WAR over each contract against actual WAR. For
contracts still running, only completed seasons are scored. WAR is scored rather
than dollars because WAR is what the model predicts; dollars are a conversion of it.
- **Metrics.** Calibration: about 80 percent of actual results should fall inside
the predicted 80 percent range. Single-number accuracy: the average miss. Accuracy of
the full distribution: continuous ranked probability score (CRPS).
- **Baselines.** Last season's WAR, and an average of the last three seasons weighted
5/4/3. Both decline by 0.5 WAR per year and assume full playing time.

**Results** (`python -m contract_risk.backtest`):

| | 2015-2020 | 2021-2026 |
|---|---|---|
| Contracts | 53 | 71 |
| Projected WAR / actual WAR | 312 / 268 | 382 / 356 |
| Actual inside the 80 percent range | 70% | 69% |
| Average miss: model | 4.33 | 3.47 |
| Average miss: three-year average | 5.00 | 3.46 |
| Average miss: last season | 6.07 | 4.48 |
| CRPS: model | 3.03 | 2.35 |
| CRPS: model with corrected aging | 3.41 | 2.47 |

**Uncertainty.** Redrawing the contracts with replacement gives 95 percent ranges. The share
inside the 80 percent range is 57 to 81 percent for the first group and 58 to 79 percent for
the second. The model's miss is smaller than the three-year average's by 0.08 to 1.33 WAR in
the first group. In the second, the difference runs from -0.35 to 0.35, so they are tied.

**Choices made after seeing results.** The aging method and the uncertainty in starting talent
(section 5) were chosen using the first group, so its scores are somewhat flattering. The
second group is a fairer test, and the delta method also scores better there.

A new input, such as a Statcast measure, stays in the model only if it improves
these scores.

## 13. Limitations and v2

- Components are simulated independently, although an injury can hurt batting and
defense together.
- Playing time ignores detailed injury history and position; catchers age and rest
differently.
- The 2015-2020 free agents produced 14 percent less WAR than projected, and 70
percent of results fell inside the 80 percent range. Free agents may be harder to
project than other regulars, possibly because they tend to sign after strong seasons.
- The price of a win uses only contracts of at least 2 years and 20 million dollars, so
it runs higher than a price based on all signings. It also ignores the value of opt-outs
and options.
- Clauses that let a team void an opt-out, and options beyond the first one, are not modeled.
- Players who signed from 2021 to 2026 have so far produced 7 percent less WAR than
projected by a model fitted through 2020.
- Surplus ranges treat the price of a win as exact, although its 90 percent range runs
from 16.8 to 19.9 million dollars.
- Statcast skill measures (expected wOBA, barrel rate, sprint speed) begin in 2015
and are planned for v2, along with pitchers and NPB/KBO signings.

## References

- Mitchel Lichtman, "How Do Baseball Players Age?", *The Hardball Times*, 2009.
- Tom Tango, "Marcel the Monkey Forecasting System", tangotiger.net.
- Baseball Reference, ["WAR Explained"](https://www.baseball-reference.com/about/war_explained.shtml).