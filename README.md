# VaR Backtest

Backtesting historical, parametric and GARCH-filtered Value at Risk (VaR) and Expected Shortfall on a multi-asset portfolio, with Kupiec and Christoffersen tests.

A 99% one-day VaR of 2% says that tomorrow's loss should be larger than 2% on only 1 day in 100. Backtesting checks that claim: forecast VaR every day using only past data, count the days when the loss was larger (violations), and compare the count with what the model promised.

This project is in progress. The [roadmap](#roadmap) shows what is done and what comes next.

## Results so far

The portfolio is 40% US equities (SPY), 20% other developed equities (EFA), 25% US Treasuries (IEF), 10% gold (GLD) and 5% commodities (DBC), rebalanced daily. Each forecast uses the previous 500 trading days. The first forecast is for February 2008 and the last is for 30 November 2026, which gives 4,720 forecasts.

### Value at Risk

| Model | 95% violations (236 expected) | Rate | 99% violations (47 expected) | Rate |
| --- | ---: | ---: | ---: | ---: |
| Historical | 238 | 5.04% | 63 | 1.33% |
| Normal | 243 | 5.15% | 104 | 2.20% |
| Student-t | 303 | 6.42% | 84 | 1.78% |
| EWMA | 267 | 5.66% | 103 | 2.18% |
| Filtered historical | 238 | 5.04% | 50 | 1.06% |

At 99% the normal and EWMA models are exceeded more than twice as often as they should be, because daily returns have far more extreme moves than a normal distribution allows.

Fat tails alone do not fix this. The Student-t improves the 99% count but makes the 95% count worse: with the volatility held fixed, a fatter tail has to be paid for by a thinner middle, which lowers VaR closer in. It also still reacts slowly, with 20 of its 84 violations at 99% falling in 2008.

Filtered historical simulation handles both problems. It has 3 violations in 2008, where plain historical simulation has 15, and never more than 6 in a year. The result does not hinge on the settings: windows of 250, 500 and 1,000 days and refits every 5, 21 and 63 days all give violation rates between 1.04% and 1.11%.

### Expected Shortfall

VaR says how often a loss is exceeded, not how bad it is when that happens. Expected Shortfall (ES) forecasts the average loss on those days. The table takes the days when each model's 97.5% VaR was exceeded and compares the actual average loss with the ES forecast. A ratio above 1 means losses were worse than forecast.

| Model | Violations (118 expected) | Average loss | Average ES | Loss / ES |
| --- | ---: | ---: | ---: | ---: |
| Historical | 130 | 2.13% | 1.96% | 1.09 |
| Normal | 156 | 1.97% | 1.45% | 1.36 |
| Student-t | 166 | 1.96% | 1.78% | 1.10 |
| EWMA | 161 | 1.67% | 1.43% | 1.17 |
| Filtered historical | 119 | 1.78% | 1.74% | 1.02 |

These are raw comparisons. Whether the differences are statistically significant is what the Kupiec, Christoffersen and ES tests on the roadmap are for.

## Models

All VaR and ES figures are positive losses, as a fraction of portfolio value.

- **Historical simulation** takes the quantile of the last 500 losses. It assumes no distribution, but it reacts slowly to changes in volatility.
- **Normal** uses the mean and standard deviation of the last 500 returns.
- **Student-t** keeps the same mean and standard deviation but has fatter tails, with the degrees of freedom estimated by maximum likelihood.
- **EWMA** assumes a normal distribution with a RiskMetrics volatility estimate (decay 0.94) that gives recent days the most weight.
- **Filtered historical simulation** fits a GARCH(1,1) model,

$$\sigma_t^2 = \omega + \alpha\, r_{t-1}^2 + \beta\, \sigma_{t-1}^2,$$

divides each past return by its own volatility, multiplies it by tomorrow's forecast, and then applies historical simulation. GARCH handles changing volatility and the data supplies the shape of the tail. The parameters are re-estimated every 21 days and the volatility is updated daily.

## Running it

```bash
pip install -r requirements.txt
python -m scripts.run_backtest
```

Prices come from Yahoo Finance and are cached in `data/` after the first run. To run the tests:

```bash
python -m pytest
```

The tests include a look-ahead check: a crash is inserted on one day, and every forecast up to and including that day must stay exactly the same. The closed-form ES formulas are checked against numerical integration, and the GARCH estimates against simulated data with known parameters.

## Roadmap

- [x] Price data and portfolio returns
- [x] Historical, normal and EWMA VaR
- [x] Rolling out-of-sample forecasts
- [x] Student-t VaR
- [x] GARCH(1,1) and filtered historical simulation
- [x] Expected Shortfall
- [ ] Kupiec and Christoffersen tests
- [ ] Expected Shortfall backtest
- [ ] Charts and full write-up
