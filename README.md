# VaR Backtest

Backtesting historical, parametric and GARCH-filtered Value at Risk (VaR) and Expected Shortfall on a multi-asset portfolio, with Kupiec and Christoffersen tests.

A 99% one-day VaR of 2% says that tomorrow's loss should be larger than 2% on only 1 day in 100. Backtesting checks that claim: forecast VaR every day using only past data, count the days when the loss was larger (violations), and compare the count with what the model promised.

This project is in progress. The [roadmap](#roadmap) shows what is done and what comes next.

## Results so far

The portfolio is 40% US equities (SPY), 20% other developed equities (EFA), 25% US Treasuries (IEF), 10% gold (GLD) and 5% commodities (DBC), rebalanced daily. Each forecast uses the previous 500 trading days. The first forecast is for February 2008 and the last is for 30 November 2026, which gives 4,720 forecasts.

| Level | Model | Expected violations | Actual violations | Rate |
| --- | --- | ---: | ---: | ---: |
| 95% | Historical | 236.0 | 238 | 5.04% |
| 95% | Normal | 236.0 | 243 | 5.15% |
| 95% | EWMA | 236.0 | 267 | 5.66% |
| 99% | Historical | 47.2 | 63 | 1.33% |
| 99% | Normal | 47.2 | 104 | 2.20% |
| 99% | EWMA | 47.2 | 103 | 2.18% |

At 95% the three models look similar. At 99% the two that assume a normal distribution are exceeded more than twice as often as they should be, because daily returns have far more extreme moves than a normal distribution allows.

The historical model's total is closer, but its violations come in clusters: 15 of the 63 fall in 2008 and 9 in 2020, while seven of the other years have none. Counting violations does not catch that, which is why the independence tests are next.

## Models

All VaR figures are positive losses, as a fraction of portfolio value.

- **Historical simulation** takes the quantile of the last 500 losses. It assumes no distribution, but it reacts slowly to changes in volatility.
- **Normal** uses the mean and standard deviation of the last 500 returns.
- **EWMA** also assumes a normal distribution, with a RiskMetrics volatility estimate (decay 0.94) that gives recent days the most weight.

## Running it

```bash
pip install -r requirements.txt
python -m scripts.run_backtest
```

Prices come from Yahoo Finance and are cached in `data/` after the first run. To run the tests:

```bash
python -m pytest
```

The tests include a look-ahead check: a crash is inserted on one day, and every forecast up to and including that day must stay exactly the same.

## Roadmap

- [x] Price data and portfolio returns
- [x] Historical, normal and EWMA VaR
- [x] Rolling out-of-sample forecasts
- [ ] Student-t VaR
- [ ] GARCH(1,1) and filtered historical simulation
- [ ] Expected Shortfall
- [ ] Kupiec and Christoffersen tests
- [ ] Expected Shortfall backtest
- [ ] Charts and full write-up
