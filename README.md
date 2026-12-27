# VaR Backtest

[![tests](https://github.com/Kbrown176/VaR-backtest/actions/workflows/tests.yml/badge.svg)](https://github.com/Kbrown176/VaR-backtest/actions/workflows/tests.yml)

A Python project that forecasts Value at Risk (VaR) and Expected Shortfall (ES) for a multi-asset portfolio with five different models, then tests statistically whether each model's forecasts held up over 4,720 trading days from 2008 to 2026.

A 99% one-day VaR of 2% claims that tomorrow's loss will be larger than 2% on only 1 day in 100. ES forecasts the average loss on those days. Backtesting checks both claims against what happened, using only data that was available when each forecast was made.

## Features

- Five models: historical simulation, normal, Student-t, EWMA and filtered historical simulation
- A GARCH(1,1) model estimated by maximum likelihood, written from scratch with NumPy and SciPy
- Rolling out-of-sample forecasts, with tests that no future data leaks in
- Kupiec and Christoffersen tests of VaR
- McNeil-Frey and Acerbi-Szekely tests of ES
- 122 unit tests

## Results

The portfolio is 40% US equities (SPY), 20% other developed equities (EFA), 25% US Treasuries (IEF), 10% gold (GLD) and 5% commodities (DBC), rebalanced daily. Each forecast uses the previous 500 trading days.

### Value at Risk

![Violations above the expected number](images/excess_violations.png)

A violation is a day when the loss was larger than VaR. The chart shows the running count of 99% VaR violations minus the number expected, so a good model stays near zero. The normal and Student-t models jump upwards whenever markets sell off, while EWMA drifts up steadily.

| Model | Violations (47 expected) | Rate | Kupiec p | Independence p |
| --- | ---: | ---: | ---: | ---: |
| Historical | 63 | 1.33% | 0.028 | <0.001 |
| Normal | 104 | 2.20% | <0.001 | <0.001 |
| Student-t | 84 | 1.78% | <0.001 | <0.001 |
| EWMA | 103 | 2.18% | <0.001 | 0.033 |
| Filtered historical | 50 | 1.06% | 0.685 | 0.002 |

A p-value below 0.05 is evidence against the model. Three things stand out:

- **Fat tails are not enough.** The Student-t has fewer violations than the normal, but it still reacts slowly: 20 of its 84 violations came in 2008.
- **Tracking volatility is not enough either.** EWMA adapts quickly but assumes normal shocks, so it is exceeded about as often as the plain normal.
- **Filtered historical simulation does both**, and is the only model with an acceptable number of violations. At the 95% level it passes every test.

It is not perfect. At 99% it fails the independence test, because 4 of its 50 violations came the day after another, when chance would give about 0.5. They fall in the sell-offs of August 2015, February 2018 and April 2025. GARCH only learns about a shock after it has happened, so the second day of a sudden sell-off can still catch it out.

![VaR forecasts through 2020](images/crash_2020.png)

The 2020 crash shows the difference. Historical VaR had 8 violations in under four weeks, then stayed high for the rest of the year because the crash remained in its window. Filtered historical VaR had 2 in the same period, tripled within days, and came back down as markets calmed.

### Expected Shortfall

ES is tested at 97.5%, the level Basel rules use for market risk. Loss / ES is the average ratio of the actual loss to the ES forecast on violation days, and should be 1.

| Model | Violations (118 expected) | Loss / ES | McNeil-Frey p | Acerbi-Szekely p |
| --- | ---: | ---: | ---: | ---: |
| Historical | 130 | 1.11 | 0.001 | 0.018 |
| Normal | 156 | 1.36 | <0.001 | <0.001 |
| Student-t | 166 | 1.11 | 0.001 | <0.001 |
| EWMA | 161 | 1.20 | <0.001 | <0.001 |
| Filtered historical | 119 | 1.05 | 0.036 | 0.271 |

Every model underestimates how bad the worst days are. The normal model is furthest out, with losses 36% larger than forecast on average. Filtered historical simulation is closest at 5%, which is a borderline failure of the McNeil-Frey test and a pass on the joint test.

### Sensitivity

With windows of 250, 500 and 1,000 days, filtered historical simulation has 99% violation rates of 1.11%, 1.06% and 1.04%, so the VaR result does not depend on the window. ES needs more data: with 250 days the model fails both ES tests, and with 1,000 it passes both.

## Methods

### Models

All VaR and ES figures are positive losses, as a fraction of portfolio value.

- **Historical simulation** uses the empirical quantile of the last 500 losses. The quantile rule is chosen so that, for independent returns, VaR is exceeded as often as promised.
- **Normal** uses the sample mean and standard deviation.
- **Student-t** has the same mean and standard deviation with fatter tails. The degrees of freedom are estimated by maximum likelihood.
- **EWMA** is a normal model with RiskMetrics volatility, using a decay factor of 0.94.
- **Filtered historical simulation** divides past returns by their GARCH volatility, rescales them to tomorrow's volatility forecast, and applies historical simulation to the result.

### GARCH

Volatility follows a GARCH(1,1) process:

$$\sigma_t^2 = \omega + \alpha\, r_{t-1}^2 + \beta\, \sigma_{t-1}^2$$

The parameters maximise the normal likelihood subject to $\alpha + \beta < 1$. They are re-estimated every 21 trading days, while the volatility forecast is updated daily. The recursion is a linear filter, so it runs in compiled SciPy code and a fit takes a few milliseconds.

### Tests of VaR

- **Kupiec** compares the likelihood of the observed number of violations at the promised rate and at the observed rate.
- **Christoffersen** compares the violation rate on days after a violation with the rate on other days. It also combines with Kupiec into a joint test.

### Tests of ES

- **McNeil-Frey** tests whether losses on violation days are as large on average as ES says.
- **Acerbi-Szekely** tests the number and size of violations together.

Both use a one-sided bootstrap p-value, which works for models with no explicit distribution, such as historical simulation.

## Project structure

```
VaR-backtest/
├── var_backtest/
│   ├── data.py            # prices, returns and portfolio returns
│   ├── historical.py      # historical simulation
│   ├── parametric.py      # normal, Student-t and EWMA
│   ├── garch.py           # GARCH(1,1) estimation
│   ├── filtered.py        # filtered historical simulation
│   ├── models.py          # the five models in one place
│   ├── rolling.py         # rolling out-of-sample forecasts
│   ├── coverage.py        # Kupiec and Christoffersen tests
│   └── es_backtest.py     # McNeil-Frey and Acerbi-Szekely tests
├── scripts/               # backtest tables and charts
├── tests/                 # pytest suite
├── images/                # charts used in this README
└── requirements.txt
```

## Installation

Python 3.12 or newer is needed.

```bash
git clone https://github.com/Kbrown176/VaR-backtest.git
cd VaR-backtest
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

To reproduce the tables and charts:

```bash
python -m scripts.run_backtest
python -m scripts.make_charts
```

Prices are downloaded from Yahoo Finance on the first run and cached in `data/`.

To backtest a model on your own daily returns, held in a pandas Series:

```python
from var_backtest.coverage import kupiec_test
from var_backtest.filtered import filtered_historical_var
from var_backtest.garch import fit_garch
from var_backtest.rolling import rolling_forecast, violations

var = rolling_forecast(returns, filtered_historical_var, window=500, level=0.99, fit=fit_garch)
hits = violations(returns, var)
kupiec_test(hits, level=0.99)
```

## Testing

Run the suite with `python -m pytest`. Among other things, it checks that:

- a crash inserted on one day changes no forecast up to and including that day;
- the closed-form ES formulas match numerical integration of VaR;
- GARCH estimation recovers known parameters from simulated data;
- the Kupiec test reproduces published acceptance ranges, and the Acerbi-Szekely statistic its published critical value;
- each backtest rejects a correct model about 5% of the time.

## Limitations and extensions

- **Fixed weights.** The portfolio is rebalanced daily with no trading costs.
- **One-day horizon.** Regulatory capital uses longer horizons, which need more than scaling by the square root of time when volatility changes.
- **Symmetric volatility.** GARCH(1,1) reacts equally to gains and losses, but equity volatility rises more after losses. A GJR-GARCH model would capture that.
- **Portfolio-level modelling.** Returns are modelled for the portfolio as a whole, so the results say nothing about which asset the risk comes from.
- **Possible extensions:** extreme value theory for the tail, a multivariate model such as DCC-GARCH, and overlapping 10-day forecasts.

## References

- Acerbi, C. and Szekely, B. (2014). Back-testing Expected Shortfall. *Risk*.
- Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). VaR without Correlations for Portfolios of Derivative Securities. *Journal of Futures Markets*.
- Bollerslev, T. (1986). Generalized Autoregressive Conditional Heteroskedasticity. *Journal of Econometrics*.
- Christoffersen, P. (1998). Evaluating Interval Forecasts. *International Economic Review*.
- Kupiec, P. (1995). Techniques for Verifying the Accuracy of Risk Measurement Models. *Journal of Derivatives*.
- McNeil, A. and Frey, R. (2000). Estimation of Tail-Related Risk Measures for Heteroscedastic Financial Time Series: An Extreme Value Approach. *Journal of Empirical Finance*.

## Author

Killian Brown | [LinkedIn](https://linkedin.com/in/killian-brown)
