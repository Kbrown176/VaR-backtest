"""Count VaR violations for each model on a multi-asset ETF portfolio.

Run from the repository root with: python -m scripts.run_backtest
"""

import pandas as pd

from var_backtest.data import load_prices, portfolio_returns, simple_returns
from var_backtest.historical import historical_var
from var_backtest.parametric import ewma_var, normal_var
from var_backtest.rolling import rolling_forecast, violations

WEIGHTS = {
    "SPY": 0.40,  # US equities
    "EFA": 0.20,  # Developed equities outside the US
    "IEF": 0.25,  # 7-10 year US Treasuries
    "GLD": 0.10,  # Gold
    "DBC": 0.05,  # Broad commodities
}
START, END = "2006-03-01", "2026-12-01"
WINDOW = 500
LEVELS = (0.95, 0.99)
MODELS = {
    "Historical": historical_var,
    "Normal": normal_var,
    "EWMA": ewma_var,
}


def summarise(returns, models, window, levels):
    """Violation counts against the number each model should have produced."""
    rows = []
    for level in levels:
        for name, model in models.items():
            var = rolling_forecast(returns, model, window, level)
            hits = violations(returns, var)
            rows.append(
                {
                    "Level": f"{level:.0%}",
                    "Model": name,
                    "Days": len(hits),
                    "Expected": round(len(hits) * (1 - level), 1),
                    "Violations": int(hits.sum()),
                    "Rate": f"{hits.mean():.2%}",
                    "Average VaR": f"{var.mean():.2%}",
                }
            )
    return pd.DataFrame(rows)


def main():
    prices = load_prices(WEIGHTS, START, END)
    returns = portfolio_returns(simple_returns(prices), WEIGHTS)
    print(f"Portfolio returns from {returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y}")
    print(summarise(returns, MODELS, WINDOW, LEVELS).to_string(index=False))


if __name__ == "__main__":
    main()
