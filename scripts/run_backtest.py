"""Backtest VaR and Expected Shortfall models on a multi-asset ETF portfolio.

Run from the repository root with: python -m scripts.run_backtest
"""

import pandas as pd

from var_backtest.coverage import conditional_coverage_test, independence_test, kupiec_test
from var_backtest.data import load_prices, portfolio_returns, simple_returns
from var_backtest.es_backtest import acerbi_szekely_test, mcneil_frey_test
from var_backtest.models import MODELS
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
VAR_LEVELS = (0.95, 0.99)
ES_LEVEL = 0.975  # The level Basel uses for Expected Shortfall


def format_p(p_value):
    return "<0.001" if p_value < 0.001 else f"{p_value:.3f}"


def summarise_var(returns, models, window, levels):
    """Violation counts against the number promised, with p-values.

    A p-value below 0.05 is the usual threshold for rejecting a model.
    """
    rows = []
    for level in levels:
        for name, model in models.items():
            var = rolling_forecast(returns, model.var, window, level, fit=model.fit)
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
                    "Kupiec p": format_p(kupiec_test(hits, level).p_value),
                    "Independence p": format_p(independence_test(hits).p_value),
                    "Combined p": format_p(conditional_coverage_test(hits, level).p_value),
                }
            )
    return pd.DataFrame(rows)


def summarise_es(returns, models, window, level):
    """Average loss on violation days against the ES forecast, with p-values.

    Loss / ES is averaged over the violation days, and should be 1.
    McNeil-Frey tests that ratio. Acerbi-Szekely tests the size and number of
    violations together.
    """
    rows = []
    for name, model in models.items():
        var = rolling_forecast(returns, model.var, window, level, fit=model.fit)
        es = rolling_forecast(returns, model.es, window, level, fit=model.fit)
        hits = violations(returns, var)
        losses = -returns.loc[var.index][hits]
        size, joint = mcneil_frey_test(returns, var, es), acerbi_szekely_test(returns, var, es, level)
        rows.append(
            {
                "Level": f"{level:.1%}",
                "Model": name,
                "Violations": int(hits.sum()),
                "Average loss": f"{losses.mean():.2%}",
                "Average ES": f"{es[hits].mean():.2%}",
                "Loss / ES": f"{(losses / es[hits]).mean():.2f}",
                "McNeil-Frey p": format_p(size.p_value),
                "Acerbi-Szekely p": format_p(joint.p_value),
            }
        )
    return pd.DataFrame(rows)


def load_portfolio():
    """Daily returns of the ETF portfolio."""
    prices = load_prices(WEIGHTS, START, END)
    return portfolio_returns(simple_returns(prices), WEIGHTS)


def main():
    returns = load_portfolio()
    print(f"Portfolio returns from {returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y}")
    print("\nValue at Risk")
    print(summarise_var(returns, MODELS, WINDOW, VAR_LEVELS).to_string(index=False))
    print("\nExpected Shortfall on days when VaR was exceeded")
    print(summarise_es(returns, MODELS, WINDOW, ES_LEVEL).to_string(index=False))


if __name__ == "__main__":
    main()
