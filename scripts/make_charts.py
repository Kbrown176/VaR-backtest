"""Draw the charts used in the README.

Run from the repository root with: python -m scripts.make_charts
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from scripts.run_backtest import WINDOW, load_portfolio
from var_backtest.models import MODELS
from var_backtest.rolling import rolling_forecast, violations

LEVEL = 0.99
IMAGES = Path("images")

# One colour per model, the same in every chart
COLOURS = {
    "Filtered historical": "#257de0",
    "Historical": "#f47230",
    "Normal": "#00b894",
    "Student-t": "#f2a600",
    "EWMA": "#ee7fac",
}
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
RETURNS = "#bdbdbd"


def style(ax, **legend):
    # A white box behind the legend stops gridlines running through it
    ax.legend(
        facecolor="white", edgecolor="none", framealpha=1, fontsize=9, labelcolor=MUTED, **legend
    )
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def plot_crash(returns, forecasts, start="2020-01-01", end="2020-12-31"):
    """Returns against the VaR of a slow and a fast model through March 2020."""
    names = ["Historical", "Filtered historical"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), dpi=200, sharex=True, sharey=True)
    for ax, name in zip(axes, names, strict=True):
        var = forecasts[name].loc[start:end]
        actual = returns.loc[var.index]
        hits = violations(returns, var)
        ax.bar(actual.index, 100 * actual, width=1.0, color=RETURNS, label="Daily return")
        ax.plot(var.index, -100 * var, color=COLOURS[name], linewidth=2, label="99% VaR")
        ax.scatter(
            actual.index[hits], 100 * actual[hits], s=45, color=INK, edgecolor="white",
            linewidth=1.5, zorder=3, label="Violation",
        )
        ax.set_title(f"{name}: {hits.sum()} violations", color=INK, loc="left", fontsize=11)
        ax.set_ylabel("Daily return (%)", color=MUTED)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.set_yticks([-10, -5, 0, 5])
        style(ax, loc="lower right", ncols=3)
    fig.suptitle(
        "Filtered historical VaR reacts to a crash and recovers from it",
        color=INK, x=0.01, ha="left", fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(IMAGES / "crash_2020.png")


def plot_excess_violations(returns, forecasts):
    """Running count of violations above the number each model promised."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    ends = {}
    for name, colour in COLOURS.items():
        hits = violations(returns, forecasts[name])
        excess = hits.cumsum() - (1 - LEVEL) * np.arange(1, len(hits) + 1)
        ends[name] = excess.iloc[-1]
        ax.plot(excess.index, excess, color=colour, linewidth=2, label=name)
    ax.axhline(0, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)

    # Label each line at its end, moving a label up if it would touch the last
    height = -np.inf
    for name in sorted(ends, key=ends.get):
        height = max(ends[name], height + 2.8)
        ax.annotate(
            name, (returns.index[-1], height), xytext=(6, 0), textcoords="offset points",
            va="center", fontsize=9, color=MUTED, annotation_clip=False,
        )
    ax.set_title(
        "Only filtered historical VaR keeps to its promised number of violations",
        color=INK, loc="left", fontsize=12,
    )
    ax.set_ylabel("99% VaR violations minus expected", color=MUTED)
    ax.margins(x=0)
    style(ax, loc="upper left")
    fig.tight_layout()
    fig.savefig(IMAGES / "excess_violations.png")


def main():
    returns = load_portfolio()
    forecasts = {
        name: rolling_forecast(returns, model.var, WINDOW, LEVEL, fit=model.fit)
        for name, model in MODELS.items()
    }
    IMAGES.mkdir(exist_ok=True)
    plot_crash(returns, forecasts)
    plot_excess_violations(returns, forecasts)
    print(f"Saved charts to {IMAGES}/")


if __name__ == "__main__":
    main()
