from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter


class GarchParams(NamedTuple):
    """Parameters of variance_t = omega + alpha * r_(t-1)^2 + beta * variance_(t-1)."""

    omega: float
    alpha: float
    beta: float


def garch_variance(returns, params):
    """Conditional variance of each day in the window, then of the next day.

    The result has one more element than returns: element t uses only the
    returns before t, and the last element is the forecast. The first day has
    no past, so it starts at the average squared return. The mean return is
    taken as zero, as it is for EWMA.
    """
    omega, alpha, beta = params
    squared = np.asarray(returns, dtype=float) ** 2
    start = squared.mean()
    # The GARCH recursion is a first-order linear filter, so SciPy can run it
    # in compiled code. A Python loop would dominate the time taken to fit.
    rest, _ = lfilter([1.0], [1.0, -beta], omega + alpha * squared, zi=[beta * start])
    return np.concatenate([[start], rest])


def log_likelihood(returns, params):
    """Log-likelihood of the returns if each is normal given its variance."""
    returns = np.asarray(returns, dtype=float)
    variance = garch_variance(returns, params)[:-1]
    return float(-0.5 * np.sum(np.log(2 * np.pi * variance) + returns**2 / variance))


def fit_garch(returns):
    """GARCH(1,1) parameters by normal maximum likelihood.

    Real returns are not normal even after allowing for changing volatility,
    but the estimates are still consistent (Bollerslev and Wooldridge, 1992).
    alpha + beta is kept below 1 so that variance reverts to a finite average.
    """
    returns = np.asarray(returns, dtype=float)
    # Daily variances are around 0.0001, which is awkward for an optimiser, so
    # fit to returns with a mean square of 1 and scale omega back afterwards
    scale = np.sqrt(np.mean(returns**2))
    if scale == 0:
        raise ValueError("Cannot fit a GARCH model to returns that are all zero")
    scaled = returns / scale

    # The likelihood can be flat or have more than one peak in a short window,
    # so try a few starting points and keep the best
    fits = [
        minimize(
            lambda params: -log_likelihood(scaled, params) / len(scaled),
            x0=(1 - alpha - beta, alpha, beta),
            method="SLSQP",
            options={"ftol": 1e-10, "maxiter": 200},
            bounds=[(1e-6, 10), (0, 1), (0, 1)],
            constraints={"type": "ineq", "fun": lambda params: 0.9999 - params[1] - params[2]},
        )
        for alpha, beta in [(0.05, 0.90), (0.10, 0.80), (0.20, 0.50)]
    ]
    converged = [fit for fit in fits if fit.success]
    if not converged:
        raise RuntimeError("GARCH estimation did not converge")
    omega, alpha, beta = min(converged, key=lambda fit: fit.fun).x
    return GarchParams(float(omega * scale**2), float(alpha), float(beta))
