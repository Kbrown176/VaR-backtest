from collections.abc import Callable
from typing import NamedTuple

from var_backtest.filtered import filtered_historical_es, filtered_historical_var
from var_backtest.garch import fit_garch
from var_backtest.historical import historical_es, historical_var
from var_backtest.parametric import (
    ewma_es,
    ewma_var,
    normal_es,
    normal_var,
    student_t_es,
    student_t_var,
)


class Model(NamedTuple):
    """The VaR and ES functions of one model, and how to fit it if that is slow."""

    var: Callable
    es: Callable
    fit: Callable | None = None


MODELS = {
    "Historical": Model(historical_var, historical_es),
    "Normal": Model(normal_var, normal_es),
    "Student-t": Model(student_t_var, student_t_es),
    "EWMA": Model(ewma_var, ewma_es),
    "Filtered historical": Model(filtered_historical_var, filtered_historical_es, fit_garch),
}
