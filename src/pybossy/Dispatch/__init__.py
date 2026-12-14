"""
The PyBOSSy dispatch models.

Each ``d_*`` module solves the same arbitrage problem with a different
treatment of charge/discharge exclusivity, and every one has the same entry
point, ``run(battery, market, ...)``.  The shared machinery -- inputs,
solvers, results, backtests -- is in :mod:`.dispatch`.

    from pybossy.Dispatch import dispatch, d_relaxLP

    d_relaxLP.run(battery, market)                 # one horizon
    dispatch.run("milp", battery, market)          # the same, by name
    dispatch.backtest("relaxLP", battery, market)  # every day of the market
    dispatch.run_all(battery, market, days=7)      # every model, compared
"""

from . import dispatch
from .dispatch import (
    BacktestResult, DispatchResult, ModelUnavailable, SolverUnavailable,
    LP_MODELS, MODEL_NAMES, available_solvers, backtest, model_module, run,
    run_all, set_default_solver,
)
from . import d_composite, d_milp, d_nlp, d_relaxLP, d_robustLP, d_warmNLP

__all__ = [
    "dispatch", "d_composite", "d_milp", "d_nlp", "d_relaxLP", "d_robustLP",
    "d_warmNLP", "BacktestResult", "DispatchResult", "ModelUnavailable",
    "SolverUnavailable", "LP_MODELS", "MODEL_NAMES", "available_solvers",
    "backtest", "model_module", "run", "run_all", "set_default_solver",
]
