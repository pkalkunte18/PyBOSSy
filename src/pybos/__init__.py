"""
PyBOS -- Python Battery Optimization and Sizing.

The workflow in the proposal (Figure 1.1), in code::

    import pybos

    market = pybos.EnergyMarket.from_csv("ak_hub_2025.csv", dt=1/12)
    guess = pybos.Battery.from_duration(pmax=10, duration=2)

    sized = pybos.size_battery(guess, market).battery        # LP sizing
    pybos.backtest("milp", sized, market)                    # accurate dispatch
    sized.compare_models()

    worst = market.synthesize(365, quantiles=(0.9, 1.0))     # scenario analysis
    pybos.backtest("milp", sized, worst)

Objects
-------
:class:`Battery`
    Specs and time grid; collects dispatch results in ``battery.models``.
:class:`EnergyMarket`
    Day-ahead and real-time prices on a declared timestep.  Real ones come
    from ``from_csv``; synthetic ones from ``market.synthesize`` or
    :class:`JointSVDGenerator`, and are markets like any other.

Every dispatch and sizing function takes ``(battery, market)`` and checks the
two agree on ``dt`` before solving.
"""

from .battery import HOURS_PER_DAY, Battery
from .energyMarket import EnergyMarket
from .Dispatch import dispatch
from .Dispatch.dispatch import (
    BacktestResult, DispatchResult, SolverUnavailable, available_solvers,
    backtest, run, run_all, set_default_solver,
)
from . import epSizing, synthetic
from .epSizing import SizingResult, size_battery
from .synthetic import JointSVDGenerator

#: The sizing module under a shorter name: ``pybos.sizing.size_battery``.
sizing = epSizing

__all__ = [
    "Battery", "EnergyMarket", "HOURS_PER_DAY", "JointSVDGenerator",
    "dispatch", "epSizing", "sizing", "synthetic", "BacktestResult", "DispatchResult", "SizingResult",
    "SolverUnavailable", "available_solvers", "backtest", "run", "run_all",
    "set_default_solver", "size_battery",
]
