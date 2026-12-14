"""
PyBOSSy -- Python Battery Optimization, Sizing and Synthetic data.

The workflow in the proposal (Figure 1.1), in code::

    import pybossy

    market = pybossy.EnergyMarket.from_csv("ak_hub_2025.csv", dt=1/12)
    guess = pybossy.Battery.from_duration(pmax=10, duration=2)

    sized = pybossy.size_battery(guess, market).battery        # LP sizing
    pybossy.backtest("milp", sized, market)                    # accurate dispatch
    sized.compare_models()

    worst = market.synthesize(365, quantiles=(0.9, 1.0))     # scenario analysis
    pybossy.backtest("milp", sized, worst)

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

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pybossy")
except PackageNotFoundError:      # running from a source tree without installing
    __version__ = "0.0.0+unknown"

from .battery import HOURS_PER_DAY, Battery
from .energyMarket import EnergyMarket
from .Dispatch import dispatch
from .Dispatch.dispatch import (
    BacktestResult, DispatchResult, SolverUnavailable, available_solvers,
    backtest, run, run_all, set_default_solver,
)
from . import epSizing, synthetic, horizon_optimization
from .epSizing import SizingResult, size_battery
from .synthetic import JointSVDGenerator

#: The sizing module under a shorter name: ``pybossy.sizing.size_battery``.
sizing = epSizing

__all__ = [
    "__version__", "horizon_optimization",
    "Battery", "EnergyMarket", "HOURS_PER_DAY", "JointSVDGenerator",
    "dispatch", "epSizing", "sizing", "synthetic", "BacktestResult", "DispatchResult", "SizingResult",
    "SolverUnavailable", "available_solvers", "backtest", "run", "run_all",
    "set_default_solver", "size_battery",
]
