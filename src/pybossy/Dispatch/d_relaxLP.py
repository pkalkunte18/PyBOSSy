"""
d_relaxLP.py -- convex relaxed linear dispatch (proposal section 2.1.3).

The complementarity constraint is simply dropped, so this is a plain LP: fast,
and the source of the duals the sizing algorithms read.  The cost is that the
solver may charge and discharge in the same interval, which no real battery
can do.  When that happens the modelled state of energy is a *lower* bound on
the true one, so the plan risks overcharging -- the result reports how many
intervals were affected instead of leaving it to be discovered downstream.

    from pybossy.Dispatch import d_relaxLP
    result = d_relaxLP.run(battery, market)        # first horizon of the market
    battery.models["relaxLP"] is result
    result.marginal_energy, result.marginal_power  # what sizing reads
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

if __package__:
    from . import dispatch
    from ..battery import Battery
else:  # pragma: no cover - a flat folder of scripts
    import dispatch
    from battery import Battery

NAME = "relaxLP"


def size_terms(battery: Battery, free_einit: bool = False,
               couple_power: bool = True) -> list[dispatch.SizeTerm]:
    """How each size-dependent constraint here moves with ``Emax`` and ``Pmax``."""
    terms = dispatch.common_size_terms(battery, free_einit)
    if couple_power:
        terms.append(dispatch.SizeTerm("C_couple", d_pmax=1.0))
    return terms


def run(battery: Battery, market, rt=None, horizon: Optional[int] = None, *,
        start: int = 0, cyclic: bool = True, couple_power: bool = True,
        free_einit: bool = False, duals: bool = True,
        solver: Optional[str] = None, executable: Optional[str] = None,
        attach: bool = True, report: bool = True,
        keep_model: bool = True) -> dispatch.DispatchResult:
    """Solve the relaxed LP over ``battery.h`` steps of day-ahead prices.

    Parameters
    ----------
    battery
        Supplies every spec and the horizon; receives the result.
    market, rt
        An :class:`EnergyMarket`, or day-ahead and real-time arrays.  Only the
        day-ahead prices enter the objective, so the real-time ones settle the
        plan without leaking foresight into it.
    horizon, start
        Steps to dispatch (default ``battery.h``) and the market step to
        start from.
    duals
        Keep the energy and power limits as explicit constraints and import
        their shadow prices.  That gives ``result.marginal_energy`` and
        ``result.marginal_power`` (what sizing reads), plus the per-step
        ``extras["dual_emax"]`` (value of another MWh of headroom at each
        state), ``extras["dual_emin"]`` and ``extras["dual_energy"]`` (value of
        energy in storage), all as d(profit)/d(right-hand side).
    free_einit
        Let the optimiser choose the starting energy instead of holding it at
        ``battery.einit``.  The chosen value comes back as ``result.einit``.
    keep_model
        Keep the solved Pyomo model on ``result.model``.  Backtests turn it
        off to save memory.
    """
    started = time.perf_counter()
    solver = dispatch.resolve_solver(solver)
    win = dispatch.prepare(battery, market, rt, horizon, start)

    m = dispatch.build_base(battery, win.da, win.h, couple_power=couple_power,
                            cyclic=cyclic, free_einit=free_einit,
                            duals=duals, explicit_bounds=duals)

    opt = dispatch.get_solver(solver, executable)
    try:
        results = dispatch.solve(opt, m)
    except Exception as exc:
        return dispatch.failed(NAME, battery, win, started, str(exc),
                               solver, attach, report)

    extras = {}
    if duals and dispatch.solution_ok(results, m):
        sign = dispatch.dual_sign(solver, executable)
        try:
            extras["dual_emax"] = sign * np.array([m.dual[m.C_emax[s]] for s in m.S])
            extras["dual_emin"] = sign * np.array([m.dual[m.C_emin[s]] for s in m.S])
            extras["dual_energy"] = sign * np.array(
                [m.dual[m.C_balance[t]] for t in m.T])
        except (KeyError, AttributeError):
            extras["dual_note"] = f"{solver} returned no duals"

    return dispatch.extract(
        NAME, m, battery, win, results, solver, started, extras=extras,
        size_terms=size_terms(battery, free_einit, couple_power) if duals else None,
        executable=executable, attach=attach, report=report,
        keep_model=keep_model)


run_det = run   # the pre-package name
