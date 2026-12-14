"""
d_milp.py -- mixed-integer linear dispatch (proposal section 2.1.2).

Exclusivity is enforced exactly, with one binary per interval::

    uc[t] <= Pmax * z[t]
    ud[t] <= Pdis * (1 - z[t])

z = 1 permits charging only, z = 0 discharging only.  No simultaneous charge
and discharge is possible, which makes this the reference every other model is
measured against -- at the price of a branch-and-bound solve.

Corrected from the pre-package version, which had ``ud[t] <= -Pmin * z[t]``.
Sharing z across both constraints means z = 1 allows charge *and* discharge
together while z = 0 forbids both, so the binaries enforced nothing and the
model was really the relaxation with an extra useless variable.  With the fix,
profits should come in at or below the relaxed LP's.

No duals, so no marginal values: a MILP has no shadow prices to read.  Size
with one of the LP models and use this one to check the sized battery.
"""

from __future__ import annotations

import time
from typing import Optional

import pyomo.environ as pyo

if __package__:
    from . import dispatch
    from ..battery import Battery
else:  # pragma: no cover - a flat folder of scripts
    import dispatch
    from battery import Battery

NAME = "milp"

#: Each solver's own name for the relative MIP gap and the time limit (s).
#: Passing a name a solver does not know makes most of them stop with an
#: error, so only the matching one is sent.
GAP_OPTION = {"cplex": "mipgap", "cplex_direct": "mipgap",
              "cplex_persistent": "mipgap", "gurobi": "MIPGap",
              "gurobi_direct": "MIPGap", "gurobi_persistent": "MIPGap",
              "appsi_highs": "mip_rel_gap", "highs": "mip_rel_gap",
              "cbc": "ratioGap", "glpk": "mipgap"}
TIME_OPTION = {"cplex": "timelimit", "cplex_direct": "timelimit",
               "cplex_persistent": "timelimit", "gurobi": "TimeLimit",
               "gurobi_direct": "TimeLimit", "gurobi_persistent": "TimeLimit",
               "appsi_highs": "time_limit", "highs": "time_limit",
               "cbc": "sec", "glpk": "tmlim"}


def solver_options(solver: str, mip_gap: Optional[float] = None,
                   time_limit: Optional[float] = None) -> dict:
    """The gap and time limit under the names ``solver`` understands."""
    options = {}
    if mip_gap is not None:
        if solver not in GAP_OPTION:
            raise ValueError(f"don't know {solver}'s MIP-gap option; pass it "
                             f"through options={{...}} instead")
        options[GAP_OPTION[solver]] = mip_gap
    if time_limit is not None:
        if solver not in TIME_OPTION:
            raise ValueError(f"don't know {solver}'s time-limit option; pass "
                             f"it through options={{...}} instead")
        options[TIME_OPTION[solver]] = (int(time_limit) if solver == "glpk"
                                        else time_limit)
    return options


def run(battery: Battery, market, rt=None, horizon: Optional[int] = None, *,
        start: int = 0, cyclic: bool = True, couple_power: bool = True,
        free_einit: bool = False, mip_gap: Optional[float] = None,
        time_limit: Optional[float] = None, options: Optional[dict] = None,
        solver: Optional[str] = None, executable: Optional[str] = None,
        attach: bool = True, report: bool = True,
        keep_model: bool = True) -> dispatch.DispatchResult:
    """Solve the MILP over ``battery.h`` steps.

    ``market`` is an :class:`EnergyMarket` (or pass ``da`` and ``rt``
    arrays); ``horizon`` and ``start`` pick the window.  ``mip_gap``
    (fractional, e.g. 0.001) and ``time_limit`` in seconds are translated to
    the solver's own option names; a long horizon at 5-minute resolution is a
    lot of binaries, and stopping at a small gap is usually the difference
    between seconds and minutes.  A solve stopped by the time limit still
    returns its best schedule, with the gap on ``result.gap``.  Anything else
    goes in ``options`` verbatim.
    """
    started = time.perf_counter()
    solver = dispatch.resolve_solver(solver)
    win = dispatch.prepare(battery, market, rt, horizon, start)

    m = dispatch.build_base(battery, win.da, win.h, couple_power=couple_power,
                            cyclic=cyclic, free_einit=free_einit)

    m.z = pyo.Var(m.T, within=pyo.Binary)   # 1 = charging interval
    m.C_charge_on = pyo.Constraint(
        m.T, rule=lambda m, t: m.uc[t] <= m.Pmax * m.z[t])
    m.C_discharge_on = pyo.Constraint(
        m.T, rule=lambda m, t: m.ud[t] <= m.Pdis * (1 - m.z[t]))

    opt = dispatch.get_solver(solver, executable)
    call_options = {**solver_options(solver, mip_gap, time_limit),
                    **(options or {})}
    try:
        results = dispatch.solve(opt, m, call_options)
    except Exception as exc:
        return dispatch.failed(NAME, battery, win, started, str(exc),
                               solver, attach, report)

    extras = {"binaries": win.h}
    if dispatch.solution_ok(results, m):
        extras["charging_intervals"] = int(sum(round(pyo.value(m.z[t]))
                                               for t in m.T))
    return dispatch.extract(NAME, m, battery, win, results, solver, started,
                            extras=extras, executable=executable,
                            attach=attach, report=report,
                            keep_model=keep_model)


run_det = run
