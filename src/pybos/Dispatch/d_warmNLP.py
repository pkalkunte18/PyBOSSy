"""
d_warmNLP.py -- two-step method 1, relaxed LP warm-starting the NLP
(proposal section 2.1.5).

Solve the relaxation first, keep its solution as the starting point, then add
the complementarity constraint and hand the whole thing to IPOPT.  The LP
solution is already optimal for a superset of the feasible region and is
usually exclusive in most intervals, so the NLP starts close and converges in
far fewer iterations than from a cold start.

The pre-package version relied on this implicitly: Pyomo leaves the LP's
values on the variables, and IPOPT reads them as its initial point.  That is
still what happens, but it is now explicit -- every variable is checked for a
defined value before the second solve, so a variable the LP never touched
cannot hand IPOPT a ``None`` and silently become zero.

``solver`` is the LP solver for stage one, ``nlp_solver`` the nonlinear one
for stage two -- no single solver takes both problems.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pyomo.environ as pyo

if __package__:
    from . import dispatch, d_nlp
    from ..battery import Battery
else:  # pragma: no cover - a flat folder of scripts
    import dispatch
    import d_nlp
    from battery import Battery

NAME = "warmNLP"


def run(battery: Battery, market, rt=None, horizon: Optional[int] = None, *,
        start: int = 0, epsilon: Optional[float] = None, cyclic: bool = True,
        couple_power: bool = True, free_einit: bool = False,
        solver: Optional[str] = None, nlp_solver: Optional[str] = None,
        executable: Optional[str] = None,
        nlp_executable: Optional[str] = None, tee: bool = False,
        options: Optional[dict] = None, attach: bool = True,
        report: bool = True, keep_model: bool = True) -> dispatch.DispatchResult:
    """LP first, then the same model plus complementarity under IPOPT.

    ``market`` is an :class:`EnergyMarket` (or pass ``da`` and ``rt``
    arrays); ``horizon`` and ``start`` pick the window.  ``solver`` names the
    LP solver for stage one and ``nlp_solver`` the nonlinear solver for stage
    two, since no single solver does both; each defaults to the package's.
    ``epsilon`` and ``options`` are as in :func:`d_nlp.run`.
    """
    started = time.perf_counter()
    solver = dispatch.resolve_solver(solver)
    nlp_solver = dispatch.resolve_solver(nlp_solver, nonlinear=True)
    win = dispatch.prepare(battery, market, rt, horizon, start)
    eps = d_nlp.default_epsilon(battery) if epsilon is None else float(epsilon)

    m = dispatch.build_base(battery, win.da, win.h, couple_power=couple_power,
                            cyclic=cyclic, free_einit=free_einit)

    lp_opt = dispatch.get_solver(solver, executable)
    try:
        first = dispatch.solve(lp_opt, m)
    except Exception as exc:
        return dispatch.failed(NAME, battery, win, started,
                               f"LP stage: {exc}", solver, attach, report)
    if not dispatch.solution_ok(first, m):
        return dispatch.failed(
            NAME, battery, win, started,
            f"LP stage: {first.solver.termination_condition}", solver,
            attach, report)

    uc1 = np.array([pyo.value(m.uc[t]) for t in m.T])
    ud1 = np.array([pyo.value(m.ud[t]) for t in m.T])
    stage1 = {
        "lp_solver": solver,
        "stage1_profit": float(pyo.value(m.objective)),
        "stage1_simultaneous": int(np.sum((uc1 > 1e-9) & (ud1 > 1e-9))),
        "stage1_seconds": time.perf_counter() - started,
    }

    d_nlp.add_complementarity(m, eps)
    dispatch.warm_start_from(m)

    nlp_opt = dispatch.get_solver(nlp_solver, nlp_executable, nonlinear=True)
    try:
        results = dispatch.solve(nlp_opt, m,
                                 d_nlp.ipopt_options(nlp_solver, options), tee=tee)
    except Exception as exc:
        return dispatch.failed(NAME, battery, win, started,
                               f"NLP stage: {exc}", nlp_solver, attach, report)

    extras = {**stage1, "epsilon": eps}
    result = dispatch.extract(NAME, m, battery, win, results, nlp_solver,
                              started, extras=extras, attach=attach,
                              report=report, keep_model=keep_model)
    if report and result.solved_ok:
        lost = stage1["stage1_profit"] - result.da_profit
        print(f"{'':<10} | stage 1 (LP, {solver}) ${stage1['stage1_profit']:,.2f}, "
              f"exclusivity cost ${lost:,.2f}")
    return result


run_det = run
