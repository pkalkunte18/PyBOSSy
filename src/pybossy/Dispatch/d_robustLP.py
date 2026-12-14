"""
d_robustLP.py -- robust linear dispatch (proposal section 2.1.4).

A single signed power variable, ``pmin <= p[t] <= pmax``, which is exactly the
pair of bounds the battery already carries.  With one variable there is
nothing to charge and discharge simultaneously *with*, so exclusivity holds
structurally: no binaries, no second solve, no post-hoc repair.  This is the
formulation of Nazir and Almassalkhi (2023), thesis eq. (2.13).

Why two state trajectories
--------------------------
One variable cannot carry two efficiencies.  The true energy change is

    dt * eta_c * p        when charging  (p >= 0)
    dt * p / eta_d        when discharging (p < 0)

which is ``dt * min(eta_c * p, p / eta_d)`` for every p -- a concave, kinked
function of p.  A concave function can be bounded above by a line but not
below, so no single linear state equation is safe in both directions.  The
model therefore carries two, each with the inequality pointing the safe way::

    U[t+1] >= U[t] + dt * eta_c * p[t]      U[t+1] >= U[t] + dt * p[t]/eta_d
    L[t+1] <= L[t] + dt * eta_c * p[t]      L[t+1] <= L[t] + dt * p[t]/eta_d

U runs at or above the true trajectory and is held under ``emax``; L runs at
or below it and is held over ``emin``.  So the schedule cannot overcharge or
over-discharge whichever way the losses actually fall.  L is tight wherever
the floor binds, which makes the lower half exact; U drifts above the truth
across discharge intervals, and that drift is the conservatism Nazir and
Almassalkhi report -- worse as the efficiencies get worse.

Marginal values
---------------
With ``duals=True`` (the default) every limit is an explicit constraint --
``C_U_cap``, ``C_L_cap``, ``C_U_floor``, ``C_L_floor`` on the envelopes,
``C_pmax``, ``C_pmin`` on power -- so ``result.marginal_energy`` and
``result.marginal_power`` come back just as they do for the relaxed LP, and
the sizing module can run its grow/stop test on this model too.

Rewritten from the pre-package version, whose envelopes were
``xub[t] = xub[t-1] + eta_c * y[t]`` with ``y = ud - uc``: that adds energy on
discharge and removes it on charge, so the upper envelope ran backwards.  That
version also kept separate uc/ud variables with no complementarity between
them, so it did not prevent simultaneous charge and discharge -- the one thing
the formulation exists to do.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pyomo.environ as pyo

if __package__:
    from . import dispatch
    from ..battery import Battery
else:  # pragma: no cover - a flat folder of scripts
    import dispatch
    from battery import Battery

NAME = "robustLP"


def nominal_soc(battery: Battery, p: np.ndarray,
                einit: Optional[float] = None) -> np.ndarray:
    """The energy the battery really holds under a signed dispatch.

    The envelopes bracket this.  Once the schedule is fixed, and it is
    exclusive by construction here, the true trajectory is just the
    sign-dependent balance.  ``einit`` defaults to the battery's; pass the
    optimiser's choice when it was free.
    """
    e = np.empty(len(p) + 1)
    e[0] = battery.einit if einit is None else einit
    for t, pt in enumerate(p):
        gain = battery.eta_c * pt if pt >= 0 else pt / battery.eta_d
        e[t + 1] = battery.rho * e[t] + battery.dt * gain
    return e


def size_terms(battery: Battery, free_einit: bool = False,
               cyclic: bool = True) -> list[dispatch.SizeTerm]:
    """How each size-dependent constraint here moves with ``Emax`` and ``Pmax``."""
    ratio = battery.p_discharge_max / battery.p_charge_max
    f_min = battery.emin / battery.emax
    terms = [dispatch.SizeTerm("C_U_cap", d_emax=1.0),
             dispatch.SizeTerm("C_L_cap", d_emax=1.0),
             dispatch.SizeTerm("C_U_floor", d_emax=f_min),
             dispatch.SizeTerm("C_L_floor", d_emax=f_min),
             dispatch.SizeTerm("C_pmax", d_pmax=1.0),
             dispatch.SizeTerm("C_pmin", d_pmax=-ratio)]   # bound is -ratio * Pmax
    if not free_einit:
        frac = battery.einit / battery.emax
        names = ("C_U0", "C_L0") + (("C_cyclic",) if cyclic else ())
        terms += [dispatch.SizeTerm(n, d_emax=frac) for n in names]
    return terms


def run(battery: Battery, market, rt=None, horizon: Optional[int] = None, *,
        start: int = 0, cyclic: bool = True, free_einit: bool = False,
        duals: bool = True, solver: Optional[str] = None,
        executable: Optional[str] = None, attach: bool = True,
        report: bool = True, keep_model: bool = True) -> dispatch.DispatchResult:
    """Solve the robust LP over ``battery.h`` steps.

    ``market`` is an :class:`EnergyMarket` (or pass ``da`` and ``rt``
    arrays); ``horizon`` and ``start`` pick the window.  ``cyclic`` is applied
    to the pessimistic trajectory (``L[h] >= einit``), so the battery ends at
    least as full as it started however the losses fall.  ``duals`` states
    every limit as a constraint so the marginal values can be read.
    """
    started = time.perf_counter()
    solver = dispatch.resolve_solver(solver)
    win = dispatch.prepare(battery, market, rt, horizon, start)
    h = win.h

    m = dispatch.new_model(battery, win.da, h, duals=duals)
    dispatch.add_einit(m, battery, free_einit)

    if duals:
        m.pnet = pyo.Var(m.T)
        m.C_pmax = pyo.Constraint(m.T, rule=lambda m, t: m.pnet[t] <= m.Pmax)
        m.C_pmin = pyo.Constraint(m.T, rule=lambda m, t: m.pnet[t] >= -m.Pdis)
        m.U = pyo.Var(m.S)   # >= truth
        m.L = pyo.Var(m.S)   # <= truth
        m.C_U_cap = pyo.Constraint(m.S, rule=lambda m, s: m.U[s] <= m.Emax)
        m.C_U_floor = pyo.Constraint(m.S, rule=lambda m, s: m.U[s] >= m.Emin)
        m.C_L_cap = pyo.Constraint(m.S, rule=lambda m, s: m.L[s] <= m.Emax)
        m.C_L_floor = pyo.Constraint(m.S, rule=lambda m, s: m.L[s] >= m.Emin)
    else:
        m.pnet = pyo.Var(m.T, bounds=(battery.pmin, battery.pmax))
        m.U = pyo.Var(m.S, bounds=(battery.emin, battery.emax))
        m.L = pyo.Var(m.S, bounds=(battery.emin, battery.emax))
    m.C_U0 = pyo.Constraint(expr=m.U[0] == m.einit)
    m.C_L0 = pyo.Constraint(expr=m.L[0] == m.einit)

    m.C_U_charge = pyo.Constraint(m.T, rule=lambda m, t: m.U[t + 1]
                                  >= m.rho * m.U[t] + m.dt * m.eta_c * m.pnet[t])
    m.C_U_discharge = pyo.Constraint(m.T, rule=lambda m, t: m.U[t + 1]
                                     >= m.rho * m.U[t] + m.dt * m.pnet[t] / m.eta_d)
    m.C_L_charge = pyo.Constraint(m.T, rule=lambda m, t: m.L[t + 1]
                                  <= m.rho * m.L[t] + m.dt * m.eta_c * m.pnet[t])
    m.C_L_discharge = pyo.Constraint(m.T, rule=lambda m, t: m.L[t + 1]
                                     <= m.rho * m.L[t] + m.dt * m.pnet[t] / m.eta_d)

    if cyclic:
        m.C_cyclic = pyo.Constraint(expr=m.L[h] >= m.einit)

    m.revenue = pyo.Expression(
        m.T, rule=lambda m, t: -m.dt * m.price[t] * m.pnet[t])
    m.objective = pyo.Objective(expr=sum(m.revenue[t] for t in m.T),
                                sense=pyo.maximize)

    opt = dispatch.get_solver(solver, executable)
    try:
        results = dispatch.solve(opt, m)
    except Exception as exc:
        return dispatch.failed(NAME, battery, win, started, str(exc),
                               solver, attach, report)

    p = soc = None
    extras = {}
    if dispatch.solution_ok(results, m):
        p = np.array([pyo.value(m.pnet[t]) for t in m.T])
        soc = nominal_soc(battery, p, float(pyo.value(m.einit)))
        upper = np.array([pyo.value(m.U[s]) for s in m.S])
        lower = np.array([pyo.value(m.L[s]) for s in m.S])
        extras = {
            "envelope_upper": upper,
            "envelope_lower": lower,
            # How much usable energy the conservatism costs at its worst point
            "headroom_lost": float(np.max(upper - soc)),
            "floor_margin_lost": float(np.max(soc - lower)),
            "soc_within_bounds": bool(soc.min() >= battery.emin - 1e-6
                                      and soc.max() <= battery.emax + 1e-6),
        }

    return dispatch.extract(
        NAME, m, battery, win, results, solver, started, extras=extras,
        p_net=p, soc=soc,
        size_terms=size_terms(battery, free_einit, cyclic) if duals else None,
        executable=executable, attach=attach, report=report,
        keep_model=keep_model)


run_det = run
