"""
d_nlp.py -- nonlinear dispatch (proposal section 2.1.1).

The exact model: exclusivity written as the complementarity constraint

    uc[t] * ud[t] <= epsilon

with epsilon a small positive number rather than zero, because interior-point
solvers cannot approach an exact complementarity from the inside.  Non-convex,
so IPOPT returns a local optimum with no global certificate -- which is why
the relaxed LP exists and why the MILP is the reference for exactness.

Defaults to the package's NLP solver (``dispatch.DEFAULT_NLP_SOLVER``,
"ipopt") rather than the LP one: CPLEX cannot take the complementarity
constraint.  If IPOPT is not on the path, pass ``executable=...``.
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

NAME = "nlp"

#: Tuned for this problem: the complementarity makes the constraint Jacobian
#: nearly rank-deficient at the solution, so IPOPT needs to be told to accept a
#: slightly infeasible but usable point rather than restoring forever.
IPOPT_OPTIONS = {
    "required_infeasibility_reduction": 1e-4,
    "bound_relax_factor": 1e-8,
    "constr_viol_tol": 1e-8,
    "acceptable_tol": 1e-3,
    "acceptable_iter": 5,
    "acceptable_dual_inf_tol": 1e-1,
    "acceptable_constr_viol_tol": 1e-6,
    "hessian_approximation": "limited-memory",
}

#: Default complementarity tolerance, as a fraction of ``Pmax * Pdis``.  The
#: product ``uc * ud`` is in MW^2, so an absolute epsilon tuned on one battery
#: is meaningless on another; this one scales with the ratings.
EPSILON_REL = 1e-6


def default_epsilon(battery: Battery) -> float:
    """``EPSILON_REL * Pmax * Pdis``, in MW^2."""
    return EPSILON_REL * battery.p_charge_max * battery.p_discharge_max


def ipopt_options(solver: str, options: Optional[dict] = None) -> dict:
    """The tuned IPOPT options (only when the solver is IPOPT) plus overrides.

    For Pyomo's ``ipopt`` executable interface every name is sent with the
    ``OF_`` prefix, which puts it in an options file instead of on the command
    line.  The command line only takes the subset of options the AMPL
    interface registers -- ``acceptable_iter`` is not among them in IPOPT
    3.13, and IPOPT exits without solving -- whereas the options file takes
    all of them, on every version.
    """
    merged = {**(IPOPT_OPTIONS if "ipopt" in solver.lower() else {}),
              **(options or {})}
    if solver.lower() != "ipopt":
        return merged
    return {(k if k.startswith("OF_") or k == "option_file_name"
             else f"OF_{k}"): v for k, v in merged.items()}


def add_complementarity(m: pyo.ConcreteModel, epsilon: float) -> None:
    """``uc[t] * ud[t] <= epsilon`` on every interval."""
    m.C_complementarity = pyo.Constraint(
        m.T, rule=lambda m, t: m.uc[t] * m.ud[t] <= epsilon)


def run(battery: Battery, market, rt=None, horizon: Optional[int] = None, *,
        start: int = 0, epsilon: Optional[float] = None, cyclic: bool = True,
        couple_power: bool = True, free_einit: bool = False,
        solver: Optional[str] = None, executable: Optional[str] = None,
        tee: bool = False, options: Optional[dict] = None,
        attach: bool = True, report: bool = True,
        keep_model: bool = True) -> dispatch.DispatchResult:
    """Solve the NLP over ``battery.h`` steps.

    ``market`` is an :class:`EnergyMarket` (or pass ``da`` and ``rt``
    arrays); ``horizon`` and ``start`` pick the window.  ``epsilon`` is the
    complementarity tolerance in MW^2, default :func:`default_epsilon`.
    ``couple_power`` was commented out in the pre-package version and is on
    here by default, since the constraint is valid and tightens the feasible
    region the solver has to search.  ``solver`` must be a nonlinear solver;
    ``options`` override :data:`IPOPT_OPTIONS`.
    """
    started = time.perf_counter()
    solver = dispatch.resolve_solver(solver, nonlinear=True)
    win = dispatch.prepare(battery, market, rt, horizon, start)
    eps = default_epsilon(battery) if epsilon is None else float(epsilon)

    m = dispatch.build_base(battery, win.da, win.h, couple_power=couple_power,
                            cyclic=cyclic, free_einit=free_einit)
    add_complementarity(m, eps)
    dispatch.warm_start_from(m)   # give IPOPT a defined starting point

    opt = dispatch.get_solver(solver, executable)
    try:
        results = dispatch.solve(opt, m, ipopt_options(solver, options), tee=tee)
    except Exception as exc:
        return dispatch.failed(NAME, battery, win, started, str(exc),
                               solver, attach, report)

    extras = {"epsilon": eps,
              "note": "local optimum; non-convex, so no global guarantee"}
    return dispatch.extract(NAME, m, battery, win, results, solver, started,
                            extras=extras, executable=executable,
                            attach=attach, report=report,
                            keep_model=keep_model)


run_det = run
