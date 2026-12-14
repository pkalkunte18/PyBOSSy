"""
Shared machinery for the PyBOSSy dispatch models.
=================================================

The ``d_*.py`` modules differ only in how they handle the exclusivity of
charge and discharge.  Everything else -- reading the battery and market,
the energy balance, solver selection, result extraction, the marginal values
the sizing code reads, and walking a long market day by day -- lives here, so a
fix lands once instead of six times.

Every model takes the two PyBOSSy objects::

    result = d_relaxLP.run(battery, market)               # first horizon
    result = d_relaxLP.run(battery, market, start=288)    # from step 288

and on the way out attaches itself to ``battery.models["relaxLP"]``.  Bare
arrays still work -- ``d_relaxLP.run(battery, da, rt)`` -- and are wrapped into
an :class:`EnergyMarket` on the battery's timestep.  For more than one horizon::

    year = dispatch.backtest("relaxLP", battery, market)  # every whole day
    dispatch.run_all(battery, market, days=7)             # every model, a week

Conventions
-----------
Power is signed the way the battery is: ``p > 0`` charges, ``p < 0``
discharges, ``pmin <= p <= pmax``.  The models still carry non-negative ``uc``
and ``ud`` magnitudes, because that is what the complementarity constraint
needs, with ``p = uc - ud``.

Everything is in physical units.  Power is MW, energy MWh, prices $/MWh, and
``dt`` appears explicitly in the balance and the objective::

    e[t+1] = rho * e[t] + dt * (eta_c * uc[t] - ud[t] / eta_d)
    revenue[t] = dt * price[t] * (ud[t] - uc[t])

``rho`` is the battery's per-step self-discharge retention (``battery.rho``,
1.0 = none, the default).  Charge and discharge ratings may differ
(``battery.pmin != -battery.pmax``); every model reads them separately, as
``Pmax`` and ``Pdis``.  The horizon is whatever ``horizon=`` or ``battery.h``
says, in steps.

Energy is indexed over ``h + 1`` states and power over ``h`` intervals, so
``e[0] = einit`` is a state rather than a traded period and every interval
pays for itself.

Solvers
-------
LP and MILP models use ``DEFAULT_SOLVER`` ("glpk") and the two nonlinear ones
``DEFAULT_NLP_SOLVER`` ("ipopt") unless a ``solver=`` argument says otherwise.
Both defaults are read when a model *runs*, not when it is imported, so
``dispatch.set_default_solver("appsi_highs")`` changes every later call.

Marginal values
---------------
The three LP models (relaxLP, robustLP, composite) report
``result.marginal_energy`` and ``result.marginal_power``: the derivative of the
horizon's day-ahead profit with respect to ``Emax`` and ``Pmax``, read off the
duals.  These are the numbers the notes' grow/stop rule compares with the daily
capex, and the sizing module reads them from here.  The derivative follows the
sizing LP's scaling, so the two agree: ``emin`` and a fixed ``einit`` stay at
their fractions of ``Emax``, and the discharge rating at its ratio to the
charge rating.  Solvers disagree on the sign of a dual in a maximisation, so
the sign is calibrated once per solver on a tiny LP (:func:`dual_sign`).
"""

from __future__ import annotations

import importlib
import inspect
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Union

import numpy as np
import pyomo.environ as pyo
from pyomo.opt import TerminationCondition

if __package__:
    from ..battery import HOURS_PER_DAY, Battery
    from ..energyMarket import EnergyMarket
else:  # pragma: no cover - a flat folder of scripts
    from battery import HOURS_PER_DAY, Battery
    from energyMarket import EnergyMarket


#: The dispatch models, in the order they appear in the proposal.
#: ``2stageLP`` (two-step method 2) has no module yet; it is listed so results
#: sort correctly once it exists, and :func:`run_all` skips it until then.
MODEL_NAMES = ("relaxLP", "robustLP", "2stageLP", "milp",
               "nlp", "warmNLP", "composite")

#: Models whose duals give marginal values, and so can drive sizing.
LP_MODELS = ("relaxLP", "robustLP", "composite")

#: Friendlier spellings accepted anywhere a model name is.
ALIASES = {
    "relaxed": "relaxLP", "relax": "relaxLP", "relaxlp": "relaxLP",
    "robust": "robustLP", "robustlp": "robustLP",
    "mip": "milp", "milp": "milp",
    "nlp": "nlp", 
    "warm": "warmNLP", "warmnlp": "warmNLP",
    "composite": "composite", "rcb": "composite", 
}

#: Default solver for the LP and MILP models.  Change it with
#: :func:`set_default_solver`; known to work: cplex, gurobi, appsi_highs,
#: highs, cbc, glpk.
DEFAULT_SOLVER = "glpk"

#: Default solver for the nlp model and the second stage of warmNLP.  
DEFAULT_NLP_SOLVER = "ipopt"

_NAN = float("nan")


class SolverUnavailable(RuntimeError):
    """Raised when the named solver is not installed or not on the path."""


class ModelUnavailable(ImportError):
    """Raised for a model name that has no ``d_*`` module in this package."""


# ----------------------------------------------------------------------------
# Model lookup
# ----------------------------------------------------------------------------

def canonical_name(name: str) -> str:
    """``"relaxed"`` -> ``"relaxLP"`` and so on; canonical names pass through."""
    key = str(name).strip()
    if key in MODEL_NAMES:
        return key
    try:
        return ALIASES[key.lower()]
    except KeyError:
        raise ValueError(
            f"unknown dispatch model {name!r}; expected one of "
            f"{', '.join(MODEL_NAMES)}") from None


def model_module(model):
    """The ``d_*`` module for a model name (or the module itself)."""
    if inspect.ismodule(model):
        return model
    key = canonical_name(model)
    target = f"d_{key}"
    try:
        if __package__:
            return importlib.import_module(f".{target}", package=__package__)
        return importlib.import_module(target)  # pragma: no cover
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.endswith(target):
            raise ModelUnavailable(
                f"no module for the {key!r} model in this package yet") from None
        raise


# ----------------------------------------------------------------------------
# Solvers
# ----------------------------------------------------------------------------

_SOLVERS: dict = {}
_DUAL_SIGNS: dict = {}


def set_default_solver(lp: Optional[str] = None,
                       nlp: Optional[str] = None) -> tuple[str, str]:
    """Change the session-wide defaults; returns ``(lp, nlp)`` as now set."""
    global DEFAULT_SOLVER, DEFAULT_NLP_SOLVER
    if lp:
        DEFAULT_SOLVER = lp
    if nlp:
        DEFAULT_NLP_SOLVER = nlp
    return DEFAULT_SOLVER, DEFAULT_NLP_SOLVER


def resolve_solver(solver: Optional[str], nonlinear: bool = False) -> str:
    """The solver a run will use: the one named, or the current default."""
    if solver:
        return solver
    return DEFAULT_NLP_SOLVER if nonlinear else DEFAULT_SOLVER


def get_solver(solver: Optional[str] = None, executable: Optional[str] = None,
               nonlinear: bool = False):
    """Return the named Pyomo solver, or say plainly that it is missing.

    ``solver`` is whatever ``pyo.SolverFactory`` accepts; ``None`` means the
    current default.  ``executable`` is only needed when the binary is not on
    the path.  Solver objects are cached, since a backtest asks for the same
    one hundreds of times, so options are passed per solve (:func:`solve`)
    rather than set on the shared object.
    """
    name = resolve_solver(solver, nonlinear)
    key = (name, executable)
    if key in _SOLVERS:
        return _SOLVERS[key]
    try:
        opt = (pyo.SolverFactory(name, executable=executable)
               if executable else pyo.SolverFactory(name))
    except Exception as exc:
        raise SolverUnavailable(
            f"could not create solver {name!r}: {exc}") from None
    if not opt.available(exception_flag=False):
        raise SolverUnavailable(
            f"solver {name!r} is not available. Install it, put it on PATH, "
            f"pass executable=..., name a different one with solver=..., or "
            f"change the default with dispatch.set_default_solver(...)."
        )
    _SOLVERS[key] = opt
    return opt


def available_solvers(candidates: Sequence[str] = (
        "cplex", "gurobi", "appsi_highs", "highs", "cbc", "glpk",
        "ipopt")) -> list[str]:
    """Which of the usual solvers this machine can actually run."""
    found = []
    for name in candidates:
        try:
            get_solver(name)
            found.append(name)
        except SolverUnavailable:
            pass
    return found


def solve(opt, m: pyo.ConcreteModel, options: Optional[dict] = None,
          tee: bool = False):
    """``opt.solve`` with per-call options, so a cached solver stays clean."""
    if options:
        return opt.solve(m, tee=tee, options=dict(options))
    return opt.solve(m, tee=tee)


_GOOD = {TerminationCondition.optimal, TerminationCondition.locallyOptimal,
         TerminationCondition.globallyOptimal, TerminationCondition.feasible}
_LIMITS = {TerminationCondition.maxTimeLimit,
           TerminationCondition.maxIterations,
           TerminationCondition.maxEvaluations}


def solution_ok(results, m: Optional[pyo.ConcreteModel] = None) -> bool:
    """True when the solve left a usable solution on the model.

    Optimal (or locally optimal) always counts.  A time or iteration limit
    counts when a solution was loaded anyway -- a MILP stopped at its time
    limit with an incumbent is a valid, if unproven, schedule.  Infeasible,
    unbounded and errored solves do not count, whatever the status says.
    """
    tc = results.solver.termination_condition
    if tc in _GOOD:
        return True
    if tc in _LIMITS and m is not None:
        for var in m.component_data_objects(pyo.Var, active=True):
            if not var.fixed:
                return var.value is not None
    return False


def dual_sign(solver: Optional[str] = None,
              executable: Optional[str] = None) -> float:
    """``+1`` or ``-1`` such that ``sign * m.dual[c]`` is ``d objective / d rhs``.

    Measured once per solver on ``max x - y - 2z`` subject to ``x <= 1``,
    ``y >= 1``, ``z == 1``, whose answers are known (+1, -1, -2).  NaN when the
    solver returns no duals or returns them inconsistently, in which case the
    marginal values come back NaN rather than wrong.
    """
    name = resolve_solver(solver)
    key = (name, executable)
    if key in _DUAL_SIGNS:
        return _DUAL_SIGNS[key]
    sign = _NAN
    try:
        m = pyo.ConcreteModel()
        m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
        m.x, m.y, m.z = pyo.Var(), pyo.Var(), pyo.Var()
        m.c1 = pyo.Constraint(expr=m.x <= 1)
        m.c2 = pyo.Constraint(expr=m.y >= 1)
        m.c3 = pyo.Constraint(expr=m.z == 1)
        m.obj = pyo.Objective(expr=m.x - m.y - 2 * m.z, sense=pyo.maximize)
        get_solver(name, executable).solve(m)
        got = np.array([m.dual.get(c, _NAN) for c in (m.c1, m.c2, m.c3)],
                       dtype=float)
        truth = np.array([1.0, -1.0, -2.0])
        for candidate in (1.0, -1.0):
            if np.allclose(candidate * got, truth, atol=1e-6):
                sign = candidate
    except Exception:
        sign = _NAN
    if not np.isfinite(sign):
        warnings.warn(f"{name} returned no usable duals; marginal values "
                      f"will be NaN", stacklevel=2)
    _DUAL_SIGNS[key] = sign
    return sign


# ----------------------------------------------------------------------------
# Inputs: the battery and the market window
# ----------------------------------------------------------------------------

@dataclass
class Window:
    """The slice of a market one dispatch run optimises over."""

    da: np.ndarray
    rt: np.ndarray
    h: int
    start: int
    start_time: Any
    market: str

    @property
    def stop(self) -> int:
        return self.start + self.h


def as_market(battery: Battery, market, rt=None) -> EnergyMarket:
    """The market a run will read, checked against the battery's timestep.

    Accepts an :class:`EnergyMarket` or a ``(da, rt)`` pair of arrays or
    pandas Series.  A pair is taken to be on the battery's timestep (and
    checked against its timestamps if it has any).  A market states its own
    ``dt``, and a disagreement with the battery raises: it would otherwise
    scale every profit by the ratio, silently.
    """
    mkt = EnergyMarket.coerce(market, rt, dt=battery.dt)
    battery.require_dt(mkt.dt, f"the market {mkt.name!r}")
    return mkt


def prepare(battery: Battery, market, rt=None, horizon: Optional[int] = None,
            start: int = 0) -> Window:
    """Validate the inputs and cut out the ``horizon`` steps being dispatched."""
    mkt = as_market(battery, market, rt)
    h = int(horizon) if horizon is not None else int(battery.h)
    start = int(start)
    if h < 1:
        raise ValueError(f"horizon must be at least one step, got {h}")
    if start < 0:
        raise ValueError(f"start must be non-negative, got {start}")
    available = len(mkt) - start
    if available <= 0:
        raise ValueError(
            f"start={start} is past the end of {mkt.name}, which has "
            f"{len(mkt)} steps ({mkt.days:.1f} days)")
    if available < h:
        raise ValueError(
            f"{battery.name}.h is {h} steps ({h * battery.dt:.1f} h) but "
            f"{mkt.name} has only {max(available, 0)} steps from step {start}. "
            f"Pass horizon={max(available, 1)}, an earlier start, or set the "
            f"battery's horizon with battery.set_horizon(steps=...).")
    da = np.asarray(mkt.da[start:start + h], dtype=float)
    rt_ = np.asarray(mkt.rt[start:start + h], dtype=float)
    for label, series in (("day-ahead", da), ("real-time", rt_)):
        bad = ~np.isfinite(series)
        if bad.any():
            raise ValueError(
                f"{mkt.name}: {int(bad.sum())} missing {label} price(s) in "
                f"steps {start}-{start + h - 1}, the first at step "
                f"{start + int(np.argmax(bad))}. Fill them with "
                f"market.fill_missing() or choose another window.")
    stamps = getattr(mkt, "timestamps", None)
    start_time = stamps[start] if stamps is not None else None
    return Window(da=da, rt=rt_, h=h, start=start, start_time=start_time,
                  market=str(getattr(mkt, "name", "market")))


def check_prices(battery: Battery, da, rt, horizon: Optional[int] = None):
    """The pre-object interface: ``(da, rt, h)`` for the first horizon."""
    win = prepare(battery, da, rt, horizon)
    return win.da, win.rt, win.h


# ----------------------------------------------------------------------------
# Model pieces
# ----------------------------------------------------------------------------

def new_model(battery: Battery, prices: np.ndarray, h: int,
              duals: bool = False) -> pyo.ConcreteModel:
    """Sets, parameters and price data shared by every model.

    ``T`` indexes the ``h`` power intervals, ``S`` the ``h + 1`` energy states.
    """
    m = pyo.ConcreteModel()
    if duals:
        m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)

    m.T = pyo.Set(initialize=range(h), ordered=True)
    m.S = pyo.Set(initialize=range(h + 1), ordered=True)

    m.dt = pyo.Param(initialize=battery.dt)
    m.eta_c = pyo.Param(initialize=battery.eta_c)
    m.eta_d = pyo.Param(initialize=battery.eta_d)
    m.rho = pyo.Param(initialize=battery.rho)               # retention per step
    m.Pmax = pyo.Param(initialize=battery.p_charge_max)     # MW, charging
    m.Pdis = pyo.Param(initialize=battery.p_discharge_max)  # MW, discharging (= -pmin)
    m.Emax = pyo.Param(initialize=battery.emax)
    m.Emin = pyo.Param(initialize=battery.emin)
    m.price = pyo.Param(m.T, initialize=dict(enumerate(prices)))
    return m


def add_einit(m: pyo.ConcreteModel, battery: Battery,
              free_einit: bool = False) -> None:
    """``m.einit``: a parameter at ``battery.einit``, or a decision variable.

    A free ``einit`` is left unbounded: the energy limits on ``e[0]`` already
    bound it, and keeping the limit on a constraint rather than a variable
    bound is what lets its dual reach the marginal values.
    """
    if free_einit:
        m.einit = pyo.Var(initialize=battery.einit)
    else:
        m.einit = pyo.Param(initialize=battery.einit)


def add_power_vars(m: pyo.ConcreteModel, couple_power: bool = True,
                   explicit_bounds: bool = False) -> None:
    """Charge and discharge magnitudes, plus the signed net power expression.

    ``couple_power`` adds ``uc + ud * Pmax/Pdis <= Pmax``, constraint (2.23) of
    the proposal and valid inequality (2.11) of Prat's thesis, written so its
    right-hand side is the power rating.  It removes no physically realizable
    schedule, and on a symmetric battery it reads ``uc + ud <= Pmax``.

    ``explicit_bounds`` states the ratings as constraints (``C_pcharge``,
    ``C_pdischarge``) instead of variable bounds, so their duals exist.
    """
    if explicit_bounds:
        m.uc = pyo.Var(m.T, domain=pyo.NonNegativeReals)
        m.ud = pyo.Var(m.T, domain=pyo.NonNegativeReals)
        m.C_pcharge = pyo.Constraint(m.T, rule=lambda m, t: m.uc[t] <= m.Pmax)
        m.C_pdischarge = pyo.Constraint(m.T, rule=lambda m, t: m.ud[t] <= m.Pdis)
    else:
        m.uc = pyo.Var(m.T, bounds=(0, m.Pmax))
        m.ud = pyo.Var(m.T, bounds=(0, m.Pdis))
    m.p = pyo.Expression(m.T, rule=lambda m, t: m.uc[t] - m.ud[t])

    if couple_power:
        m.C_couple = pyo.Constraint(
            m.T, rule=lambda m, t: m.uc[t] + m.ud[t] * (m.Pmax / m.Pdis) <= m.Pmax)


def add_energy_balance(m: pyo.ConcreteModel, battery: Battery,
                       cyclic: bool = True, free_einit: bool = False,
                       explicit_bounds: bool = False) -> None:
    """Energy states, the balance, and the optional end-of-horizon condition.

    ``free_einit`` turns the starting energy into a decision variable, which is
    what the initial-SOC sizing stage wants.  ``explicit_bounds`` restates the
    energy limits as constraints (``C_emax``, ``C_emin``) rather than variable
    bounds so their duals are available -- the lambda the energy-sizing rule
    reads.
    """
    if explicit_bounds:
        m.e = pyo.Var(m.S)
        m.C_emax = pyo.Constraint(m.S, rule=lambda m, s: m.e[s] <= m.Emax)
        m.C_emin = pyo.Constraint(m.S, rule=lambda m, s: m.e[s] >= m.Emin)
    else:
        m.e = pyo.Var(m.S, bounds=(m.Emin, m.Emax))

    add_einit(m, battery, free_einit)
    m.C_init = pyo.Constraint(expr=m.e[0] == m.einit)

    def balance(m, t):
        return m.e[t + 1] == (m.rho * m.e[t]
                              + m.dt * (m.eta_c * m.uc[t] - m.ud[t] / m.eta_d))
    m.C_balance = pyo.Constraint(m.T, rule=balance)

    if cyclic:
        m.C_cyclic = pyo.Constraint(expr=m.e[len(m.T)] == m.einit)


def add_profit_objective(m: pyo.ConcreteModel) -> None:
    """Maximise arbitrage revenue: discharging sells, charging buys."""
    m.revenue = pyo.Expression(
        m.T, rule=lambda m, t: m.dt * m.price[t] * (m.ud[t] - m.uc[t]))
    m.objective = pyo.Objective(expr=sum(m.revenue[t] for t in m.T),
                                sense=pyo.maximize)


def build_base(battery: Battery, prices: np.ndarray, h: int,
               couple_power: bool = True, cyclic: bool = True,
               free_einit: bool = False, duals: bool = False,
               explicit_bounds: bool = False) -> pyo.ConcreteModel:
    """The relaxed dispatch model, which every uc/ud model starts from.

    ``explicit_bounds`` covers both the energy and the power limits; ask for
    it together with ``duals`` whenever marginal values are wanted.
    """
    m = new_model(battery, prices, h, duals=duals)
    add_power_vars(m, couple_power=couple_power, explicit_bounds=explicit_bounds)
    add_energy_balance(m, battery, cyclic=cyclic, free_einit=free_einit,
                       explicit_bounds=explicit_bounds)
    add_profit_objective(m)
    return m


# ----------------------------------------------------------------------------
# Marginal values of size
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class SizeTerm:
    """How one constraint family's bound moves when the battery is resized.

    ``d_emax`` and ``d_pmax`` are the derivatives of the constant side of
    every constraint in the family with respect to ``Emax`` and ``Pmax``.
    Each ``d_*`` module lists the terms for the constraints it builds; the sum
    of ``dual * derivative`` over them is the derivative of the optimal
    profit -- the envelope theorem, one constraint family at a time.
    """

    name: str
    d_emax: float = 0.0
    d_pmax: float = 0.0


def common_size_terms(battery: Battery, free_einit: bool,
                      init_names: Sequence[str] = ("C_init", "C_cyclic")
                      ) -> list[SizeTerm]:
    """Terms every uc/ud model shares: energy window, ratings, fixed einit.

    ``emin`` and a fixed ``einit`` scale with ``Emax`` (the sizing LP holds
    them at their fractions), and the discharge rating with the charge rating.
    """
    ratio = battery.p_discharge_max / battery.p_charge_max
    terms = [SizeTerm("C_emax", d_emax=1.0),
             SizeTerm("C_emin", d_emax=battery.emin / battery.emax),
             SizeTerm("C_pcharge", d_pmax=1.0),
             SizeTerm("C_pdischarge", d_pmax=ratio)]
    if not free_einit:
        frac = battery.einit / battery.emax
        terms += [SizeTerm(n, d_emax=frac) for n in init_names]
    return terms


def size_marginals(m: pyo.ConcreteModel, terms: Sequence[SizeTerm],
                   sign: float) -> tuple[float, float]:
    """``(dV/dEmax, dV/dPmax)`` over the horizon, from the solved model's duals.

    NaN when the model carries no duals or the solver left any out -- a
    partial sum would read as a confident, wrong answer.
    """
    if not hasattr(m, "dual") or not np.isfinite(sign):
        return _NAN, _NAN
    d_e = d_p = 0.0
    for term in terms:
        if not (term.d_emax or term.d_pmax):
            continue
        con = getattr(m, term.name, None)
        if con is None:
            continue
        for c in con.values():
            if not c.active:
                continue
            value = m.dual.get(c)
            if value is None:
                return _NAN, _NAN
            d_e += sign * value * term.d_emax
            d_p += sign * value * term.d_pmax
    return d_e, d_p


# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------

@dataclass
class DispatchResult:
    """What one dispatch run produced.  Lands in ``battery.models[name]``."""

    name: str
    solver: str
    status: str
    termination: str
    solved_ok: bool
    horizon: int
    dt: float
    da_profit: float           # settled at the prices it optimised against
    rt_profit: float           # the same dispatch settled at realised prices
    elapsed_s: float
    gap: Optional[float] = None            # optimality gap, %
    soc: np.ndarray = field(default_factory=lambda: np.empty(0))   # MWh, h+1
    p_net: np.ndarray = field(default_factory=lambda: np.empty(0))  # MW, signed
    uc: np.ndarray = field(default_factory=lambda: np.empty(0))     # MW
    ud: np.ndarray = field(default_factory=lambda: np.empty(0))     # MW
    revenue: np.ndarray = field(default_factory=lambda: np.empty(0))  # $/step, DA
    simultaneous: int = 0          # intervals charging and discharging at once
    simultaneous_mwh: float = 0.0  # energy pushed through both at once
    cycles: float = 0.0
    einit: float = _NAN
    #: d(DA profit)/d(Emax) and d(DA profit)/d(Pmax) over the horizon, in $ per
    #: MWh and $ per MW.  LP models only; NaN elsewhere.
    marginal_energy: float = _NAN
    marginal_power: float = _NAN
    start: int = 0                 # first market step dispatched
    start_time: Any = None         # its timestamp, when the market has them
    market: str = ""
    battery_specs: dict = field(default_factory=dict, repr=False)
    extras: dict = field(default_factory=dict, repr=False)
    model: Any = field(default=None, repr=False)   # the solved Pyomo model

    @property
    def hours(self) -> float:
        return self.horizon * self.dt

    @property
    def days(self) -> float:
        return self.hours / HOURS_PER_DAY

    @property
    def n_blocks(self) -> int:
        return 1

    @property
    def profit_per_day(self) -> float:
        """DA profit scaled to a 24-hour day, for comparing unequal horizons."""
        return self.da_profit / self.days if self.days else _NAN

    @property
    def rt_profit_per_day(self) -> float:
        return self.rt_profit / self.days if self.days else _NAN

    def summary(self) -> str:
        when = ""
        if self.start_time is not None:
            stamp = np.datetime_as_string(np.datetime64(self.start_time), unit="m")
            when = f" from {stamp}"
        head = (f"{self.name:<10} | DA ${self.da_profit:>12,.2f}  "
                f"RT ${self.rt_profit:>12,.2f} | "
                f"{self.horizon} steps ({self.hours:.1f} h){when} | "
                f"{self.elapsed_s:6.2f} s | {self.termination} ({self.solver})")
        lines = [head]
        if self.simultaneous:
            lines.append(
                f"{'':<10} | warning: charges and discharges at once in "
                f"{self.simultaneous} of {self.horizon} intervals "
                f"({self.simultaneous_mwh:,.2f} MWh), so this schedule is not "
                f"physically realizable")
        return "\n".join(lines)

    def report(self) -> "DispatchResult":
        print(self.summary())
        return self

    def to_row(self) -> dict:
        """Flat dict for a comparison table or DataFrame."""
        return {"model": self.name, "start": self.start,
                "start_time": self.start_time, "da_profit": self.da_profit,
                "rt_profit": self.rt_profit, "elapsed_s": self.elapsed_s,
                "gap": self.gap, "simultaneous": self.simultaneous,
                "simultaneous_mwh": self.simultaneous_mwh,
                "cycles": self.cycles, "einit": self.einit,
                "marginal_energy": self.marginal_energy,
                "marginal_power": self.marginal_power,
                "horizon": self.horizon, "solver": self.solver,
                "termination": self.termination, "solved_ok": self.solved_ok}

    def __str__(self) -> str:
        return self.summary()


def _optimality_gap(results) -> Optional[float]:
    """Percent gap between the solver's bounds, when it reports both."""
    try:
        ub, lb = results.problem.upper_bound, results.problem.lower_bound
        ub, lb = float(ub), float(lb)
    except (AttributeError, TypeError, ValueError):
        return None
    if not (np.isfinite(ub) and np.isfinite(lb)):
        return None
    return abs(ub - lb) * 100.0 / max(0.1, abs(ub))


def extract(name: str, m: pyo.ConcreteModel, battery: Battery, win: Window,
            results, solver_name: str, started: float,
            extras: Optional[dict] = None,
            p_net: Optional[np.ndarray] = None,
            soc: Optional[np.ndarray] = None,
            size_terms: Optional[Sequence[SizeTerm]] = None,
            marginals: Optional[tuple[float, float]] = None,
            executable: Optional[str] = None,
            attach: bool = True, report: bool = True,
            keep_model: bool = True,
            simul_tol: float = 1e-3) -> DispatchResult:
    """Pull the solution off a solved model, attach it, and print one line.

    Models carrying ``uc``/``ud`` are read directly.  A net-power model (the
    robust one) passes ``p_net`` instead and the magnitudes are split from it,
    which is exact there because the formulation cannot charge and discharge
    at once; it passes ``soc`` too, since its own state variables are
    conservative envelopes rather than the energy the battery will really hold.

    Marginal values come either precomputed (``marginals``, for a model that
    re-solved after reading its duals) or from ``size_terms`` and the duals
    still on the model.  ``simul_tol`` is the fraction of the power rating
    below which a charge or discharge counts as off -- small enough to catch
    any real simultaneous operation, large enough to ignore the NLP's
    complementarity slack.
    """
    status = str(results.solver.status)
    termination = str(results.solver.termination_condition)
    solved_ok = solution_ok(results, m)
    h = win.h

    d_e = d_p = _NAN
    if solved_ok:
        if p_net is not None:
            p = np.asarray(p_net, dtype=float)
            uc, ud = np.maximum(p, 0.0), np.maximum(-p, 0.0)
        else:
            uc = np.array([pyo.value(m.uc[t]) for t in m.T], dtype=float)
            ud = np.array([pyo.value(m.ud[t]) for t in m.T], dtype=float)
            p = uc - ud
        if soc is None:
            soc = np.array([pyo.value(m.e[s]) for s in m.S], dtype=float)
        else:
            soc = np.asarray(soc, dtype=float)
        einit = float(pyo.value(m.einit)) if hasattr(m, "einit") else battery.einit
        revenue = battery.dt * win.da * (ud - uc)
        da_profit = float(revenue.sum())
        rt_profit = float((battery.dt * win.rt * (ud - uc)).sum())
        scale = simul_tol * max(battery.p_charge_max, battery.p_discharge_max)
        overlap = np.minimum(uc, ud)
        simultaneous = int(np.sum(overlap > scale))
        simultaneous_mwh = float(battery.dt * overlap[overlap > scale].sum())
        cycles = float((battery.dt * ud).sum() / battery.usable_energy)
        if marginals is not None:
            d_e, d_p = marginals
        elif size_terms is not None:
            d_e, d_p = size_marginals(m, size_terms,
                                      dual_sign(solver_name, executable))
    else:
        uc = ud = p = revenue = np.full(h, _NAN)
        soc = np.full(h + 1, _NAN)
        da_profit = rt_profit = cycles = einit = _NAN
        simultaneous, simultaneous_mwh = 0, 0.0

    result = DispatchResult(
        name=name, solver=solver_name, status=status, termination=termination,
        solved_ok=solved_ok, horizon=h, dt=battery.dt,
        da_profit=da_profit, rt_profit=rt_profit,
        elapsed_s=time.perf_counter() - started,
        gap=_optimality_gap(results), soc=soc, p_net=p, uc=uc, ud=ud,
        revenue=revenue, simultaneous=simultaneous,
        simultaneous_mwh=simultaneous_mwh, cycles=cycles, einit=einit,
        marginal_energy=d_e, marginal_power=d_p,
        start=win.start, start_time=win.start_time, market=win.market,
        battery_specs=battery.to_dict(), extras=extras or {},
        model=m if keep_model else None,
    )
    if attach:
        battery.attach_model(result)
    if report:
        result.report()
    return result


def failed(name: str, battery: Battery, win: Window, started: float,
           message: str, solver_name: str = "none", attach: bool = True,
           report: bool = True) -> DispatchResult:
    """Record a run that could not be solved, rather than raising.

    A sweep over days or initial states should log the bad cell and carry on.
    """
    h = win.h
    result = DispatchResult(
        name=name, solver=solver_name, status="error", termination=message[:120],
        solved_ok=False, horizon=h, dt=battery.dt,
        da_profit=_NAN, rt_profit=_NAN,
        elapsed_s=time.perf_counter() - started,
        soc=np.full(h + 1, np.nan), p_net=np.full(h, np.nan),
        uc=np.full(h, np.nan), ud=np.full(h, np.nan),
        revenue=np.full(h, np.nan), start=win.start,
        start_time=win.start_time, market=win.market,
        battery_specs=battery.to_dict(),
    )
    if attach:
        battery.attach_model(result)
    if report:
        print(f"{name:<10} | FAILED: {message[:100]}")
    return result


def warm_start_from(m: pyo.ConcreteModel) -> None:
    """Freeze the current solution as the initial point for the next solve.

    Pyomo already leaves the values in place, so this mostly documents the
    intent -- but it also fills any variable the first solve left at ``None``,
    which is what makes IPOPT's start point well defined.
    """
    for var in m.component_data_objects(pyo.Var, active=True):
        if var.value is None:
            lb = var.lb if var.lb is not None else 0.0
            ub = var.ub if var.ub is not None else lb
            var.set_value(0.5 * (lb + ub))


# ----------------------------------------------------------------------------
# Many horizons: backtests
# ----------------------------------------------------------------------------

@dataclass
class BacktestResult:
    """One model dispatched over consecutive horizons of a market.

    Exposes the same headline attributes as :class:`DispatchResult` --
    ``da_profit``, ``rt_profit``, ``elapsed_s``, ``simultaneous``,
    ``termination``, ``marginal_energy``... -- summed over the blocks, so it
    can sit in ``battery.models`` and in ``compare_models`` next to a
    single-day run.  The per-block results are on ``blocks``.
    """

    name: str
    solver: str
    horizon: int
    dt: float
    market: str
    start: int
    elapsed_s: float
    blocks: list = field(default_factory=list, repr=False)
    battery_specs: dict = field(default_factory=dict, repr=False)
    options: dict = field(default_factory=dict, repr=False)

    def _sum(self, attr: str, strict: bool = False) -> float:
        values = np.array([getattr(b, attr) for b in self.blocks], dtype=float)
        if not len(values) or (strict and not np.isfinite(values).all()):
            return _NAN
        return float(np.nansum(values))

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    @property
    def n_failed(self) -> int:
        return sum(not b.solved_ok for b in self.blocks)

    @property
    def solved_ok(self) -> bool:
        return bool(self.blocks) and self.n_failed == 0

    @property
    def hours(self) -> float:
        return self.n_blocks * self.horizon * self.dt

    @property
    def days(self) -> float:
        return self.hours / HOURS_PER_DAY

    @property
    def da_profit(self) -> float:
        """Summed over the blocks that solved; check ``n_failed``."""
        return self._sum("da_profit")

    @property
    def rt_profit(self) -> float:
        return self._sum("rt_profit")

    @property
    def profit_per_day(self) -> float:
        return self.da_profit / self.days if self.days else _NAN

    @property
    def rt_profit_per_day(self) -> float:
        return self.rt_profit / self.days if self.days else _NAN

    @property
    def simultaneous(self) -> int:
        return int(sum(b.simultaneous for b in self.blocks))

    @property
    def simultaneous_mwh(self) -> float:
        return self._sum("simultaneous_mwh")

    @property
    def cycles(self) -> float:
        return self._sum("cycles")

    @property
    def marginal_energy(self) -> float:
        """d(DA profit)/d(Emax) over every block, $/MWh; NaN if any block lacks it."""
        return self._sum("marginal_energy", strict=True)

    @property
    def marginal_power(self) -> float:
        """d(DA profit)/d(Pmax) over every block, $/MW; NaN if any block lacks it."""
        return self._sum("marginal_power", strict=True)

    @property
    def termination(self) -> str:
        if not self.blocks:
            return "no blocks"
        if self.n_failed:
            return f"{self.n_failed} of {self.n_blocks} blocks failed"
        kinds = sorted({b.termination for b in self.blocks})
        return f"{'/'.join(kinds)} x {self.n_blocks}"

    @property
    def p_net(self) -> np.ndarray:
        """Signed power over the whole backtest, MW."""
        if not self.blocks:
            return np.empty(0)
        return np.concatenate([b.p_net for b in self.blocks])

    @property
    def soc(self) -> np.ndarray:
        """Energy trajectories, one row of ``horizon + 1`` states per block, MWh."""
        if not self.blocks:
            return np.empty((0, 0))
        return np.vstack([b.soc for b in self.blocks])

    @property
    def einit(self) -> np.ndarray:
        """Starting energy of each block -- what the initial-SOC study reads."""
        return np.array([b.einit for b in self.blocks], dtype=float)

    def to_frame(self):
        """One row per block, as a pandas DataFrame."""
        import pandas as pd
        return pd.DataFrame([b.to_row() for b in self.blocks])

    def summary(self) -> str:
        lines = [f"{self.name:<10} | DA ${self.da_profit:>12,.2f}  "
                 f"RT ${self.rt_profit:>12,.2f} | {self.n_blocks} x "
                 f"{self.horizon} steps ({self.days:.1f} days) | "
                 f"{self.elapsed_s:6.2f} s | {self.termination} ({self.solver})"]
        if self.n_failed:
            first = next(b for b in self.blocks if not b.solved_ok)
            lines.append(
                f"{'':<10} | profits cover the {self.n_blocks - self.n_failed} "
                f"blocks that solved; first failure at step {first.start}: "
                f"{first.termination}")
        if self.simultaneous:
            lines.append(f"{'':<10} | warning: simultaneous charge and discharge "
                         f"in {self.simultaneous} intervals "
                         f"({self.simultaneous_mwh:,.2f} MWh)")
        return "\n".join(lines)

    def report(self) -> "BacktestResult":
        print(self.summary())
        return self

    def to_row(self) -> dict:
        return {"model": self.name, "days": self.days, "blocks": self.n_blocks,
                "da_profit": self.da_profit, "rt_profit": self.rt_profit,
                "elapsed_s": self.elapsed_s, "simultaneous": self.simultaneous,
                "cycles": self.cycles, "marginal_energy": self.marginal_energy,
                "marginal_power": self.marginal_power, "solver": self.solver,
                "termination": self.termination}

    def __str__(self) -> str:
        return self.summary()


def _accepts(func, name: str) -> bool:
    params = inspect.signature(func).parameters
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def run(model, battery: Battery, market, rt=None, **options):
    """Run one model by name: ``dispatch.run("milp", battery, market)``."""
    return model_module(model).run(battery, market, rt, **options)


def backtest(model, battery: Battery, market, rt=None, *,
             days: Optional[float] = None, blocks: Optional[int] = None,
             start: int = 0, horizon: Optional[int] = None,
             carry_soc: Optional[bool] = None, attach: bool = True,
             report: bool = True, progress: Union[bool, int] = False,
             **options) -> BacktestResult:
    """Dispatch ``model`` over consecutive horizons of ``market``.

    The market is cut into whole blocks of ``horizon`` steps (default
    ``battery.h``, normally a day) from ``start``, and each block is solved on
    its own -- how a battery that re-plans every day operates, and how the
    sizing LP treats the same data.  ``days`` or ``blocks`` limits how much of
    the market is used; the default is all of it.

    ``carry_soc`` starts each block where the last one ended.  It defaults to
    on when ``cyclic=False`` is passed -- otherwise every day would restart
    from the same ``einit`` however the previous one finished -- and changes
    nothing under the default ``cyclic=True``.

    Everything else (``solver``, ``free_einit``, ``n_elements``...) goes to
    the model's ``run``.  A block that fails is recorded and the walk goes on;
    ``n_failed`` and the summary say so.  ``progress=True`` (or an integer
    interval) prints a line every so many blocks.
    """
    module = model_module(model)
    started = time.perf_counter()
    mkt = as_market(battery, market, rt)
    h = int(horizon) if horizon is not None else int(battery.h)
    if days is not None and blocks is not None:
        raise ValueError("give days or blocks, not both")
    n = mkt.n_blocks(h, start)
    if days is not None:
        n = min(n, int(np.floor(days * HOURS_PER_DAY / (h * battery.dt) + 1e-9)))
    if blocks is not None:
        n = min(n, int(blocks))
    if n < 1:
        raise ValueError(
            f"{mkt.name} has {len(mkt) - start} steps from step {start}, which "
            f"is not one whole {h}-step block (or days/blocks asked for none)")

    if carry_soc is None:
        carry_soc = (not options.get("cyclic", True)
                     and not options.get("free_einit", False))
    every = progress if (isinstance(progress, int) and not isinstance(progress, bool)
                         and progress > 1) else max(1, n // 10)
    for flag in ("attach", "report", "keep_model", "start"):
        options.pop(flag, None)
    keep = {"keep_model": False} if _accepts(module.run, "keep_model") else {}

    current = battery
    results = []
    for i in range(n):
        s = start + i * h
        res = module.run(current, mkt, None, h, start=s, attach=False,
                         report=False, **keep, **options)
        results.append(res)
        if carry_soc and res.solved_ok:
            end = float(np.clip(res.soc[-1], battery.emin, battery.emax))
            current = current.resize(einit=end)
        if progress and (i + 1) % every == 0:
            print(f"  {module.NAME}: {i + 1}/{n} blocks, "
                  f"{time.perf_counter() - started:.1f} s")

    out = BacktestResult(
        name=module.NAME, solver=results[0].solver, horizon=h, dt=battery.dt,
        market=mkt.name, start=int(start),
        elapsed_s=time.perf_counter() - started, blocks=results,
        battery_specs=battery.to_dict(), options=dict(options))
    if attach:
        battery.attach_model(out)
    if report:
        out.report()
    return out


def run_all(battery: Battery, market, rt=None, *,
            models: Sequence[str] = MODEL_NAMES,
            days: Optional[float] = None, start: int = 0,
            horizon: Optional[int] = None,
            solver: Optional[str] = None, nlp_solver: Optional[str] = None,
            model_options: Optional[dict] = None,
            skip_unavailable: bool = True, **common) -> dict:
    """Run each model in turn on the same battery and market, and compare.

    With ``days=None`` each model solves one horizon from ``start``; with
    ``days`` set, each is backtested over that many days.  ``solver`` goes to
    the LP and MILP models and the first stage of ``warmNLP``, ``nlp_solver``
    to ``nlp`` and the second stage of ``warmNLP``.

    ``common`` keyword arguments go to every model whose ``run`` accepts them
    (``cyclic``, ``free_einit``...); ``model_options`` holds per-model ones,
    e.g. ``{"milp": {"mip_gap": 1e-3}, "composite": {"n_elements": 8}}``.
    Results land in ``battery.models``.  With ``skip_unavailable`` a model
    whose solver or module is missing is noted and skipped.
    """
    model_options = {canonical_name(k): v
                     for k, v in (model_options or {}).items()}
    unused = set(common)
    for raw in models:
        name = canonical_name(raw)
        try:
            module = model_module(name)
        except ModelUnavailable as exc:
            print(f"{name:<10} | skipped: {exc}")
            continue
        if name == "nlp":
            call = dict(solver=nlp_solver)
        elif name == "warmNLP":
            call = dict(solver=solver, nlp_solver=nlp_solver)
        else:
            call = dict(solver=solver)
        for key, value in common.items():
            if _accepts(module.run, key):
                call[key] = value
                unused.discard(key)
        call.update(model_options.get(name, {}))
        try:
            if days is None:
                module.run(battery, market, rt, horizon, start=start, **call)
            else:
                backtest(module, battery, market, rt, days=days, start=start,
                         horizon=horizon, **call)
        except SolverUnavailable as exc:
            if skip_unavailable:
                print(f"{name:<10} | skipped: {exc}")
                continue
            raise
    if unused:
        warnings.warn(f"no model accepted {sorted(unused)}", stacklevel=2)
    print()
    battery.compare_models()
    return battery.models
