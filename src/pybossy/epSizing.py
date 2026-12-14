"""
epSizing.py -- energy and power sizing (proposal section 2.2.1 and 3.2.1).

Usage
-----
One call, with the battery and market objects::

    from pybossy import Battery, EnergyMarket, epSizing

    market = EnergyMarket.from_csv("ak_hub_2025.csv", dt=1/12)
    batt = Battery.from_duration(pmax=10, duration=2)

    result = epSizing.size_battery(batt, market)
    result = epSizing.size_battery(batt, market, model="robust",
                                   cost_per_kwh=150, cost_per_kw=400, years=15)
    batt = result.battery        # the resized battery

Bare ``da``/``rt`` arrays or Series still work in place of the market --
``size_battery(batt, da, rt)`` -- and are checked the same way.

``model`` is ``"relaxed"`` (default), ``"robust"`` or ``"composite"``.
``cost_per_kwh`` defaults to 125, ``cost_per_kw`` to 500, ``years`` to 10,
``discount_rate`` to 0.

That call does the left-hand side of the workflow diagram under the hood:

1. **Initial run.** Backtest the battery as specified with the chosen model's
   ``d_*`` dispatch module (``dispatch.backtest``), over exactly the blocks
   the sizing LP will use, and read the notes' grow/stop test off its
   marginal values.  Kept on ``result.before``.
2. **Sizing.** Solve the joint dispatch-and-sizing LP (below) against the
   day-ahead prices, which is where the schedule is committed.
3. **Check run.** Backtest the resized battery the same way.  Its day-ahead
   profit must equal the sizing LP's gross profit -- the two are the same
   model at the same size -- and ``result.extras["check_gap"]`` reports any
   difference.  At an interior optimum the grow/stop test should now
   balance.  Kept on ``result.after``, and attached to
   ``result.battery.models`` like any other backtest.

Pass ``run_dispatch=False`` to skip steps 1 and 3 inside a sweep; each is one
LP per block.

The rule
--------
The rule in the notes is the marginal one: capacity is worth adding while the
value of one more MWh, per day, beats its daily cost
``D = C * 1000 * CRF / 365``, and likewise for one more MW.  The value of one
more MWh is not the sum of the energy-cap duals alone.  ``emin`` and ``einit``
are held at fractions ``m`` and ``f`` of ``Emax`` and the horizon ends where it
started, so with nu-bar / nu-under the duals of the cap and the floor and
``mu`` the energy-balance duals (the appendix derives it),

    dV/dEmax = (1 - f) sum nu-bar + (f - m) sum nu-under - f (1 - rho) sum mu

which is ``sum nu-bar`` only for a battery that starts empty with no floor and
no self-discharge.  The power marginal is the sum of the power-limit duals.

That rule is the stationarity condition of a single LP, so this module solves
the LP instead of iterating.  Put ``Emax`` and ``Pmax`` in as variables and
maximise

    sum_t pi_t (p_dis - p_ch) dt  -  N (D_E Emax + D_P Pmax)

and the optimality condition on ``Emax`` reads ``dV/dEmax = N D_E`` whenever
the answer is interior: grow while the marginal value beats the marginal
cost, stop when it doesn't.  One solve, no loop, no iteration tolerance, and
the marginals still come back so the numbers can be checked against the rule
by hand -- :func:`SizingResult.summary` prints both sides.

Which dispatch model
--------------------
The choice matters more here than it does for dispatch: the relaxation
overstates what a battery earns, so it oversizes, and the proposal says so.
The other two are conservative in different ways, and the spread between the
three is a more honest answer than any one of them -- see
:func:`compare_models`.

The composite model stays linear under sizing, which is not obvious.  Its
buffer is ``eps~ * Emax`` with ``eps~`` proportional to ``alpha = Pmax/Emax``,
so the ``Emax`` cancels and the buffer is a fixed quantity of energy set by
power alone: ``dt_ctrl * (eta_c + 1/eta_d) * Pmax``.  Like the dispatch model, it
needs a symmetric battery (``pmin == -pmax``) and raises otherwise.

What the LP decides, and what it cannot
---------------------------------------
A price-taking battery's arbitrage profit is exactly linear in its size:
double ``Emax`` and ``Pmax`` together and the revenue doubles, because nothing
in the model reacts to how big the battery is.  Capex is linear too, so the
objective is linear along every ray from the origin.  The consequence is that
the *scale* has no interior optimum.  If a MW-and-MWh of capacity pays for
itself, more of it pays more, and the answer runs to whatever bound it is
given; if it doesn't, the answer runs to the lower bound.

So what sizing actually determines is the *ratio* -- the duration, hours of
storage per MW -- plus a verdict on whether the project clears its capex at
all.  A result sitting on a bound should be read as "this ratio, and bigger"
rather than as a recommended nameplate.  The summary says so when it happens.

Fixing one side reproduces the workflow diagram's two steps, and each of those
*does* have an interior optimum, because once power is capped, capacity has
diminishing returns::

    epSizing.size_battery(batt, market, pmax_bounds=(p, p))  # energy
    epSizing.size_battery(batt, market, emax_bounds=(e, e))  # power

Fixing the duration
-------------------
``duration=2`` holds the answer to a 2-hour battery: one more constraint,
``(1 - emin/emax) * Emax == duration * (pmin/pmax ratio) * Pmax``, still
linear.  That is the opposite of the two steps above: it pins the ratio and
leaves the scale, which is exactly the part with no interior optimum, so the
answer always sits on a bound.  Read it as a verdict on whether a battery of
that duration clears its capex here, and size it by choosing the bound::

    epSizing.size_battery(batt, market, duration=2)                # verdict
    epSizing.size_battery(batt, market, duration=2,
                          pmax_bounds=(50, 50))                    # 50 MW / 2 h

Give one of ``emax_bounds``/``pmax_bounds`` and the other is derived through
the duration; give both and they must admit that duration.

Bounds
------
``emax_bounds`` and ``pmax_bounds`` are ``(low, high)`` in MWh and MW.  Left
out, each defaults to a third of the current value up to three times it.

Sizing over more than one day
-----------------------------
A long series is cut into blocks of ``battery.h`` steps, each dispatched
independently but all sharing one ``Emax`` and one ``Pmax``, with capex
charged once per day covered.  The dispatch runs in steps 1 and 3 use the same
blocks.  To size on part of the data, slice the market first, e.g.
``market.window(0, 90 * 288)`` for the first 90 days of 5-minute data.

The answer is neither the mean nor the median of per-day sizes.  It is the
one size that maximises total profit less total capex over every block at
once, so at an interior optimum the *average* marginal value per day equals
the daily capex: good days and bad days are weighed by what they earn, not
by the size each would have picked alone.

``per_horizon=True`` (or ``per_horizon_csv="path.csv"``) also sizes every
block on its own and keeps one row per horizon -- each block's own answer
next to how that block fared at the joint size -- as a diagnostic of how much
the answer moves from day to day.

Capex
-----
Daily capex per MWh or MW is ``C * 1000 * CRF(r, Y) / 365``, where
``CRF = r (1+r)^Y / ((1+r)^Y - 1)`` turns the installed cost into a level
annual payment at ``discount_rate`` r.  At r = 0 (the default) it is the
notes' straight-line ``C * 1000 / (365 * Y)``.

What carries over to the sized battery
--------------------------------------
Efficiencies, timestep, horizon and self-discharge (``battery.rho``) are
kept.  ``emin`` and
``einit`` are held at their fractions of ``Emax`` -- in the LP and on the
returned battery alike -- and the discharge rating at its ratio to the charge
rating, so a reserve floor, a starting state of charge and an asymmetric
inverter all survive a resize.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pyomo.environ as pyo

if __package__:
    from .battery import HOURS_PER_DAY, Battery
    from .energyMarket import EnergyMarket
    from .Dispatch import dispatch
else:  # pragma: no cover - a flat folder of scripts
    from battery import HOURS_PER_DAY, Battery
    from energyMarket import EnergyMarket
    import dispatch


#: Installed cost of the energy part, $/kWh.  The proposal's figure.
DEFAULT_ENERGY_COST_PER_KWH = 125.0

#: Installed cost of the power part, $/kW -- the inverter.  Still a rough
#: figure that wants better sourcing.
DEFAULT_POWER_COST_PER_KW = 500.0

#: Years to recover the capital expenditure.
DEFAULT_YEARS = 10.0

#: Annual discount rate for annualising capex (0.07 = 7%).  Zero reproduces
#: the notes' straight-line ``C / Y``.
DEFAULT_DISCOUNT_RATE = 0.0

#: How far sizing may wander from the battery it started with.
DEFAULT_BOUND_FACTORS = (1.0 / 3.0, 3.0)

#: User-facing model names -> the LP variant and ``d_*`` module behind each.
MODELS = {"relaxed": "relaxLP", "robust": "robustLP", "composite": "composite"}
DEFAULT_MODEL = "relaxed"

_NAN = float("nan")


def capital_recovery_factor(discount_rate: float, years: float) -> float:
    """``r (1+r)^Y / ((1+r)^Y - 1)``: the share of capex owed each year.

    The level annual payment that repays one dollar over ``Y`` years at rate
    ``r``.  At ``r = 0`` it is ``1 / Y``, the notes' straight-line figure.
    """
    if years <= 0:
        raise ValueError(f"years must be positive, got {years}")
    if discount_rate < 0:
        raise ValueError(f"discount_rate must be non-negative, got {discount_rate}")
    if discount_rate == 0:
        return 1.0 / years
    growth = (1.0 + discount_rate) ** years
    return discount_rate * growth / (growth - 1.0)


def daily_capex(cost_per_kwh_or_kw: float, years: float = DEFAULT_YEARS,
                discount_rate: float = DEFAULT_DISCOUNT_RATE) -> float:
    """``D = C * 1000 * CRF(r, Y) / 365``, the daily cost of one MWh or one MW.

    ``CRF`` is the capital recovery factor, so the capex is repaid as a level
    annuity at ``discount_rate``.  At the default rate of zero this is the
    notes' ``C * 1000 / (365 * Y)``.  No inflation and no degradation.
    Multiplying by 1000 converts $/kWh to $/MWh (or $/kW to $/MW).
    """
    if cost_per_kwh_or_kw < 0:
        raise ValueError(f"cost must be non-negative, got {cost_per_kwh_or_kw}")
    return (cost_per_kwh_or_kw * 1000.0
            * capital_recovery_factor(discount_rate, years) / 365.0)


def _money(x: float) -> str:
    return "n/a" if x != x else f"${x:,.2f}"


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------

def _resolve_model(model: str) -> tuple[str, str]:
    """``(public name, internal name)``.  The old internal names still work."""
    lookup = {k: k for k in MODELS}
    lookup.update({v.lower(): k for k, v in MODELS.items()})
    public = lookup.get(str(model).strip().lower())
    if public is None:
        raise ValueError(
            f"model must be one of {', '.join(repr(k) for k in MODELS)}, "
            f"got {model!r}")
    return public, MODELS[public]


def _market(battery: Battery, market, rt=None) -> EnergyMarket:
    """The market to size against, checked against the battery.

    Takes an :class:`EnergyMarket` or a ``(da, rt)`` pair, exactly like the
    dispatch models -- the same check, so a timestep mismatch or misaligned
    timestamps fail here before any solve.  Sizing needs every price, so a
    gap anywhere raises rather than being found halfway through a backtest.
    """
    mkt = dispatch.as_market(battery, market, rt)
    gaps = mkt.missing()
    if any(gaps.values()):
        raise ValueError(
            f"{mkt.name} has missing prices (day-ahead {gaps['da']}, "
            f"real-time {gaps['rt']}); fill or drop them before sizing, e.g. "
            f"market.fill_missing()")
    return mkt


# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------

@dataclass
class MarginalTest:
    """The notes' grow/stop test at one battery size, from a dispatch backtest.

    ``marginal_energy`` is the value of one more MWh per day and
    ``marginal_power`` of one more MW per day, read off the duals of the
    ``d_*`` model's constraints by ``dispatch``.  They include the parts of the
    derivative that run through ``emin`` and ``einit`` (both fractions of
    ``Emax``) and the discharge rating, so they are a supergradient of the
    same value function the sizing LP maximises: at the sized battery they
    fall inside the sizing LP's finite-difference bracket.
    """

    emax: float
    pmax: float
    days: float
    da_profit_per_day: float
    marginal_energy: float
    marginal_power: float
    cost_energy: float                 # D_E, $/MWh/day
    cost_power: float                  # D_P, $/MW/day
    rt_profit_per_day: float = float("nan")
    dispatch: object = field(default=None, repr=False)   # the BacktestResult

    @property
    def grow_energy(self) -> Optional[bool]:
        e = self.marginal_energy
        return None if e != e else bool(e >= self.cost_energy)

    @property
    def grow_power(self) -> Optional[bool]:
        p = self.marginal_power
        return None if p != p else bool(p >= self.cost_power)

    def summary(self, label: str = "dispatch") -> str:
        def verdict(v):
            return "n/a" if v is None else ("grow" if v else "stop")
        return "\n".join([
            f"  {label} at {self.pmax:,.1f} MW / {self.emax:,.1f} MWh: "
            f"DA {_money(self.da_profit_per_day)}/day, "
            f"RT {_money(self.rt_profit_per_day)}/day",
            f"    energy {_money(self.marginal_energy)}/MWh/day vs "
            f"{_money(self.cost_energy)} -> {verdict(self.grow_energy)}",
            f"    power  {_money(self.marginal_power)}/MW/day vs "
            f"{_money(self.cost_power)} -> {verdict(self.grow_power)}",
        ])


@dataclass
class SizingResult:
    """What the sizing LP decided, and the marginal numbers behind it."""

    model: str                         # "relaxed", "robust" or "composite"
    solver: str
    solved_ok: bool
    termination: str
    elapsed_s: float

    battery: Battery                   # resized copy of the input
    emax: float
    pmax: float
    emax_before: float
    pmax_before: float

    gross_profit: float                # DA arbitrage revenue over the sample
    capex: float                       # capex charged over the same sample
    net_value: float                   # objective: gross - capex
    days: float
    blocks: int
    horizon: int

    # What the user passed in
    cost_per_kwh: float = DEFAULT_ENERGY_COST_PER_KWH
    cost_per_kw: float = DEFAULT_POWER_COST_PER_KW
    years: float = DEFAULT_YEARS
    discount_rate: float = DEFAULT_DISCOUNT_RATE

    # The notes' test, per day: value of one more unit against its daily cost
    marginal_energy: float = _NAN      # $/MWh/day
    marginal_power: float = _NAN       # $/MW/day
    cost_energy: float = _NAN          # D_E, $/MWh/day
    cost_power: float = _NAN           # D_P, $/MW/day

    emax_bounds: tuple = (_NAN, _NAN)
    pmax_bounds: tuple = (_NAN, _NAN)
    emax_at_bound: Optional[str] = None
    pmax_at_bound: Optional[str] = None
    duration_fixed: Optional[float] = None   # hours, when the user pinned it

    # The dispatch runs done under the hood (None with run_dispatch=False)
    before: Optional[MarginalTest] = None
    after: Optional[MarginalTest] = None

    # One row per horizon, each block sized on its own (per_horizon=True)
    per_horizon: Optional[list] = field(default=None, repr=False)

    market: str = ""
    extras: dict = field(default_factory=dict, repr=False)
    pyomo_model: object = field(default=None, repr=False)

    @property
    def duration(self) -> float:
        """Hours of discharge at the sized power."""
        return self.battery.duration

    @property
    def profit_per_day(self) -> float:
        return self.gross_profit / self.days if self.days else _NAN

    @property
    def scale_unbounded(self) -> Optional[str]:
        """``"grow"``, ``"shrink"`` or None, when both sizes sit on a bound.

        Both at the top means the economics wanted a bigger battery than the
        bounds allowed; both at the bottom means a smaller one, or none. Either
        way the nameplate is the bound's, not the market's -- only the ratio is.
        """
        if self.emax_at_bound == "upper" and self.pmax_at_bound == "upper":
            return "grow"
        if self.emax_at_bound == "lower" and self.pmax_at_bound == "lower":
            return "shrink"
        return None

    def summary(self) -> str:
        if not self.solved_ok:
            return f"sizing ({self.model}) | failed: {self.termination}"
        lines = [
            f"sizing ({self.model}) | {self.pmax_before:,.1f} MW / "
            f"{self.emax_before:,.1f} MWh  ->  {self.pmax:,.1f} MW / "
            f"{self.emax:,.1f} MWh ({self.duration:.2f} h"
            f"{', fixed' if self.duration_fixed is not None else ''})",
            f"  capex ${self.cost_per_kwh:,.0f}/kWh + ${self.cost_per_kw:,.0f}/kW "
            f"over {self.years:g} yr"
            f"{f' at {100 * self.discount_rate:g}%' if self.discount_rate else ''}"
            f" = {_money(self.cost_energy)}/MWh/day + "
            f"{_money(self.cost_power)}/MW/day",
            (f"  net value ${self.net_value:,.2f} over {self.days:.1f} day(s) "
             f"= ${self.profit_per_day:,.2f}/day gross, "
             f"${self.capex / self.days:,.2f}/day capex") if self.days else "",
            (f"  marginal energy {self._bracket('energy')}/MWh/day "
             f"vs cost {_money(self.cost_energy)}"
             if "energy_left" in self.extras else ""),
            (f"  marginal power  {self._bracket('power')}/MW/day "
             f"vs cost {_money(self.cost_power)}"
             if "power_left" in self.extras else ""),
            self.before.summary("initial run") if self.before else "",
            self.after.summary("check run  ") if self.after else "",
            self._per_horizon_summary(),
            (f"  warning: the check run's DA profit differs from the sizing "
             f"LP's by {_money(self.extras['check_gap'])}; the two models "
             f"should be identical at this size"
             if abs(self.extras.get("check_gap", 0.0)) >
             1e-5 * max(1.0, abs(self.gross_profit)) else ""),
            f"  solved in {self.elapsed_s:.2f} s ({self.termination}, {self.solver})",
        ]
        scale = self.scale_unbounded
        if self.duration_fixed is not None and scale:
            gross, cost = self.profit_per_day, self.capex / self.days
            if scale == "grow":
                verdict = (f"a {self.duration_fixed:g} h battery clears its "
                           f"capex on these prices (${gross:,.2f}/day gross vs "
                           f"${cost:,.2f}/day capex at this size), and a bigger "
                           f"one would clear it by proportionally more")
            else:
                verdict = (f"a {self.duration_fixed:g} h battery does not clear "
                           f"its capex on these prices at any scale. Check "
                           f"cost_per_kwh and cost_per_kw before believing it")
            lines.append(
                f"  Duration is fixed, so only scale was free, and profit and "
                f"capex are both linear in scale: the answer is always a bound, "
                f"here the {'upper' if scale == 'grow' else 'lower'} one. Read it "
                f"as a verdict: {verdict}. The nameplate is the bounds', not "
                f"the market's.")
        elif scale == "grow":
            lines.append(
                f"  Both sizes are at their upper bounds, so this clears capex "
                f"and wants to be bigger. Profit is linear in size for a price "
                f"taker, so scale has no interior optimum and the "
                f"{self.duration:.2f} h here is just the ratio of the bounds, "
                f"not a duration the data chose. Pin power -- "
                f"pmax_bounds=(P, P) -- and size energy against it for that.")
        elif scale == "shrink":
            lines.append(
                f"  Both sizes are at their lower bounds, so this battery does "
                f"not clear its capex on these prices at any scale, and the "
                f"{self.duration:.2f} h is the ratio of the bounds rather than "
                f"a chosen duration. Check cost_per_kwh and cost_per_kw before "
                f"believing it.")
        elif self.emax_at_bound:
            lines.append(
                f"  Emax stopped at its {self.emax_at_bound} bound "
                f"({self.emax_bounds[0 if self.emax_at_bound == 'lower' else 1]:,.1f} "
                f"MWh), so the data wanted to go further -- widen emax_bounds "
                f"to find out how far")
        if self.pmax_at_bound and not scale:
            lines.append(
                f"  Pmax stopped at its {self.pmax_at_bound} bound "
                f"({self.pmax_bounds[0 if self.pmax_at_bound == 'lower' else 1]:,.1f} "
                f"MW), same caveat")
        return "\n".join(line for line in lines if line)

    def per_horizon_frame(self):
        """The per-horizon sizings as a pandas DataFrame, one row per block."""
        if self.per_horizon is None:
            raise ValueError("no per-horizon sizing on this result; pass "
                             "per_horizon=True to size_battery")
        import pandas as pd
        return pd.DataFrame(self.per_horizon)

    def per_horizon_to_csv(self, path, **to_csv_kwargs) -> str:
        """Write :meth:`per_horizon_frame` to ``path``; returns the path."""
        self.per_horizon_frame().to_csv(path, index=False, **to_csv_kwargs)
        return str(path)

    def _per_horizon_summary(self) -> str:
        rows = [r for r in (self.per_horizon or []) if r["solved_ok"]]
        if not rows:
            return ("  per-horizon sizing: no block solved"
                    if self.per_horizon else "")
        emax = np.array([r["emax"] for r in rows])
        pmax = np.array([r["pmax"] for r in rows])
        on_bound = sum(bool(r["emax_at_bound"] or r["pmax_at_bound"]) for r in rows)
        return (f"  per-horizon sizing ({len(rows)} of {len(self.per_horizon)} "
                f"blocks solved): Emax median {np.median(emax):,.1f} MWh "
                f"[{emax.min():,.1f}, {emax.max():,.1f}], Pmax median "
                f"{np.median(pmax):,.1f} MW [{pmax.min():,.1f}, {pmax.max():,.1f}]; "
                f"{on_bound} on a bound")

    def _bracket(self, which: str) -> str:
        """Left and right derivative as a range."""
        left = self.extras.get(f"{which}_left", _NAN)
        right = self.extras.get(f"{which}_right", _NAN)
        if left != left:
            return "$ n/a"
        if abs(left - right) < 0.005:
            return f"${left:,.2f}"
        return f"${left:,.2f} (last unit) to ${right:,.2f} (next)"

    def brackets_cost(self) -> dict:
        """Does the daily capex sit between the last and next unit's value?

        True is the notes' rule satisfied exactly: the last unit paid for
        itself and the next one would not.  False means the answer is on a
        bound instead of at the economic optimum.  None for a size that was
        pinned (equal bounds) or has no marginals, and for both sizes when the
        duration was fixed: Emax and Pmax then move together, so neither
        one's rule describes the optimum.
        """
        if self.duration_fixed is not None:
            return {"energy": None, "power": None}
        out = {}
        for which, cost, bounds in (("energy", self.cost_energy, self.emax_bounds),
                                    ("power", self.cost_power, self.pmax_bounds)):
            left = self.extras.get(f"{which}_left", _NAN)
            right = self.extras.get(f"{which}_right", _NAN)
            pinned = bounds[1] <= bounds[0] * (1 + 1e-9)
            out[which] = (None if pinned or left != left or right != right
                          else bool(right - 1e-6 <= cost <= left + 1e-6))
        return out

    def report(self) -> "SizingResult":
        print(self.summary())
        return self

    def __str__(self) -> str:
        return self.summary()


# ----------------------------------------------------------------------------
# Under the hood: the LP dispatch runs
# ----------------------------------------------------------------------------

def _dispatch_options(internal: str, cyclic: bool, free_einit: bool,
                      n_elements: int, m_ctrl: int) -> dict:
    """The ``d_*`` run options that make the dispatch model match the sizing LP.

    ``carry_soc=False`` because the sizing LP starts every block at
    ``einit``; ``backtest`` would otherwise carry the end state forward when
    ``cyclic=False`` and the check run would solve a different problem.
    """
    options = {"cyclic": cyclic, "free_einit": free_einit, "duals": True,
               "carry_soc": False}
    if internal == "composite":
        options.update(n_elements=n_elements, m_ctrl=m_ctrl)
    return options


def _marginal_test(battery: Battery, market: EnergyMarket, internal: str,
                   block_steps: int, n_blocks: int, d_energy: float,
                   d_power: float, solver: Optional[str],
                   executable: Optional[str], options: dict,
                   attach: bool = False) -> MarginalTest:
    """Backtest at the battery's current size and apply the notes' test.

    Runs the chosen ``d_*`` module over the same ``n_blocks`` blocks of
    ``block_steps`` the sizing LP sees, so the two describe the same problem.
    """
    bt = dispatch.backtest(internal, battery, market, horizon=block_steps,
                           blocks=n_blocks, solver=solver,
                           executable=executable, attach=attach,
                           report=False, **options)
    days = bt.days
    return MarginalTest(
        emax=battery.emax, pmax=battery.p_charge_max, days=days,
        da_profit_per_day=bt.da_profit / days if days else _NAN,
        rt_profit_per_day=bt.rt_profit / days if days else _NAN,
        marginal_energy=bt.marginal_energy / days if days else _NAN,
        marginal_power=bt.marginal_power / days if days else _NAN,
        cost_energy=d_energy, cost_power=d_power, dispatch=bt)


# ----------------------------------------------------------------------------
# Under the hood: the sizing LP
# ----------------------------------------------------------------------------

def _blocks(prices: np.ndarray, block_steps: int) -> np.ndarray:
    """Cut a price series into whole blocks of ``block_steps``."""
    n = len(prices) // block_steps
    if n < 1:
        raise ValueError(
            f"need at least {block_steps} prices for one block, got {len(prices)}. "
            f"Shorten the horizon with battery.set_horizon(steps=...) or pass "
            f"block_steps=..."
        )
    return np.asarray(prices[:n * block_steps], dtype=float).reshape(n, block_steps)


def _resolve_bounds(current: float, bounds: Optional[Sequence[float]],
                    label: str) -> tuple[float, float]:
    if bounds is None:
        lo, hi = (current * DEFAULT_BOUND_FACTORS[0],
                  current * DEFAULT_BOUND_FACTORS[1])
    else:
        lo, hi = float(bounds[0]), float(bounds[1])
    if lo <= 0:
        raise ValueError(f"{label} lower bound must be positive, got {lo}")
    if hi < lo:
        raise ValueError(f"{label} bounds are inverted: ({lo}, {hi})")
    return lo, hi


def _duration_bounds(battery: Battery, duration: float,
                     emax_bounds: Optional[Sequence[float]],
                     pmax_bounds: Optional[Sequence[float]]
                     ) -> tuple[tuple[float, float], tuple[float, float]]:
    """Bounds for a fixed-duration sizing, where ``Emax = k * Pmax``.

    ``k`` is the MWh of ``Emax`` per MW of charge rating that gives
    ``duration`` hours of usable energy at the full discharge rating.  A side
    left out is derived from the other through ``k`` (power from its default
    when both are), so the defaults always meet the duration line.  Given
    both, they must: the line has to cross the box, or nothing is feasible.
    """
    ratio = battery.p_discharge_max / battery.p_charge_max
    k = duration * ratio / (1.0 - battery.emin / battery.emax)
    if pmax_bounds is None and emax_bounds is not None:
        e_lo, e_hi = _resolve_bounds(battery.emax, emax_bounds, "emax")
        p_lo, p_hi = e_lo / k, e_hi / k
    else:
        p_lo, p_hi = _resolve_bounds(battery.p_charge_max, pmax_bounds, "pmax")
        if emax_bounds is None:
            e_lo, e_hi = p_lo * k, p_hi * k
        else:
            e_lo, e_hi = _resolve_bounds(battery.emax, emax_bounds, "emax")
    if max(p_lo, e_lo / k) > min(p_hi, e_hi / k) * (1 + 1e-9):
        raise ValueError(
            f"no battery inside emax_bounds ({e_lo:g}, {e_hi:g}) MWh and "
            f"pmax_bounds ({p_lo:g}, {p_hi:g}) MW has a {duration:g} h "
            f"duration (that needs Emax = {k:.4g} x Pmax). Widen a bound, or "
            f"give only one of them and the other is derived.")
    return (e_lo, e_hi), (p_lo, p_hi)


def _build_sizing_lp(battery: Battery, price_blocks: np.ndarray, internal: str,
                     d_energy: float, d_power: float,
                     emax_bounds: Optional[Sequence[float]] = None,
                     pmax_bounds: Optional[Sequence[float]] = None,
                     cyclic: bool = True, free_einit: bool = False,
                     n_elements: int = 4, m_ctrl: int = 1,
                     duration: Optional[float] = None) -> pyo.ConcreteModel:
    """The joint dispatch-and-sizing LP, shared by all three model variants.

    Everything that was a fixed limit becomes a multiple of a decision
    variable, which keeps the problem linear:

    * ``uc <= Pmax`` and ``ud <= ratio * Pmax``, so an asymmetric battery keeps
      its charge/discharge ratio while both ratings scale together.
    * ``emin`` and ``einit`` are held at their current *fractions* of ``Emax``,
      so a reserve floor and a starting state of charge survive a resize
      instead of becoming nonsense at the new capacity.

    Each variant is the matching ``d_*`` model with the two sizes as
    variables and the blocks stacked: at fixed sizes the LP separates into one
    dispatch per block, which is what the check run confirms.

    ``duration`` adds ``C_duration``, ``(1 - emin/emax) * Emax == duration *
    ratio * Pmax``: usable energy equals ``duration`` hours at the full
    discharge rating, which is how :attr:`Battery.duration` is defined.
    """
    n_blocks, h = price_blocks.shape
    dt = battery.dt
    days = n_blocks * h * dt / HOURS_PER_DAY

    if duration is not None:
        duration = float(duration)
        if not duration > 0:
            raise ValueError(f"duration must be positive, got {duration}")
        (emax_lo, emax_hi), (pmax_lo, pmax_hi) = _duration_bounds(
            battery, duration, emax_bounds, pmax_bounds)
    else:
        emax_lo, emax_hi = _resolve_bounds(battery.emax, emax_bounds, "emax")
        pmax_lo, pmax_hi = _resolve_bounds(battery.p_charge_max, pmax_bounds, "pmax")

    ratio = battery.p_discharge_max / battery.p_charge_max   # 1.0 when symmetric
    emin_frac = battery.emin / battery.emax
    soc_frac = battery.einit / battery.emax

    m = pyo.ConcreteModel()
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    m.B = pyo.Set(initialize=range(n_blocks), ordered=True)
    m.T = pyo.Set(initialize=range(h), ordered=True)
    m.S = pyo.Set(initialize=range(h + 1), ordered=True)

    m.dt = pyo.Param(initialize=dt)
    m.eta_c = pyo.Param(initialize=battery.eta_c)
    m.eta_d = pyo.Param(initialize=battery.eta_d)
    m.rho = pyo.Param(initialize=battery.rho)
    m.ratio = pyo.Param(initialize=ratio)
    m.price = pyo.Param(m.B, m.T, initialize={
        (b, t): float(price_blocks[b, t])
        for b in range(n_blocks) for t in range(h)})

    # ---- the two things being sized ----
    m.Emax = pyo.Var(bounds=(emax_lo, emax_hi))
    m.Pmax = pyo.Var(bounds=(pmax_lo, pmax_hi))
    if duration is not None:
        # Usable energy = duration x discharge rating, both linear in the sizes
        m.C_duration = pyo.Constraint(
            expr=(1.0 - emin_frac) * m.Emax == duration * ratio * m.Pmax)

    m.e = pyo.Var(m.B, m.S, domain=pyo.NonNegativeReals)
    if free_einit:
        m.einit = pyo.Var(m.B, domain=pyo.NonNegativeReals)
        m.C_einit_hi = pyo.Constraint(m.B, rule=lambda m, b: m.einit[b] <= m.Emax)
        m.C_einit_lo = pyo.Constraint(
            m.B, rule=lambda m, b: m.einit[b] >= emin_frac * m.Emax)
    else:
        m.einit = pyo.Expression(m.B, rule=lambda m, b: soc_frac * m.Emax)

    # ---- energy limits: duals of C_emax are the lambda of the notes ----
    m.C_emax = pyo.Constraint(m.B, m.S, rule=lambda m, b, s: m.e[b, s] <= m.Emax)
    if emin_frac > 0:   # with no floor, e >= 0 is already the domain
        m.C_emin = pyo.Constraint(
            m.B, m.S, rule=lambda m, b, s: m.e[b, s] >= emin_frac * m.Emax)
    m.C_init = pyo.Constraint(m.B, rule=lambda m, b: m.e[b, 0] == m.einit[b])
    if cyclic:
        m.C_cyclic = pyo.Constraint(m.B, rule=lambda m, b: m.e[b, h] == m.einit[b])

    if internal == "robustLP":
        # One signed variable, two envelopes; see d_robustLP for the reasoning.
        m.pnet = pyo.Var(m.B, m.T)
        m.C_pmax = pyo.Constraint(m.B, m.T,
                                  rule=lambda m, b, t: m.pnet[b, t] <= m.Pmax)
        m.C_pmin = pyo.Constraint(
            m.B, m.T, rule=lambda m, b, t: m.pnet[b, t] >= -m.ratio * m.Pmax)
        m.U = pyo.Var(m.B, m.S, domain=pyo.NonNegativeReals)
        m.C_U0 = pyo.Constraint(m.B, rule=lambda m, b: m.U[b, 0] == m.einit[b])
        m.C_U_c = pyo.Constraint(m.B, m.T, rule=lambda m, b, t: m.U[b, t + 1]
                                 >= m.rho * m.U[b, t] + m.dt * m.eta_c * m.pnet[b, t])
        m.C_U_d = pyo.Constraint(m.B, m.T, rule=lambda m, b, t: m.U[b, t + 1]
                                 >= m.rho * m.U[b, t] + m.dt * m.pnet[b, t] / m.eta_d)
        m.C_U_cap = pyo.Constraint(m.B, m.S,
                                   rule=lambda m, b, s: m.U[b, s] <= m.Emax)
        # e is the pessimistic trajectory here, held above the floor
        m.C_e_c = pyo.Constraint(m.B, m.T, rule=lambda m, b, t: m.e[b, t + 1]
                                 <= m.rho * m.e[b, t] + m.dt * m.eta_c * m.pnet[b, t])
        m.C_e_d = pyo.Constraint(m.B, m.T, rule=lambda m, b, t: m.e[b, t + 1]
                                 <= m.rho * m.e[b, t] + m.dt * m.pnet[b, t] / m.eta_d)
        m.revenue = pyo.Expression(
            m.B, m.T, rule=lambda m, b, t: -m.dt * m.price[b, t] * m.pnet[b, t])
        power_constraints = ("C_pmax", "C_pmin")
    else:
        # uc <= Pmax and ud <= ratio * Pmax are not stated: with uc, ud >= 0
        # they are implied by C_couple (relaxed) and C_plane (composite), and
        # leaving them out takes a third of the rows off a year-long LP.
        m.uc = pyo.Var(m.B, m.T, domain=pyo.NonNegativeReals)
        m.ud = pyo.Var(m.B, m.T, domain=pyo.NonNegativeReals)
        m.C_balance = pyo.Constraint(
            m.B, m.T, rule=lambda m, b, t: m.e[b, t + 1] == m.rho * m.e[b, t]
            + m.dt * (m.eta_c * m.uc[b, t] - m.ud[b, t] / m.eta_d))
        m.revenue = pyo.Expression(
            m.B, m.T,
            rule=lambda m, b, t: m.dt * m.price[b, t] * (m.ud[b, t] - m.uc[b, t]))

        if internal == "composite":
            if not battery.is_symmetric:
                raise ValueError(
                    f"the composite model assumes symmetric element power "
                    f"limits (Assumption 1), so sizing it needs pmin == -pmax; "
                    f"{battery.name} has pmax = {battery.pmax:g} and pmin = "
                    f"{battery.pmin:g}. Use the relaxed or robust model, or a "
                    f"symmetric battery.")
            if n_elements < 2:
                raise ValueError("n_elements must be at least 2")
            # (16e): cap is the nameplate less the largest element.
            m.C_plane = pyo.Constraint(
                m.B, m.T, rule=lambda m, b, t: m.uc[b, t] + m.ud[b, t]
                <= m.Pmax * (1.0 - 1.0 / n_elements))
            # (16f): the buffer is eps~ * Emax, and eps~ is proportional to
            # Pmax/Emax, so the capacity cancels and the band is linear.
            dt_ctrl = dt / max(1, int(m_ctrl))
            buffer_per_mw = dt_ctrl * (battery.eta_c + 1.0 / battery.eta_d)
            m.buffer = pyo.Expression(expr=buffer_per_mw * m.Pmax)
            m.C_band_lo = pyo.Constraint(m.B, m.S,
                                         rule=lambda m, b, s: m.e[b, s] >= m.buffer)
            m.C_band_hi = pyo.Constraint(
                m.B, m.S, rule=lambda m, b, s: m.e[b, s] <= m.Emax - m.buffer)
            # Theorem 1's side condition eps~ < 1/2, also linear
            m.C_eps_half = pyo.Constraint(expr=2.0 * m.buffer <= m.Emax)
            power_constraints = ("C_plane",)
        else:  # relaxLP
            # Valid inequality (2.11) with both ratings scaled by Pmax
            m.C_couple = pyo.Constraint(
                m.B, m.T, rule=lambda m, b, t: m.uc[b, t] + m.ud[b, t] / m.ratio
                <= m.Pmax)
            power_constraints = ("C_couple",)

    m.capex = pyo.Expression(expr=days * (d_energy * m.Emax + d_power * m.Pmax))
    m.gross = pyo.Expression(
        expr=pyo.quicksum(m.revenue[b, t] for b in m.B for t in m.T))
    m.objective = pyo.Objective(expr=m.gross - m.capex, sense=pyo.maximize)

    m._meta = {"days": days, "blocks": n_blocks, "horizon": h,
               "power_constraints": power_constraints,
               "emax_bounds": (emax_lo, emax_hi),
               "pmax_bounds": (pmax_lo, pmax_hi),
               "ratio": ratio, "duration": duration}
    return m


def _fd_by_dispatch(sized: Battery, market: EnergyMarket, internal: str,
                    block_steps: int, n_blocks: int, base: float, days: float,
                    solver: Optional[str], executable: Optional[str],
                    options: dict, frac: float = 0.01) -> dict:
    """Left and right derivatives of DA profit in ``Emax`` and in ``Pmax``.

    Finite differences, each point a backtest of the ``d_*`` model at a
    nudged size over the sizing blocks.  At fixed sizes the sizing LP falls
    apart into exactly these per-block dispatches, so this is the sizing LP's
    own value function -- evaluated block by block, which is far cheaper than
    re-solving one LP that spans the whole year.  The resize follows the
    LP's scaling: ``emin`` and ``einit`` at their fractions of ``Emax``, the
    discharge rating at its ratio to the charge rating.

    The value function is piecewise linear, so the optimum usually sits on a
    kink and the two sides differ; the daily capex has to lie between them,
    which is exactly the notes' rule.  ``base`` is the profit at the sized
    battery.  Returns $ per unit per day: ``*_left`` is the value of the last
    unit installed, ``*_right`` of the next one.
    """
    e0, p0 = sized.emax, sized.p_charge_max
    f_min, f_init = sized.emin / e0, sized.einit / e0
    ratio = sized.p_discharge_max / p0
    quick = {**options, "duals": False}

    def profit(emax: float, pmax: float) -> float:
        try:
            nudged = sized.resize(emax=emax, pmax=pmax, emin=f_min * emax,
                                  einit=f_init * emax, pmin=-ratio * pmax)
            bt = dispatch.backtest(internal, nudged, market, horizon=block_steps,
                                   blocks=n_blocks, solver=solver,
                                   executable=executable, attach=False,
                                   report=False, **quick)
        except (ValueError, RuntimeError):
            return _NAN
        return bt.da_profit if bt.solved_ok else _NAN

    out = {}
    for which, value in (("energy", e0), ("power", p0)):
        step = max(abs(value) * frac, 1e-9)
        for side, signed in (("left", -step), ("right", +step)):
            nudged = profit(e0 + signed, p0) if which == "energy" \
                else profit(e0, p0 + signed)
            out[f"{which}_{side}"] = (nudged - base) / signed / days
    return out


def _at_bound(value: float, lo: float, hi: float, tol: float = 1e-6) -> Optional[str]:
    if hi <= lo * (1 + tol):
        return None          # pinned on purpose, not a binding limit
    if value <= lo * (1 + tol):
        return "lower"
    if value >= hi * (1 - tol):
        return "upper"
    return None


def _size_per_horizon(battery: Battery, market: EnergyMarket,
                      price_blocks: np.ndarray, internal: str, opt,
                      d_energy: float, d_power: float, lp_options: dict,
                      joint: Optional[dict] = None) -> list[dict]:
    """Size every block on its own: one small sizing LP per horizon.

    Same model, costs, bounds and options as the joint LP, but each block
    gets its own ``Emax`` and ``Pmax`` -- the battery that block alone would
    have chosen.  ``joint`` carries the joint answer (sizes, ``capex_per_day``
    and the check run's per-block results, if any) so each row can also say
    how that block fared at the size actually chosen.
    """
    n_blocks, h = price_blocks.shape
    stamps = getattr(market, "timestamps", None)
    ratio = battery.p_discharge_max / battery.p_charge_max
    usable = 1.0 - battery.emin / battery.emax
    joint = joint or {}
    joint_blocks = joint.get("blocks")
    rows = []
    for b in range(n_blocks):
        m = _build_sizing_lp(battery, price_blocks[b:b + 1], internal,
                             d_energy, d_power, **lp_options)
        row = {"block": b, "start_step": b * h,
               "start_time": stamps[b * h] if stamps is not None else None,
               "days": m._meta["days"]}
        try:
            res = dispatch.solve(opt, m)
            ok = dispatch.solution_ok(res, m)
            term = str(res.solver.termination_condition)
        except Exception as exc:
            ok, term = False, str(exc)[:120]
        if ok:
            e, p = float(pyo.value(m.Emax)), float(pyo.value(m.Pmax))
            row.update(
                emax=e, pmax=p, duration=usable * e / (ratio * p),
                emax_at_bound=_at_bound(e, *m._meta["emax_bounds"]),
                pmax_at_bound=_at_bound(p, *m._meta["pmax_bounds"]),
                gross_profit=float(pyo.value(m.gross)),
                capex=float(pyo.value(m.capex)),
                net_value=float(pyo.value(m.objective)))
        else:
            row.update(emax=_NAN, pmax=_NAN, duration=_NAN,
                       emax_at_bound=None, pmax_at_bound=None,
                       gross_profit=_NAN, capex=_NAN, net_value=_NAN)
        row.update(solved_ok=ok, termination=term)
        if joint_blocks is not None:
            blk = joint_blocks[b]
            row.update(joint_da_profit=blk.da_profit,
                       joint_rt_profit=blk.rt_profit,
                       joint_net_value=blk.da_profit
                       - joint["capex_per_day"] * row["days"])
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# Public entry points
# ----------------------------------------------------------------------------

def size_battery(battery: Battery, market, rt=None, *,
                 model: str = DEFAULT_MODEL,
                 cost_per_kwh: float = DEFAULT_ENERGY_COST_PER_KWH,
                 cost_per_kw: float = DEFAULT_POWER_COST_PER_KW,
                 years: float = DEFAULT_YEARS,
                 discount_rate: float = DEFAULT_DISCOUNT_RATE,
                 emax_bounds: Optional[Sequence[float]] = None,
                 pmax_bounds: Optional[Sequence[float]] = None,
                 block_steps: Optional[int] = None,
                 cyclic: bool = True, free_einit: bool = False,
                 n_elements: int = 4, m_ctrl: int = 1,
                 duration: Optional[float] = None,
                 compute_marginals: bool = True,
                 run_dispatch: bool = True,
                 per_horizon: bool = False,
                 per_horizon_csv: Optional[str] = None,
                 solver: Optional[str] = None,
                 executable: Optional[str] = None,
                 report: bool = True) -> SizingResult:
    """Size energy and power together against a market.

    Parameters
    ----------
    battery
        The starting point.  Its efficiencies, timestep, horizon, and its
        ``emin`` and ``einit`` *fractions* are kept; ``emax`` and ``pmax`` are
        what get decided.  The battery itself is not modified -- the resized
        copy comes back as ``result.battery``.
    market, rt
        An :class:`EnergyMarket` on the battery's timestep, or day-ahead and
        real-time series (``size_battery(batt, da, rt)``).  The sizing LP runs
        on the day-ahead prices; the dispatch runs settle at both.

    Keyword-only options
    --------------------
    model
        ``"relaxed"`` (default), ``"robust"`` or ``"composite"``.
    cost_per_kwh, cost_per_kw, years
        Installed energy cost ($/kWh, default 125), power cost ($/kW,
        default 500), and years to recover the whole project's capex
        (default 10).
    discount_rate
        Annual rate at which capex is annualised (0.07 = 7%), through the
        capital recovery factor.  Default 0, the notes' straight-line
        ``C / Y``.
    emax_bounds, pmax_bounds
        ``(low, high)`` in MWh and MW.  Default to a third of the current
        value through three times it.  Pin one to ``(x, x)`` to size the other
        alone.
    block_steps
        Block length for the sizing LP and the dispatch runs, default
        ``battery.h``.
    free_einit
        Let each block choose its own starting energy.
    n_elements, m_ctrl
        The composite model's dials; ignored by the other two.
    duration
        Hours of usable energy at the full discharge rating, held fixed: the
        sized battery comes back at exactly this duration.  Only the scale is
        then left to decide, and profit and capex are both linear in scale,
        so the answer is always a bound -- read it as a verdict on whether a
        battery of this duration clears its capex, not as a nameplate.  Give
        one of ``emax_bounds``/``pmax_bounds`` and the other is derived.
    compute_marginals
        Finite-difference marginals at the answer: four extra backtests at
        nudged sizes, giving the bracket the notes' rule is checked against.
    run_dispatch
        The initial and check backtests; one LP per block each.  Turn this
        and ``compute_marginals`` off inside a sweep.
    per_horizon, per_horizon_csv
        Also size every horizon (block) on its own, one small LP each, and
        keep the rows on ``result.per_horizon``; with a path, also write them
        to that CSV.  This is a diagnostic of how the answer varies day to
        day, not an input to the joint answer.  With both sizes free each
        block's scale runs to a bound like the joint one does, so pin one side
        (or read only the duration column) for numbers worth comparing.
    solver, executable
        LP solver for everything, default ``dispatch.DEFAULT_SOLVER``.
    """
    started = time.perf_counter()
    name, internal = _resolve_model(model)
    solver = dispatch.resolve_solver(solver)
    mkt = _market(battery, market, rt)
    d_energy = daily_capex(cost_per_kwh, years, discount_rate)
    d_power = daily_capex(cost_per_kw, years, discount_rate)

    # Build first, so bad bounds or an unsupported battery fail before any solve
    h = int(block_steps) if block_steps is not None else int(battery.h)
    price_blocks = _blocks(mkt.da, h)
    n_blocks = price_blocks.shape[0]
    lp_options = dict(emax_bounds=emax_bounds, pmax_bounds=pmax_bounds,
                      cyclic=cyclic, free_einit=free_einit,
                      n_elements=n_elements, m_ctrl=m_ctrl, duration=duration)
    m = _build_sizing_lp(battery, price_blocks, internal,
                         d_energy, d_power, **lp_options)
    meta = m._meta
    per_horizon = per_horizon or per_horizon_csv is not None
    options = _dispatch_options(internal, cyclic, free_einit, n_elements, m_ctrl)
    opt = dispatch.get_solver(solver, executable)

    # 1. initial run at the battery as specified
    before = (_marginal_test(battery, mkt, internal, h, n_blocks, d_energy,
                             d_power, solver, executable, options)
              if run_dispatch else None)

    # 2. the sizing LP
    lp_started = time.perf_counter()
    try:
        results = dispatch.solve(opt, m)
        solved_ok = dispatch.solution_ok(results, m)
        termination = str(results.solver.termination_condition)
    except Exception as exc:   # e.g. appsi raises on infeasible
        solved_ok, termination = False, str(exc)[:120]
    lp_seconds = time.perf_counter() - lp_started

    common = dict(
        model=name, solver=solver, termination=termination,
        emax_before=battery.emax, pmax_before=battery.p_charge_max,
        days=meta["days"], blocks=meta["blocks"], horizon=meta["horizon"],
        cost_per_kwh=cost_per_kwh, cost_per_kw=cost_per_kw, years=years,
        discount_rate=discount_rate,
        cost_energy=d_energy, cost_power=d_power,
        emax_bounds=meta["emax_bounds"], pmax_bounds=meta["pmax_bounds"],
        duration_fixed=meta["duration"],
        before=before, market=mkt.name, pyomo_model=m)

    if not solved_ok:
        rows = (_size_per_horizon(battery, mkt, price_blocks, internal, opt,
                                  d_energy, d_power, lp_options)
                if per_horizon else None)
        result = SizingResult(
            solved_ok=False, elapsed_s=time.perf_counter() - started,
            battery=battery, emax=_NAN, pmax=_NAN, gross_profit=_NAN,
            capex=_NAN, net_value=_NAN, per_horizon=rows, **common)
        if per_horizon_csv is not None:
            result.per_horizon_to_csv(per_horizon_csv)
        if report:
            result.report()
        return result

    emax = float(pyo.value(m.Emax))
    pmax = float(pyo.value(m.Pmax))
    gross = float(pyo.value(m.gross))
    capex = float(pyo.value(m.capex))
    net = float(pyo.value(m.objective))
    einit0 = float(pyo.value(m.einit[0]))

    # The returned battery is the LP's: emin and einit at their fractions of
    # Emax, the discharge rating at its ratio to the charge rating.
    sized = battery.resize(emax=emax, pmax=pmax,
                           emin=battery.emin / battery.emax * emax,
                           pmin=-meta["ratio"] * pmax,
                           einit=battery.einit / battery.emax * emax)

    # 3. check run at the sized battery, attached to it
    after = (_marginal_test(sized, mkt, internal, h, n_blocks, d_energy,
                            d_power, solver, executable, options, attach=True)
             if run_dispatch else None)

    marginals = {}
    if compute_marginals:
        base = after.dispatch.da_profit if after is not None else gross
        marginals = _fd_by_dispatch(sized, mkt, internal, h, n_blocks, base,
                                    meta["days"], solver, executable, options)

    extras = {"duration_before": battery.duration, "einit": einit0,
              "lp_solve_s": lp_seconds, "internal_model": internal,
              **marginals}
    if after is not None:
        extras["check_gap"] = after.dispatch.da_profit - gross

    rows = None
    if per_horizon:
        joint = {"capex_per_day": capex / meta["days"],
                 "blocks": after.dispatch.blocks if after is not None else None}
        rows = _size_per_horizon(battery, mkt, price_blocks, internal, opt,
                                 d_energy, d_power, lp_options, joint)

    result = SizingResult(
        solved_ok=True, elapsed_s=time.perf_counter() - started,
        battery=sized, emax=emax, pmax=pmax,
        gross_profit=gross, capex=capex, net_value=net,
        marginal_energy=marginals.get("energy_left", _NAN),
        marginal_power=marginals.get("power_left", _NAN),
        emax_at_bound=_at_bound(emax, *meta["emax_bounds"]),
        pmax_at_bound=_at_bound(pmax, *meta["pmax_bounds"]),
        after=after, per_horizon=rows, extras=extras, **common)
    if per_horizon_csv is not None:
        result.per_horizon_to_csv(per_horizon_csv)

    if report:
        result.report()
    return result


def compare_models(battery: Battery, market, rt=None, *,
                   models: Sequence[str] = tuple(MODELS),
                   report: bool = True, **kwargs) -> list[SizingResult]:
    """Size the same battery under each linear model and show the spread.

    Takes the same arguments as :func:`size_battery` (costs, years, bounds
    and so on go through ``kwargs``).  The relaxation overstates profit and so
    oversizes; the robust and composite models are conservative in different
    ways.  The range between them is the honest answer.
    """
    results = []
    for name in models:
        try:
            results.append(size_battery(battery, market, rt, model=name,
                                        report=report, **kwargs))
        except (ValueError, dispatch.SolverUnavailable) as exc:
            print(f"sizing ({name}) | skipped: {str(exc)[:90]}")
    if report and len(results) > 1:
        print(f"\n{'model':<10} {'MW':>9} {'MWh':>10} {'hours':>7} {'net $/day':>12}")
        print("-" * 51)
        for r in results:
            if r.solved_ok:
                print(f"{r.model:<10} {r.pmax:>9,.1f} {r.emax:>10,.1f} "
                      f"{r.duration:>7.2f} {r.net_value / r.days:>12,.2f}")
            else:
                print(f"{r.model:<10} {'failed: ' + r.termination:>41}")
    return results