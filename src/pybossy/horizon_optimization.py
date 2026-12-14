"""
horizon_optimization.py -- choose the dispatch horizon for PyBOSSy.

The package dispatches in consecutive horizons of ``battery.h`` steps, each
starting at ``battery.einit`` and returning to it (``cyclic=True``).  This
module asks which horizon length, inside the window an operator can actually
see, earns the most real-time profit over a market's price history::

    from pybossy.horizon_optimization import optimize_horizon

    search = optimize_horizon(battery, market)                  # 24, 25, ..., 36 h
    search = optimize_horizon(battery, market, min_hours=24, max_hours=48,
                              step_hours=0.5, solver="appsi_highs")
    search.best_hours        # the winner
    search.best_battery      # battery.set_horizon(...) at the winner
    search.to_frame()        # one row per horizon tested

A full sweep is one backtest per candidate, minutes each at 5-minute
resolution, so ``cache_dir=`` keeps every finished horizon on disk and a
rerun picks up where it stopped.

How a horizon is scored
-----------------------
Each candidate is a full :func:`dispatch.backtest` of the chosen model
(``relaxLP`` by default), so the plan is made on day-ahead prices only -- no
foresight of real-time prices -- and the result is settled at real-time
prices.  Horizons are ranked on that real-time profit alone.

Every candidate covers the *whole* market.  ``backtest`` walks whole blocks
and drops any remainder, so the leftover steps are dispatched here as one
final, shorter horizon (still cyclic), and every candidate is scored on
exactly the same prices.

Flat delivery of the day-ahead plan
-----------------------------------
Day-ahead prices are hourly, but the battery may plan on a finer grid
(5-minute steps).  Inside an hour every step has the same day-ahead price, so
the LP has many equally optimal ways to place the hour's energy, and which one
the solver returns depends on the solver and the formulation.  Real-time
prices move inside the hour, so those tied plans settle differently: on the
2025 Arkansas hub data the same 24-hour relaxLP backtest settled anywhere from
$233k to $239k depending only on solver options, a spread as large as the
horizon effect being measured.

With ``flat_delivery=True`` (the default) each interval of constant day-ahead
price within a horizon is delivered at its average power, which is how a
day-ahead award is actually scheduled.  That schedule earns the same
day-ahead profit, stays within the power, coupling and energy limits (all
convex, so averaging preserves them), and still ends every horizon at
``einit``; its real-time profit no longer depends on the solver.
``flat_delivery=False`` scores the schedule exactly as the solver returned it.

Choosing the starting energy too
--------------------------------
Every horizon starts at ``battery.einit`` and, being cyclic, returns to it, so
``einit`` is the level the battery is held to at every re-plan -- and what that
costs depends on how long the horizon is.  The two are operating choices of
the same kind, judged the same way, so :func:`optimize_horizon_einit` searches
them together::

    from pybossy.horizon_optimization import optimize_horizon_einit

    search = optimize_horizon_einit(battery, market)               # grid
    search = optimize_horizon_einit(battery, market, method="alternate")
    search.best_hours, search.best_soc, search.best_einit
    search.best_battery      # horizon and einit set, ready for size_battery
    search.table()           # RT profit, horizons x starting SOC

Candidates are states of charge on the usable window (``soc_fractions``,
default 10, 30, 50, 70 and 90 %, plus the battery's own).  ``method="grid"``
backtests every pair and is the default.  ``method="alternate"`` sweeps the
horizons at the current SOC, then the SOCs at the best horizon, and repeats
until neither changes -- far fewer backtests, but it can stop at a pair that
no single change improves while a different horizon *and* SOC together do
better.  On six July 2025 days at the Arkansas hub it settled on 30 h at 50 %
while the grid found 24 h at 10 %, 4 % more profitable: the two interact
strongly, which is the reason to search them together.  Use it for a quick
look, and the grid for the answer.  Each cell is the same real-time-scored
backtest :func:`optimize_horizon` runs, cached the same way.

To keep the horizon and choose only the starting energy, use
:func:`optimize_einit`, which holds the horizon at ``battery.h`` (one day for
a default battery) and tries a finer SOC grid::

    from pybossy.horizon_optimization import optimize_einit

    search = optimize_einit(battery, market)          # 10, 20, ..., 90 % at battery.h
    search.best_soc, search.best_einit, search.best_battery

Sizing (``epSizing``) holds ``einit`` at a fixed fraction of capacity and uses
the battery's horizon as its block length, so the natural order is: size at
the defaults, choose horizon and einit here, then size again with the battery
this returns.  One extra pass normally settles it.
"""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Optional

import numpy as np

if __package__:
    try:                                   # pybossy/horizon_optimization.py
        from .Dispatch import dispatch
    except ImportError:                    # pybossy/Dispatch/horizon_optimization.py
        from . import dispatch
else:  # pragma: no cover - a flat folder of scripts
    import dispatch

HOURS_PER_DAY = 24.0

#: Horizons whose real-time profits differ by less than this fraction are
#: tied, and the shorter one wins (it needs less of the forecast).
TIE_TOLERANCE = 1e-6


# ----------------------------------------------------------------------
# settlement
# ----------------------------------------------------------------------
def delivery_segments(da: np.ndarray, block_steps: int) -> np.ndarray:
    """Segment id per step: runs of constant day-ahead price within a block.

    A new segment starts wherever the day-ahead price changes or a new
    horizon begins, so no segment straddles a horizon boundary.
    """
    da = np.asarray(da, dtype=float)
    steps = np.arange(1, len(da))
    starts = (da[1:] != da[:-1]) | (steps % int(block_steps) == 0)
    return np.concatenate([[0], np.cumsum(starts)])


def flatten_schedule(p_net: np.ndarray, da: np.ndarray,
                     block_steps: int) -> np.ndarray:
    """``p_net`` with each constant-day-ahead-price segment set to its mean."""
    p = np.asarray(p_net, dtype=float)
    seg = delivery_segments(da, block_steps)
    return (np.bincount(seg, weights=p) / np.bincount(seg))[seg]


def settle(p_net: np.ndarray, prices: np.ndarray, dt: float) -> float:
    """Profit of a signed schedule (``p > 0`` charges) at ``prices``, $."""
    return float(-dt * np.dot(np.asarray(prices, dtype=float), p_net))


# ----------------------------------------------------------------------
# one horizon over the whole market
# ----------------------------------------------------------------------
@dataclass
class HorizonRun:
    """A whole-market dispatch at one horizon length."""

    horizon_steps: int
    horizon_hours: float
    n_blocks: int
    tail_steps: int
    rt_profit: float             # what the search ranks on
    rt_profit_raw: float         # the solver's own schedule, unaveraged
    days: float
    simultaneous: int
    n_failed: int
    elapsed_s: float
    einit: float = float("nan")      # MWh the horizons start and end at
    soc_init: float = float("nan")   # the same, as a fraction of the usable window
    error: str = ""                  # why the run could not be made, if it could not
    backtest: Any = field(default=None, repr=False)   # dispatch.BacktestResult
    tail: Any = field(default=None, repr=False)       # DispatchResult or None

    @property
    def ok(self) -> bool:
        return self.n_failed == 0 and np.isfinite(self.rt_profit)

    @property
    def p_net(self) -> np.ndarray:
        """Signed power over the whole market as the solver returned it, MW."""
        parts = [] if self.backtest is None else [self.backtest.p_net]
        if self.tail is not None:
            parts.append(self.tail.p_net)
        return np.concatenate(parts)

    def as_row(self) -> dict:
        return {
            "horizon_hours": self.horizon_hours,
            "horizon_steps": self.horizon_steps,
            "n_blocks": self.n_blocks,
            "tail_steps": self.tail_steps,
            "rt_profit": self.rt_profit,
            "rt_profit_per_day": self.rt_profit / self.days,
            "rt_profit_raw": self.rt_profit_raw,
            "days": self.days,
            "simultaneous": self.simultaneous,
            "n_failed": self.n_failed,
            "elapsed_s": self.elapsed_s,
            "einit": self.einit,
            "soc_init": self.soc_init,
            "error": self.error,
        }


    @classmethod
    def from_row(cls, row: dict) -> "HorizonRun":
        """Rebuild from :meth:`as_row` (a cached run; no schedule attached).

        Rows cached before ``einit`` was recorded still load; the missing
        fields keep their defaults.
        """
        names = {f.name for f in dataclass_fields(cls)} - {"backtest", "tail"}
        return cls(**{k: row[k] for k in names if k in row})


def _run_options(module, options: dict) -> dict:
    """Options for the model's ``run``: no duals unless asked (not used here)."""
    opts = dict(options)
    if "duals" not in opts and dispatch._accepts(module.run, "duals"):
        opts["duals"] = False
    for flag in ("attach", "report", "start", "horizon", "keep_model"):
        opts.pop(flag, None)
    return opts


def dispatch_horizon(battery: Any, market: Any, horizon_steps: Optional[int] = None,
                     model: str = "relaxLP", flat_delivery: bool = True,
                     **options: Any) -> HorizonRun:
    """Dispatch the whole market in consecutive horizons of ``horizon_steps``.

    Whole blocks go through :func:`dispatch.backtest`; any remainder is one
    shorter horizon from the model's ``run``.  ``options`` (``solver``,
    ``couple_power``...) go to both.  The result is settled at real-time
    prices, with flat delivery of each day-ahead interval unless
    ``flat_delivery=False``.
    """
    module = dispatch.model_module(model)
    mkt = dispatch.as_market(battery, market)
    h = int(battery.h if horizon_steps is None else horizon_steps)
    if h < 1:
        raise ValueError(f"horizon must be at least one step, got {h}")
    if not options.get("cyclic", True):
        raise ValueError("horizon optimization assumes cyclic horizons; "
                         "drop cyclic=False")
    if options.get("free_einit", False):
        raise ValueError("horizon optimization holds einit fixed; "
                         "drop free_einit=True")
    opts = _run_options(module, options)

    started = time.perf_counter()
    whole, tail_steps = divmod(len(mkt), h)
    bt, tail = None, None
    blocks = n_failed = simul = 0
    if whole:
        bt = dispatch.backtest(module, battery, mkt, horizon=h, attach=False,
                               report=False, **opts)
        blocks, n_failed, simul = bt.n_blocks, bt.n_failed, bt.simultaneous
    if tail_steps:
        keep = ({"keep_model": False}
                if dispatch._accepts(module.run, "keep_model") else {})
        tail = module.run(battery, mkt, None, tail_steps, start=whole * h,
                          attach=False, report=False, **keep, **opts)
        blocks += 1
        n_failed += int(not tail.solved_ok)
        simul += tail.simultaneous
    elapsed = time.perf_counter() - started

    run = HorizonRun(
        horizon_steps=h, horizon_hours=h * mkt.dt, n_blocks=blocks,
        tail_steps=tail_steps, rt_profit=float("nan"),
        rt_profit_raw=float("nan"), days=len(mkt) * mkt.dt / HOURS_PER_DAY,
        simultaneous=simul, n_failed=n_failed, elapsed_s=elapsed,
        einit=float(battery.einit), soc_init=float(battery.soc_init),
        backtest=bt, tail=tail)
    p = run.p_net
    if np.isfinite(p).all():
        run.rt_profit_raw = settle(p, mkt.rt, mkt.dt)
        run.rt_profit = (settle(flatten_schedule(p, mkt.da, h), mkt.rt, mkt.dt)
                         if flat_delivery else run.rt_profit_raw)
    return run


def _cache_key(battery: Any, mkt: Any, model: str, flat_delivery: bool,
               options: dict, steps: int) -> str:
    """Everything that decides a run's result, hashed.

    The battery's specs (less its name and horizon), the prices themselves,
    the model, the settlement rule, the solver options and the horizon.
    """
    specs = {k: v for k, v in battery.to_dict().items() if k not in ("name", "h")}
    digest = hashlib.sha1()
    for part in (np.asarray(mkt.da, dtype=float), np.asarray(mkt.rt, dtype=float)):
        digest.update(np.ascontiguousarray(part).tobytes())
    digest.update(json.dumps(
        {"battery": specs, "dt": float(mkt.dt), "model": model,
         "flat": bool(flat_delivery), "options": options, "steps": int(steps)},
        sort_keys=True, default=str).encode())
    return digest.hexdigest()[:20]


def _cached_run(battery: Any, mkt: Any, steps: int, model: str,
                flat_delivery: bool, cache_dir: Optional[str],
                options: dict) -> tuple[HorizonRun, bool]:
    """``dispatch_horizon``, read from or written to ``cache_dir`` if given."""
    path = None
    if cache_dir is not None:
        key = _cache_key(battery, mkt, dispatch.model_module(model).NAME,
                         flat_delivery, options, steps)
        path = Path(cache_dir) / f"horizon_{key}.json"
        if path.exists():
            return HorizonRun.from_row(json.loads(path.read_text())), True
    run = dispatch_horizon(battery, mkt, steps, model=model,
                           flat_delivery=flat_delivery, **options)
    if path is not None and run.ok:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(run.as_row()))
    return run, False


def pick_best(runs: list) -> HorizonRun:
    """Highest RT profit among runs with no failed blocks; ties to the shorter."""
    good = [r for r in runs if r.ok]
    if not good:
        raise RuntimeError("every horizon had failed blocks; check the solver "
                           "(dispatch.available_solvers()) and the prices")
    top = max(r.rt_profit for r in good)
    scale = max(abs(top), 1.0)
    return min((r for r in good if top - r.rt_profit <= TIE_TOLERANCE * scale),
               key=lambda r: r.horizon_steps)


# ----------------------------------------------------------------------
# the search
# ----------------------------------------------------------------------
@dataclass
class HorizonSearch:
    """Every horizon tested, and the one with the highest real-time profit."""

    battery: Any = field(repr=False)
    market_name: str
    model: str
    flat_delivery: bool
    runs: list = field(repr=False)
    best: HorizonRun = field(repr=False)
    baseline: Optional[HorizonRun] = field(repr=False)

    @property
    def best_hours(self) -> float:
        return self.best.horizon_hours

    @property
    def best_steps(self) -> int:
        return self.best.horizon_steps

    @property
    def best_profit(self) -> float:
        return self.best.rt_profit

    @property
    def best_battery(self) -> Any:
        """The input battery with its horizon set to the winner."""
        return self.battery.set_horizon(steps=self.best_steps)

    @property
    def gain_vs_baseline(self) -> float:
        """RT profit of the best horizon minus the baseline's, $."""
        if self.baseline is None:
            return float("nan")
        return self.best_profit - self.baseline.rt_profit

    def run_at(self, hours: float) -> HorizonRun:
        """The run for a tested horizon, by its length in hours."""
        for run in self.runs:
            if abs(run.horizon_hours - hours) < 1e-9:
                return run
        raise KeyError(f"{hours:g} h was not tested")

    def rows(self) -> list[dict]:
        base = None if self.baseline is None else self.baseline.rt_profit
        out = []
        for run in self.runs:
            row = run.as_row()
            if base:
                row["gain_vs_baseline"] = run.rt_profit - base
                row["gain_vs_baseline_pct"] = 100 * (run.rt_profit / base - 1)
            row["best"] = run is self.best
            out.append(row)
        return out

    def to_frame(self):
        import pandas as pd
        return pd.DataFrame(self.rows()).set_index("horizon_hours")

    def summary(self) -> str:
        base_h = None if self.baseline is None else self.baseline.horizon_hours
        lines = [
            f"Horizon search: {self.battery.name} on {self.market_name}",
            f"  {self.model}, planned on DA, ranked on RT profit"
            + (" (flat delivery)" if self.flat_delivery else " (raw schedule)")
            + f", every horizon ends at einit ({self.battery.einit:g} MWh)",
            f"  {'hours':>6} {'blocks':>7} {'RT profit':>14} "
            + (f"{'vs ' + format(base_h, 'g') + ' h':>12}" if base_h else ""),
        ]
        for row in self.rows():
            gain = row.get("gain_vs_baseline")
            gain_txt = "" if gain is None else f"{gain:>+12,.0f}"
            flag = "  <- best" if row["best"] else ""
            if row["n_failed"]:
                flag += f"  ({row['n_failed']} blocks failed)"
            lines.append(f"  {row['horizon_hours']:>6g} {row['n_blocks']:>7d} "
                         f"{row['rt_profit']:>14,.0f} {gain_txt}{flag}")
        lines.append(f"  best horizon: {self.best_hours:g} h "
                     f"({self.best_steps} steps), RT profit "
                     f"${self.best_profit:,.0f}")
        if self.baseline is not None:
            pct = 100 * self.gain_vs_baseline / self.baseline.rt_profit
            lines.append(f"  vs {base_h:g} h: {self.gain_vs_baseline:+,.0f} "
                         f"({pct:+.2f}%)")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def horizon_grid(dt: float, min_hours: float = 24.0, max_hours: float = 36.0,
                 step_hours: float = 1.0) -> list[int]:
    """Candidate horizons in steps, ``min_hours`` to ``max_hours`` inclusive.

    Raises when a candidate is not a whole number of timesteps -- a 0.5 h
    grid on hourly data, say -- rather than rounding two candidates onto the
    same horizon and testing it twice.
    """
    if step_hours <= 0:
        raise ValueError(f"step_hours must be positive, got {step_hours}")
    if min_hours <= 0:
        raise ValueError(f"min_hours must be positive, got {min_hours}")
    if max_hours < min_hours:
        raise ValueError(f"max_hours ({max_hours}) is below min_hours ({min_hours})")
    count = int(np.floor((max_hours - min_hours) / step_hours + 1e-9)) + 1
    hours = min_hours + step_hours * np.arange(count)
    steps = hours / dt
    off = np.abs(steps - np.round(steps)) > 1e-6
    if off.any():
        raise ValueError(
            f"horizons {', '.join(f'{h:g} h' for h in hours[off])} are not a "
            f"whole number of {dt * 60:g}-minute steps. Use min_hours, "
            f"max_hours and step_hours that are multiples of {dt:g} h.")
    return [int(round(s)) for s in steps]


def optimize_horizon(battery: Any, market: Any, min_hours: float = 24.0,
                     max_hours: float = 36.0, step_hours: float = 1.0, *,
                     model: str = "relaxLP", flat_delivery: bool = True,
                     baseline_hours: Optional[float] = 24.0,
                     cache_dir: Optional[str] = None,
                     verbose: bool = True, **options: Any) -> HorizonSearch:
    """Find the horizon between ``min_hours`` and ``max_hours`` with the most RT profit.

    Parameters
    ----------
    battery, market :
        A :class:`Battery` and an :class:`EnergyMarket` (or anything
        :func:`dispatch.as_market` accepts) on the same timestep.  The
        battery's own ``h`` is ignored; every candidate is tested.
    min_hours, max_hours, step_hours :
        The grid, inclusive at both ends: 24, 25, ..., 36 h by default.
        Each candidate must be a whole number of timesteps.
    model :
        Dispatch model, any name :func:`dispatch.model_module` accepts.
        Defaults to the relaxed LP.  Plans are made on day-ahead prices.
    flat_delivery :
        Settle each day-ahead interval at its average power (default), which
        makes the real-time profit independent of the solver.  See the module
        docstring.
    baseline_hours :
        Horizon the gains are reported against (24 h by default).  Run
        separately if it is not on the grid; ``None`` skips it.
    cache_dir :
        Folder for finished runs, keyed on everything that decides them
        (battery specs, prices, model, options, horizon).  A rerun reuses
        them, so an interrupted sweep resumes.  Cached runs carry profits
        but not schedules (``run.backtest`` is ``None``).
    verbose :
        Print each horizon as it finishes, then the summary.
    **options :
        Passed to the model's ``run`` for every block, e.g.
        ``solver="appsi_highs"``.  ``duals`` defaults to off here, since the
        search does not read them.

    Returns
    -------
    HorizonSearch
        ``.best_hours``, ``.best_battery``, ``.to_frame()``, ``.summary()``.
        Ties within ``TIE_TOLERANCE`` go to the shorter horizon; horizons
        with failed blocks are reported but never chosen.
    """
    mkt = dispatch.as_market(battery, market)
    grid = horizon_grid(battery.dt, min_hours, max_hours, step_hours)
    if grid[-1] > len(mkt):
        warnings.warn(
            f"{mkt.name} has {len(mkt)} steps, fewer than the longest horizon "
            f"tested ({grid[-1]}); those horizons are one partial block.",
            stacklevel=2)

    if verbose:
        print(f"Testing {len(grid)} horizons ({grid[0] * battery.dt:g} to "
              f"{grid[-1] * battery.dt:g} h, every {step_hours:g} h) on "
              f"{mkt.name}, {len(mkt):,} steps")
    runs = []
    for steps in grid:
        run, cached = _cached_run(battery, mkt, steps, model, flat_delivery,
                                  cache_dir, options)
        runs.append(run)
        if verbose:
            note = f"  {run.n_failed} blocks FAILED" if run.n_failed else ""
            when = "cached" if cached else f"{run.elapsed_s:.1f} s"
            print(f"  {run.horizon_hours:>6g} h: RT ${run.rt_profit:>12,.0f}"
                  f"  ({when}){note}")

    best = pick_best(runs)
    failed = sum(not r.ok for r in runs)
    if failed:
        warnings.warn(f"{failed} horizon(s) had failed blocks and were left "
                      f"out of the choice", stacklevel=2)

    baseline = None
    if baseline_hours is not None:
        base_steps = battery.steps_in(baseline_hours)
        baseline = next((r for r in runs if r.horizon_steps == base_steps), None)
        if baseline is None:
            baseline, _ = _cached_run(battery, mkt, base_steps, model,
                                      flat_delivery, cache_dir, options)

    search = HorizonSearch(
        battery=battery, market_name=str(getattr(mkt, "name", "market")),
        model=dispatch.model_module(model).NAME, flat_delivery=flat_delivery,
        runs=runs, best=best, baseline=baseline)
    if verbose:
        print(search.summary())
    return search


# ----------------------------------------------------------------------
# horizon and starting energy together
# ----------------------------------------------------------------------
#: Default starting states of charge tried, as fractions of the usable window.
DEFAULT_SOC_FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)

#: Starting SOCs closer than this are the same candidate.
_SOC_TOL = 1e-9


def soc_grid(fractions, include: Optional[float] = None) -> list[float]:
    """Sorted, de-duplicated starting SOCs in [0, 1], plus ``include`` if given."""
    values = [float(f) for f in fractions]
    if include is not None:
        values.append(float(include))
    if not values:
        raise ValueError("give at least one starting state of charge")
    bad = [v for v in values if not 0.0 <= v <= 1.0]
    if bad:
        raise ValueError(
            f"starting states of charge are fractions of the usable window and "
            f"must be in [0, 1]; got {', '.join(f'{v:g}' for v in bad)}")
    out = []
    for v in sorted(values):
        if not out or v - out[-1] > _SOC_TOL:
            out.append(v)
    return out


def _failed_run(battery: Any, mkt: Any, steps: int, message: str) -> HorizonRun:
    """A cell the model refused to run, e.g. composite with einit off its band."""
    days = len(mkt) * mkt.dt / HOURS_PER_DAY
    blocks = -(-len(mkt) // int(steps))
    nan = float("nan")
    return HorizonRun(
        horizon_steps=int(steps), horizon_hours=int(steps) * mkt.dt,
        n_blocks=blocks, tail_steps=len(mkt) % int(steps), rt_profit=nan,
        rt_profit_raw=nan, days=days, simultaneous=0, n_failed=blocks,
        elapsed_s=0.0, einit=float(battery.einit),
        soc_init=float(battery.soc_init), error=message[:200])


def pick_best_joint(runs: list, prefer_soc: float) -> HorizonRun:
    """Highest RT profit; ties to the shorter horizon, then the SOC nearest ``prefer_soc``."""
    good = [r for r in runs if r.ok]
    if not good:
        first = next((r.error for r in runs if r.error), "")
        raise RuntimeError(
            "no horizon/einit pair ran without failed blocks"
            + (f"; e.g. {first}" if first else "; check the solver "
               "(dispatch.available_solvers()) and the prices"))
    top = max(r.rt_profit for r in good)
    scale = max(abs(top), 1.0)
    tied = [r for r in good if top - r.rt_profit <= TIE_TOLERANCE * scale]
    return min(tied, key=lambda r: (r.horizon_steps, abs(r.soc_init - prefer_soc)))


@dataclass
class HorizonEinitSearch:
    """Every (horizon, starting SOC) tested, and the pair with the most RT profit."""

    battery: Any = field(repr=False)
    market_name: str
    model: str
    flat_delivery: bool
    method: str
    runs: list = field(repr=False)
    best: HorizonRun = field(repr=False)
    baseline: Optional[HorizonRun] = field(repr=False)
    rounds: list = field(default_factory=list, repr=False)  # alternate: (hours, soc) per round
    converged: Optional[bool] = None                          # alternate only

    @property
    def best_hours(self) -> float:
        return self.best.horizon_hours

    @property
    def best_steps(self) -> int:
        return self.best.horizon_steps

    @property
    def best_soc(self) -> float:
        """Best starting state of charge, as a fraction of the usable window."""
        return self.best.soc_init

    @property
    def best_einit(self) -> float:
        """Best starting energy, MWh."""
        return self.best.einit

    @property
    def best_profit(self) -> float:
        return self.best.rt_profit

    @property
    def best_battery(self) -> Any:
        """The input battery with the winning horizon and starting energy."""
        return (self.battery.set_horizon(steps=self.best_steps)
                .resize(einit=self.best_einit))

    @property
    def gain_vs_baseline(self) -> float:
        """RT profit of the best pair minus the baseline's, $."""
        if self.baseline is None or not self.baseline.ok:
            return float("nan")
        return self.best_profit - self.baseline.rt_profit

    @property
    def n_evaluated(self) -> int:
        return len(self.runs)

    def run_at(self, hours: float, soc: float) -> HorizonRun:
        """The run for a tested pair, by horizon in hours and starting SOC."""
        for run in self.runs:
            if (abs(run.horizon_hours - hours) < 1e-9
                    and abs(run.soc_init - soc) < 1e-6):
                return run
        raise KeyError(f"{hours:g} h at SOC {soc:g} was not tested")

    def rows(self) -> list[dict]:
        base = (self.baseline.rt_profit
                if self.baseline is not None and self.baseline.ok else None)
        out = []
        for run in sorted(self.runs, key=lambda r: (r.horizon_steps, r.soc_init)):
            row = run.as_row()
            if base:
                row["gain_vs_baseline"] = run.rt_profit - base
                row["gain_vs_baseline_pct"] = 100 * (run.rt_profit / base - 1)
            row["best"] = run is self.best
            out.append(row)
        return out

    def to_frame(self):
        """One row per pair tested."""
        import pandas as pd
        return pd.DataFrame(self.rows()).set_index(["horizon_hours", "soc_init"])

    def table(self):
        """RT profit as a DataFrame, horizons (hours) down, starting SOC across.

        Pairs the alternating search never visited are NaN.
        """
        import pandas as pd
        frame = pd.DataFrame([{"horizon_hours": r.horizon_hours,
                               "soc_init": round(r.soc_init, 6),
                               "rt_profit": r.rt_profit} for r in self.runs])
        return frame.pivot(index="horizon_hours", columns="soc_init",
                           values="rt_profit").sort_index()

    def summary(self) -> str:
        socs = sorted({round(r.soc_init, 6) for r in self.runs})
        hours = sorted({r.horizon_hours for r in self.runs})
        cell = {(r.horizon_hours, round(r.soc_init, 6)): r for r in self.runs}
        how = ("every pair" if self.method == "grid" else
               f"alternating, {len(self.rounds)} round(s), "
               f"{'converged' if self.converged else 'stopped at max_rounds'}")
        lines = [
            f"Horizon and einit search: {self.battery.name} on {self.market_name}",
            f"  {self.model}, planned on DA, ranked on RT profit"
            + (" (flat delivery)" if self.flat_delivery else " (raw schedule)")
            + f"; {how}; {self.n_evaluated} backtests",
            "  RT profit, $k (* best, . not tested, x failed)",
            "  " + f"{'hours':>6} " + "".join(f"{f'SOC {100 * s:g}%':>11}" for s in socs),
        ]
        for h in hours:
            parts = []
            for s in socs:
                r = cell.get((h, s))
                if r is None:
                    parts.append(f"{'.':>11}")
                elif not r.ok:
                    parts.append(f"{'x':>11}")
                else:
                    mark = "*" if r is self.best else " "
                    parts.append(f"{r.rt_profit / 1e3:>10,.1f}{mark}")
            lines.append(f"  {h:>6g} " + "".join(parts))
        lines.append(f"  best: {self.best_hours:g} h starting at SOC "
                     f"{100 * self.best_soc:g}% ({self.best_einit:g} MWh), "
                     f"RT profit ${self.best_profit:,.0f}")
        if self.baseline is not None and self.baseline.ok:
            pct = 100 * self.gain_vs_baseline / self.baseline.rt_profit
            lines.append(f"  vs {self.baseline.horizon_hours:g} h at SOC "
                         f"{100 * self.baseline.soc_init:g}%: "
                         f"{self.gain_vs_baseline:+,.0f} ({pct:+.2f}%)")
        failed = [r for r in self.runs if r.error]
        if failed:
            lines.append(f"  {len(failed)} pair(s) could not run, e.g. "
                         f"{failed[0].horizon_hours:g} h at SOC "
                         f"{100 * failed[0].soc_init:g}%: {failed[0].error[:90]}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def optimize_horizon_einit(battery: Any, market: Any, min_hours: float = 24.0,
                           max_hours: float = 36.0, step_hours: float = 1.0, *,
                           soc_fractions=DEFAULT_SOC_FRACTIONS,
                           method: str = "grid", max_rounds: int = 4,
                           model: str = "relaxLP", flat_delivery: bool = True,
                           baseline_hours: Optional[float] = 24.0,
                           cache_dir: Optional[str] = None,
                           verbose: bool = True,
                           **options: Any) -> HorizonEinitSearch:
    """Find the horizon and starting energy with the most RT profit, together.

    Parameters
    ----------
    battery, market, min_hours, max_hours, step_hours, model, flat_delivery,
    cache_dir, **options :
        As in :func:`optimize_horizon`.  The battery's own ``h`` and
        ``einit`` are starting points, not constraints.
    soc_fractions :
        Starting states of charge to try, as fractions of the usable window
        (0 = ``emin``, 1 = ``emax``).  The battery's own ``soc_init`` is
        always added.  Each becomes ``battery.resize(einit=...)``; the
        horizon starts and, being cyclic, ends there.
    method :
        ``"grid"`` (default) backtests every (horizon, SOC) pair.
        ``"alternate"`` sweeps the horizons at the battery's own SOC, then
        the SOCs at the best horizon, and repeats until the pair stops
        changing or ``max_rounds`` is reached.  It needs far fewer backtests
        but can stop short of the grid's answer (see the module docstring).
        The answer is the best pair among all those backtested either way.
    baseline_hours :
        The gains are reported against this horizon at the battery's own
        SOC (24 h by default); ``None`` skips it.

    A pair the model refuses to run -- composite with an ``einit`` outside
    its (16f) band, say -- is recorded as failed and never chosen.  Ties go
    to the shorter horizon, then to the SOC nearest the battery's own.

    Returns
    -------
    HorizonEinitSearch
        ``.best_hours``, ``.best_soc``, ``.best_einit``, ``.best_battery``,
        ``.table()``, ``.to_frame()``, ``.summary()``.
    """
    if method not in ("grid", "alternate"):
        raise ValueError(f"method must be 'grid' or 'alternate', got {method!r}")
    if int(max_rounds) < 1:
        raise ValueError(f"max_rounds must be at least 1, got {max_rounds}")
    if options.get("free_einit", False):
        raise ValueError("this search chooses einit itself; drop free_einit=True")
    mkt = dispatch.as_market(battery, market)
    grid = horizon_grid(battery.dt, min_hours, max_hours, step_hours)
    start_soc = float(battery.soc_init)
    socs = soc_grid(soc_fractions, include=start_soc)
    if grid[-1] > len(mkt):
        warnings.warn(
            f"{mkt.name} has {len(mkt)} steps, fewer than the longest horizon "
            f"tested ({grid[-1]}); those horizons are one partial block.",
            stacklevel=2)

    memo: dict = {}

    def evaluate(steps: int, soc: float) -> HorizonRun:
        key = (int(steps), round(soc, 9))
        if key in memo:
            return memo[key]
        trial = battery.resize(einit=battery.energy(soc))
        try:
            run, cached = _cached_run(trial, mkt, steps, model, flat_delivery,
                                      cache_dir, options)
        except ValueError as exc:      # the model refused this einit or horizon
            run, cached = _failed_run(trial, mkt, steps, str(exc)), False
        memo[key] = run
        if verbose:
            if run.error:
                note = f"could not run: {run.error[:70]}"
            else:
                note = (f"RT ${run.rt_profit:>12,.0f}  "
                        f"({'cached' if cached else f'{run.elapsed_s:.1f} s'})"
                        + (f"  {run.n_failed} blocks FAILED" if run.n_failed else ""))
            print(f"  {steps * mkt.dt:>6g} h, SOC {100 * soc:>5.1f}%: {note}")
        return run

    if verbose:
        print(f"Searching {len(grid)} horizons ({grid[0] * mkt.dt:g} to "
              f"{grid[-1] * mkt.dt:g} h) x {len(socs)} starting SOCs on "
              f"{mkt.name}, {len(mkt):,} steps, method={method}")

    rounds, converged = [], None
    if method == "grid":
        for steps in grid:
            for soc in socs:
                evaluate(steps, soc)
    else:
        converged = False
        current = (None, start_soc)
        for _ in range(int(max_rounds)):
            h_best = pick_best_joint([evaluate(st, current[1]) for st in grid],
                                     start_soc).horizon_steps
            soc_best = pick_best_joint([evaluate(h_best, so) for so in socs],
                                       start_soc).soc_init
            pair = (h_best, round(soc_best, 9))
            rounds.append((h_best * mkt.dt, soc_best))
            if pair == (current[0], round(current[1], 9)):
                converged = True
                break
            current = (h_best, soc_best)

    runs = list(memo.values())
    best = pick_best_joint(runs, start_soc)
    failed = sum(not r.ok for r in runs)
    if failed:
        warnings.warn(f"{failed} horizon/einit pair(s) failed and were left "
                      f"out of the choice", stacklevel=2)

    baseline = None
    if baseline_hours is not None:
        baseline = evaluate(battery.steps_in(baseline_hours), start_soc)
        runs = list(memo.values())

    search = HorizonEinitSearch(
        battery=battery, market_name=str(getattr(mkt, "name", "market")),
        model=dispatch.model_module(model).NAME, flat_delivery=flat_delivery,
        method=method, runs=runs, best=best, baseline=baseline,
        rounds=rounds, converged=converged)
    if verbose:
        print(search.summary())
    return search


#: Default starting SOCs for :func:`optimize_einit`; finer, since there is
#: only one horizon to try.
DEFAULT_EINIT_SOC_FRACTIONS = tuple(round(0.1 * k, 1) for k in range(1, 10))


def optimize_einit(battery: Any, market: Any, *,
                   soc_fractions=DEFAULT_EINIT_SOC_FRACTIONS,
                   hours: Optional[float] = None,
                   model: str = "relaxLP", flat_delivery: bool = True,
                   cache_dir: Optional[str] = None, verbose: bool = True,
                   **options: Any) -> HorizonEinitSearch:
    """Choose only the starting energy, at a fixed horizon.

    The horizon is ``hours`` if given, otherwise the battery's own
    (``battery.horizon_hours``, one day unless it was changed).  Each SOC in
    ``soc_fractions`` (fractions of the usable window; the battery's own is
    always added) is backtested over the whole market and ranked on real-time
    profit, exactly as in :func:`optimize_horizon_einit` -- this is that
    search with a single horizon, so it returns the same
    :class:`HorizonEinitSearch`.  The gain is reported against the battery's
    own SOC at the same horizon, and ``best_battery`` keeps the horizon and
    sets only ``einit``.
    """
    h_hours = float(battery.horizon_hours if hours is None else hours)
    return optimize_horizon_einit(
        battery, market, h_hours, h_hours, h_hours,
        soc_fractions=soc_fractions, method="grid", model=model,
        flat_delivery=flat_delivery, baseline_hours=h_hours,
        cache_dir=cache_dir, verbose=verbose, **options)
