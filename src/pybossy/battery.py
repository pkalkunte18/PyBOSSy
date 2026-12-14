"""Battery object for PyBOSSy.

Energy-reservoir (ERM) representation of a single utility-scale battery.
The object owns the physical specs and the time discretization; it does not
solve anything. Dispatch and sizing models read from it, and sizing models
hand back updated specs via :meth:`Battery.resize`.

Units
-----
power     MW
energy    MWh
time      hours (``dt`` is a fraction of an hour, ``h`` is a step count)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from dataclasses import fields as dataclass_fields
from typing import Any, Mapping

import numpy as np

HOURS_PER_DAY = 24.0


@dataclass
class Battery:
    """Specs and time grid for one battery.

    Parameters
    ----------
    emax, emin :
        Upper and lower bounds on state of energy (MWh). ``emin`` is the
        usable floor, not necessarily zero -- a 10% reserve on a 400 MWh
        unit is ``emin=40``.
    pmax :
        Maximum charging power (MW), positive. In the signed convention used
        throughout -- positive charges, negative discharges -- this is the
        upper bound on power.
    pmin :
        Maximum discharging power (MW), negative. ``None`` means symmetric,
        ``-pmax``, which is the usual case. Together the pair bounds net power
        directly, ``pmin <= p <= pmax``, and models written with separate
        non-negative charge/discharge variables can read the magnitudes off
        :attr:`p_charge_max` and :attr:`p_discharge_max`.
    einit :
        State of energy at t=0 (MWh). ``None`` means "half full", the
        conventional hedge and the starting point for the initial-SOC sweep.
    eta_c, eta_d :
        One-way charge and discharge efficiencies in (0, 1].
    dt :
        Timestep length in hours. ``dt = 1/12`` is 5-minute steps,
        ``dt = 1`` is hourly.
    h :
        Horizon length in *timesteps*. ``None`` means one day, i.e.
        ``24 / dt`` steps.
    name :
        Label used in reprs and result tables.
    rho :
        Self-discharge, as the fraction of stored energy *retained* over one
        timestep, in (0, 1]: ``e[t+1] = rho * e[t] + dt * (charge - discharge)``.
        The default ``1.0`` is no self-discharge.  It is per step, so it
        depends on ``dt``; build it from an hourly loss with
        :meth:`retention_per_step`, and :meth:`at_timestep` converts it.
    """

    emax: float = 10.0
    emin: float = 0.0
    pmax: float = 10.0
    pmin: float | None = None
    einit: float | None = None
    eta_c: float = 0.95
    eta_d: float = 0.95
    dt: float = 1.0 / 12.0
    h: int | None = None
    name: str = "battery"
    rho: float = 1.0

    #: Dispatch results, keyed by model name. Filled by the d_*.py modules and
    #: not a constructor argument, and deliberately not carried over by :meth:`resize` or
    #: :meth:`set_horizon`, since a battery with different specs has different
    #: results.  
    models: dict = field(default_factory=dict, init=False,
                         repr=False, compare=False)

    #: Display order for :meth:`compare_models`. Anything attached under some
    #: other name still shows, just after these.
    MODEL_ORDER = ("relaxLP", "robustLP", "2stageLP", "milp",
                   "nlp", "warmNLP", "composite")

    # fields whose assignment triggers re-validation
    _CHECKED = (
        "emax", "emin", "pmax", "pmin", "einit",
        "eta_c", "eta_d", "dt", "h", "rho",
    )

    # ------------------------------------------------------------------
    # construction / validation
    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        if self.pmin is None:
            object.__setattr__(self, "pmin", -abs(self.pmax))
        if self.einit is None:
            object.__setattr__(self, "einit", 0.5 * (self.emax + self.emin))
        if self.h is None:
            object.__setattr__(self, "h", self.steps_in(HOURS_PER_DAY))
        object.__setattr__(self, "h", int(self.h))
        self.validate()
        object.__setattr__(self, "_ready", True)

    def __setattr__(self, key: str, value: Any) -> None:
        checked = getattr(self, "_ready", False) and key in self._CHECKED
        previous = getattr(self, key, None) if checked else None
        super().__setattr__(key, value)
        if checked:
            try:
                self.validate()
            except ValueError:
                super().__setattr__(key, previous)  # leave the object usable
                raise

    def validate(self) -> "Battery":
        """Raise ``ValueError`` if the current specs are unphysical."""
        if self.dt <= 0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        if self.h is None or int(self.h) < 1:
            raise ValueError(f"h must be at least one timestep, got {self.h}")
        if self.emax <= 0:
            raise ValueError(f"emax must be positive, got {self.emax}")
        if self.emin < 0:
            raise ValueError(f"emin cannot be negative, got {self.emin}")
        if self.emin >= self.emax:
            raise ValueError(f"emin ({self.emin}) must be below emax ({self.emax})")
        if self.pmax <= 0:
            raise ValueError(f"pmax must be positive, got {self.pmax}")
        if self.pmin is None or self.pmin >= 0:
            raise ValueError(
                f"pmin is the discharge limit and must be negative -- "
                f"-100 means 100 MW of discharge. Got {self.pmin}."
            )
        if not self.emin <= self.einit <= self.emax:
            raise ValueError(
                f"einit ({self.einit}) outside [{self.emin}, {self.emax}]"
            )
        for label, eta in (("eta_c", self.eta_c), ("eta_d", self.eta_d)):
            if not 0 < eta <= 1:
                raise ValueError(f"{label} must be in (0, 1], got {eta}")
        if not 0 < self.rho <= 1:
            raise ValueError(
                f"rho is the fraction of stored energy kept per step and must "
                f"be in (0, 1] -- 1 means no self-discharge. Got {self.rho}.")
        return self

    @classmethod
    def from_duration(
        cls, pmax: float, duration: float, **kwargs: Any
    ) -> "Battery":
        """Build from a power rating and a duration in hours.

        ``Battery.from_duration(100, 4)`` is the usual 100 MW / 4-hour unit.
        Duration is measured against the *discharge* rating, since that is
        what "a 4-hour battery" means, so pass ``pmin`` here too if the unit
        is asymmetric. Any ``emin`` sits underneath the usable window, so
        duration always means usable hours at full power.
        """
        emin = kwargs.pop("emin", 0.0)
        pmin = kwargs.pop("pmin", None)
        p_dis = abs(pmin) if pmin is not None else abs(pmax)
        return cls(emax=emin + p_dis * duration, emin=emin,
                   pmax=pmax, pmin=pmin, **kwargs)

    @classmethod
    def from_dict(cls, specs: Mapping[str, Any]) -> "Battery":
        """Rebuild from :meth:`to_dict` output (config files, saved runs).

        Derived entries such as ``duration`` are ignored rather than fought
        over, so a round trip through :meth:`to_dict` just works.
        """
        names = {f.name for f in dataclass_fields(cls) if f.init}
        return cls(**{k: v for k, v in specs.items() if k in names})

    # ------------------------------------------------------------------
    # derived specs
    # ------------------------------------------------------------------
    @property
    def usable_energy(self) -> float:
        """Energy between the bounds (MWh)."""
        return self.emax - self.emin

    @property
    def p_charge_max(self) -> float:
        """Charge rating as a positive magnitude (MW)."""
        return self.pmax

    @property
    def p_discharge_max(self) -> float:
        """Discharge rating as a positive magnitude (MW), i.e. ``-pmin``."""
        return -self.pmin

    @property
    def is_symmetric(self) -> bool:
        """True when the charge and discharge ratings match, the usual case.

        Compared to a relative 1e-9, so ratings that are equal on paper but
        reached by different arithmetic still count as symmetric.
        """
        return abs(self.pmax + self.pmin) <= 1e-9 * self.pmax

    @property
    def duration(self) -> float:
        """Hours to run the usable window down at full discharge."""
        return self.usable_energy / self.p_discharge_max

    @property
    def charge_duration(self) -> float:
        """Hours to fill the usable window at full charge.
        Equal to :attr:`duration` on a symmetric unit.  
        """
        return self.usable_energy / self.p_charge_max

    @property
    def ratio(self) -> float:
        """Discharge rating over charge rating; 1.0 on a symmetric unit."""
        return self.p_discharge_max / self.p_charge_max

    @property
    def hourly_retention(self) -> float:
        """Fraction of stored energy kept over one hour, ``rho ** (1/dt)``."""
        return self.rho ** (1.0 / self.dt)

    @staticmethod
    def retention_per_step(loss_per_hour: float, dt: float) -> float:
        """``rho`` for a battery losing ``loss_per_hour`` of its energy each hour.

        ``Battery(..., dt=1/12, rho=Battery.retention_per_step(0.001, 1/12))``
        is 0.1 %/h self-discharge on 5-minute steps.
        """
        if not 0 <= loss_per_hour < 1:
            raise ValueError(f"loss_per_hour must be in [0, 1), got {loss_per_hour}")
        return (1.0 - loss_per_hour) ** dt

    @property
    def eta_rt(self) -> float:
        """Round-trip efficiency, ``eta_c * eta_d``."""
        return self.eta_c * self.eta_d

    @property
    def soc_init(self) -> float:
        """Initial state of charge as a fraction of the usable window."""
        return self.soc(self.einit)

    @property
    def horizon_hours(self) -> float:
        """Horizon length in hours."""
        return self.h * self.dt

    @property
    def horizon_days(self) -> float:
        """Horizon length in days. Fractional for sub-daily horizons."""
        return self.horizon_hours / HOURS_PER_DAY

    @property
    def charge_per_step(self) -> float:
        """Energy drawn in one step at full charge, before losses (MWh)."""
        return self.p_charge_max * self.dt

    @property
    def discharge_per_step(self) -> float:
        """Energy delivered in one step at full discharge, before losses (MWh)."""
        return self.p_discharge_max * self.dt

    # ------------------------------------------------------------------
    # conversions and grids
    # ------------------------------------------------------------------
    def soc(self, e: float | np.ndarray) -> float | np.ndarray:
        """Energy (MWh) -> state of charge on [0, 1] over the usable window."""
        out = (np.asarray(e, dtype=float) - self.emin) / self.usable_energy
        return out.item() if out.ndim == 0 else out

    def energy(self, soc: float | np.ndarray) -> float | np.ndarray:
        """State of charge on [0, 1] -> energy (MWh)."""
        out = self.emin + np.asarray(soc, dtype=float) * self.usable_energy
        return out.item() if out.ndim == 0 else out

    def steps_in(self, hours: float) -> int:
        """Number of timesteps spanning ``hours``, rounded to the nearest step."""
        return int(round(hours / self.dt))

    def time_index(self, hours: bool = True) -> np.ndarray:
        """Grid of step start times over the horizon, length ``h``.
        ``hours=False`` returns step indices instead.
        """
        if hours:
            return np.arange(self.h) * self.dt
        return np.arange(self.h)

    def covers(self, n_prices: int) -> bool:
        """True if a price series of length ``n_prices`` fills whole horizons."""
        return n_prices > 0 and n_prices % self.h == 0

    # ------------------------------------------------------------------
    # updates
    # ------------------------------------------------------------------
    def resize(
        self,
        emax: float | None = None,
        pmax: float | None = None,
        keep_soc: bool = True,
        **kwargs: Any,
    ) -> "Battery":
        """Return a new battery with updated specs, leaving this one alone.

        This is the hand-back path from the sizing algorithms: they solve on
        one configuration and return the next one to test.

        ``keep_soc=True`` holds the initial state of *charge* fixed while the
        capacity changes, so a half-full 400 MWh unit resized to 600 MWh
        starts at 300 MWh rather than 200. Pass ``einit`` explicitly to set
        it outright, or ``keep_soc=False`` to hold the MWh value and merely
        clip it to the new bounds.

        Resizing ``pmax`` moves ``pmin`` with it at the same discharge/charge
        ratio unless you pass ``pmin`` yourself, so a symmetric unit stays
        symmetric and an asymmetric one keeps its inverter's proportions.
        Power sizing solves for one rating, so without this the ratio would
        drift the moment the sizing loop moved.
        """
        updates: dict[str, Any] = dict(kwargs)
        if emax is not None:
            updates["emax"] = emax
        if pmax is not None:
            updates["pmax"] = pmax

        if "pmax" in updates and "pmin" not in updates:
            updates["pmin"] = -abs(updates["pmax"]) * self.ratio

        if "einit" not in updates:
            new_max = updates.get("emax", self.emax)
            new_min = updates.get("emin", self.emin)
            if keep_soc:
                updates["einit"] = new_min + self.soc_init * (new_max - new_min)
            else:
                updates["einit"] = float(np.clip(self.einit, new_min, new_max))

        return replace(self, **updates)

    def at_timestep(self, dt: float) -> "Battery":
        """Return a copy on a different timestep, horizon preserved in hours.

        The physical specs are unaffected -- MW and MWh do not depend on how
        finely time is sliced -- so ``dt`` and ``h`` change, and ``rho``, which
        is a per-step retention, is converted so the hourly loss is the same.
        This is the explicit way to reconcile a battery with a market on
        another timestep; nothing in the package does it silently.
        """
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        hours = self.horizon_hours
        return replace(self, dt=float(dt), h=max(1, int(round(hours / dt))),
                       rho=self.rho ** (float(dt) / self.dt))

    def require_dt(self, dt: float, source: str = "the data") -> None:
        """Raise unless ``dt`` matches this battery's timestep.

        A mismatch is invisible downstream: hourly prices against a 5-minute
        battery solve happily and report every profit and every MWh scaled by
        the ratio of the two. Both objects carry a timestep because someone
        set it, so a disagreement is a question for that someone.
        """
        if abs(float(dt) - self.dt) <= 1e-12:
            return
        raise ValueError(
            f"{self.name} runs on a {self.dt * 60:g} min timestep but {source} "
            f"is on {float(dt) * 60:g} min. Build the battery with "
            f"dt={dt:.6g}, or convert it with battery.at_timestep({dt:.6g}); "
            f"results would otherwise be scaled by {float(dt) / self.dt:.3g}."
        )

    def set_horizon(
        self,
        steps: int | None = None,
        hours: float | None = None,
        days: float | None = None,
    ) -> "Battery":
        """Return a new battery with a different horizon.

        Give exactly one of ``steps``, ``hours`` or ``days`` -- the horizon
        optimizer works in steps, while a user setting up a case is more
        likely to think in days.
        """
        given = [x for x in (steps, hours, days) if x is not None]
        if len(given) != 1:
            raise ValueError("give exactly one of steps, hours or days")
        if steps is not None:
            new_h = int(steps)
        elif hours is not None:
            new_h = self.steps_in(hours)
        else:
            new_h = self.steps_in(days * HOURS_PER_DAY)
        return replace(self, h=new_h)

    # ------------------------------------------------------------------
    # dispatch results
    # ------------------------------------------------------------------
    def attach_model(self, result: Any, name: str | None = None) -> Any:
        """Store a dispatch result under its model name, replacing any prior one.

        Called by the ``d_*.py`` modules at the end of a run and by
        ``dispatch.backtest``, so after ``d_relaxLP.run(batt, market)`` the
        result is at ``batt.models["relaxLP"]``.
        """
        key = name or getattr(result, "name", None)
        if not key:
            raise ValueError("cannot attach a result with no name")
        self.models[key] = result
        return result

    def get_model(self, name: str) -> Any:
        """Fetch one attached result, with a useful error when it is missing."""
        try:
            return self.models[name]
        except KeyError:
            have = ", ".join(self.model_names()) or "none"
            raise KeyError(
                f"no {name!r} result on {self.name}; attached: {have}"
            ) from None

    def model_names(self) -> list[str]:
        """Attached model names, in display order."""
        known = [n for n in self.MODEL_ORDER if n in self.models]
        return known + [n for n in self.models if n not in self.MODEL_ORDER]

    def clear_models(self) -> None:
        """Drop every attached result, e.g. before re-running on new prices."""
        self.models.clear()

    def compare_models(self, show: bool = True) -> list[dict[str, Any]]:
        """One row per attached result: profit, runtime, and health flags.

        Works for single-horizon results and multi-day backtests alike, since
        both expose the same attributes. Returns the rows either way, so they
        can go straight into a DataFrame.
        """
        nan = float("nan")
        rows = []
        for n in self.model_names():
            r = self.models[n]
            rows.append({
                "model": n,
                "days": getattr(r, "days", nan),
                "da_profit": getattr(r, "da_profit", nan),
                "rt_profit": getattr(r, "rt_profit", nan),
                "elapsed_s": getattr(r, "elapsed_s", nan),
                "simultaneous": getattr(r, "simultaneous", None),
                "status": getattr(r, "termination", "?"),
            })
        if show and rows:
            head = f"{'model':<10} {'days':>6} {'DA profit':>14} " \
                   f"{'RT profit':>14} {'seconds':>9} {'simul':>6}  status"
            print(f"{self.name}: {len(rows)} model(s) attached")
            print(head)
            print("-" * len(head))
            for row in rows:
                print(f"{row['model']:<10} {row['days']:>6.1f} "
                      f"{row['da_profit']:>14,.2f} {row['rt_profit']:>14,.2f} "
                      f"{row['elapsed_s']:>9.2f} "
                      f"{str(row['simultaneous']):>6}  {row['status']}")
        elif show:
            print(f"{self.name}: no dispatch results attached yet")
        return rows

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict view of the specs, for logging and result tables.

        Covers specs only; attached dispatch results are left out.
        """
        specs = {f.name: getattr(self, f.name) for f in dataclass_fields(self)
                 if f.name != "models"}
        specs.update(
            duration=self.duration,
            charge_duration=self.charge_duration,
            p_discharge_max=self.p_discharge_max,
            eta_rt=self.eta_rt,
            soc_init=self.soc_init,
            horizon_hours=self.horizon_hours,
        )
        return specs

    def __str__(self) -> str:
        rating = (f"{self.pmax:g} MW" if self.is_symmetric
                  else f"{self.pmax:g}/{self.p_discharge_max:g} MW ch/dis")
        leak = ("" if self.rho == 1.0 else
                f", self-discharge {100 * (1 - self.hourly_retention):.3g}%/h")
        return (
            f"{self.name}: {rating} / {self.usable_energy:g} MWh "
            f"({self.duration:g} h), eta_rt {self.eta_rt:.3f}, "
            f"SOC0 {self.soc_init:.0%}, horizon {self.h} steps "
            f"@ {self.dt * 60:g} min{leak}"
        )


if __name__ == "__main__":
    b = Battery.from_duration(pmax=100, duration=4)
    print(b)
    print("steps/day:", b.steps_in(24),
          "| MWh per step:", b.discharge_per_step)

    bigger = b.resize(emax=600, pmax=150)
    print(bigger, "| pmin followed pmax:", bigger.pmin)
    print("original untouched:", b.emax, b.pmax)

    asym = Battery.from_duration(pmax=50, duration=4, pmin=-100)
    print(asym, "| charge takes", asym.charge_duration, "h")

    weekly = b.set_horizon(days=7)
    print(weekly.h, "steps =", weekly.horizon_hours, "hours")