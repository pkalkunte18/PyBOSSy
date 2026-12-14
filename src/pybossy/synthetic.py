"""
synthetic.py -- synthetic day-ahead / real-time price days for PyBOSSy.

Generates new days of paired day-ahead (DA) and real-time (RT) prices that
share the distribution, intraday shapes and DA-RT dependence of a real
:class:`EnergyMarket`, and hands them back as another :class:`EnergyMarket`,
so everything downstream -- dispatch, backtests, sizing -- runs on them
unchanged::

    from pybossy import EnergyMarket
    from pybossy.synthetic import JointSVDGenerator

    ak24 = EnergyMarket.from_csv("ak_hub_2024.csv", dt=1/12)
    gen = JointSVDGenerator(seed=0).fit(ak24)

    year  = gen.generate(365)                          # a synthetic year
    worst = gen.generate(100, quantiles=(0.9, 1.0))    # top 10% by |DA - RT|
    bt    = dispatch.backtest("relaxLP", battery, ak24)
    lean  = gen.generate(365, score=bt, quantiles=(0, 1/3))   # worst third by profit

    dispatch.backtest("relaxLP", battery, worst)       # just another market

or, in one line, ``ak24.synthesize(365, seed=0)``.

The method (EE 6120 technical approach)
---------------------------------------
The day, not the time step, is the sample: day-level prices are not
stationary across the hours of a day, so each day is one realization of a
random vector.  For day d, ``a_d`` holds the hourly DA prices and ``e_d`` the
per-step errors ``e_d[m] = DA - RT`` ($/MWh).  The errors are clipped at their
1st/99th percentiles, both blocks are centred on the mean day and scaled by
their Frobenius norms, and each day becomes one row of

    Z = [ (a_d - a_bar)/s_a  |  (e_d^c - e_bar)/s_e ],   Z = U S V^T.

Each right singular vector pairs a DA shape with the error shape that comes
with it; ``c_dk = S_k U_dk`` are the day's coefficients.  A synthetic day takes

1. coefficients ``c~ = c_{d*} + eta`` from a donor day d* drawn from the chosen
   stratum, plus Student-t noise (nu = 4, scaled to 0.3 of each coefficient's
   spread).  One c~ drives both blocks, which keeps DA and RT dependent;
2. the residual the K shapes miss, whole, from a detail day d-dagger among the
   donor's nearest neighbours in standardized coefficient space -- residual
   size grows with price level, so it must come from a similar day;
3. the clipped-off spikes from the same detail day (real spikes, re-used).

    a~ = a_bar + s_a (sum_k c~_k v_k^a + eps^a),  e~ = e_bar + s_e (... ) + p,
    RT~[m] = a~[hour(m)] - e~[m].

With no noise and K = rank Z the record is rebuilt exactly
(:meth:`JointSVDGenerator.check_reconstruction`).

Timestep
--------
Any market whose ``dt`` divides an hour works: 5-minute data gives 24 + 288
columns, hourly data 24 + 24.  DA is taken at hourly resolution when it is
held constant within each hour, as in MISO, and at full resolution otherwise.
The synthetic market has the input's ``dt``.

Days
----
Rows must be whole calendar days.  With timestamps, fitting starts at the
first midnight and every day must start at midnight -- a DST fold or a gap
would slide the shapes against each other, so it raises (``strict_days=False``
warns instead).  Leading and trailing partial days are dropped with a warning.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Union

import numpy as np

if __package__:
    from .energyMarket import EnergyMarket
else:  # pragma: no cover - a flat folder of scripts
    from energyMarket import EnergyMarket

HOURS_PER_DAY = 24

#: Built-in ways to rank the real days for a stratum; see ``daily_score``.
SCORES = ("mean_abs_error", "mean_error", "da_spread", "da_mean", "mahalanobis")

ScoreLike = Union[str, Sequence[float], np.ndarray, Any]


# ----------------------------------------------------------------------------
# Day layout
# ----------------------------------------------------------------------------

def _steps_per_hour(dt: float) -> int:
    sph = 1.0 / dt
    if dt > 1 or abs(sph - round(sph)) > 1e-9:
        raise ValueError(
            f"the generator needs a timestep that divides an hour; "
            f"got dt = {dt:g} h")
    return int(round(sph))


def _day_layout(market: EnergyMarket, strict: bool = True) -> tuple[int, int]:
    """``(first step, number of whole days)`` to fit on."""
    spd = market.steps_per_day
    start = 0
    stamps = market.timestamps
    if stamps is not None:
        stamps = np.asarray(stamps).astype("datetime64[s]")
        offset = stamps - stamps.astype("datetime64[D]")
        midnights = np.flatnonzero(offset == np.timedelta64(0, "s"))
        if not len(midnights):
            raise ValueError(f"{market.name} has no step starting at midnight")
        start = int(midnights[0])
    n_days = (len(market) - start) // spd
    if n_days < 2:
        raise ValueError(
            f"{market.name} has {n_days} whole day(s) from step {start}; the "
            f"generator needs at least 2")
    dropped = len(market) - n_days * spd
    if dropped:
        warnings.warn(
            f"{market.name}: fitting {n_days} whole days from step {start}; "
            f"{dropped} step(s) of partial days are left out", stacklevel=3)
    if stamps is not None:
        firsts = stamps[start:start + n_days * spd:spd]
        off = firsts - firsts.astype("datetime64[D]")
        bad = int(np.sum(off != np.timedelta64(0, "s")))
        if bad:
            message = (
                f"{market.name}: {bad} of {n_days} days do not start at "
                f"midnight once the record is cut into {spd}-step days, so "
                f"it has gaps, repeated steps or DST folds. The shapes would "
                f"slide against each other; fill the gaps or convert the "
                f"timestamps to a fixed UTC offset first, or pass "
                f"strict_days=False to fit anyway.")
            if strict:
                raise ValueError(message)
            warnings.warn(message, stacklevel=3)
    return start, n_days


# ----------------------------------------------------------------------------
# The generator
# ----------------------------------------------------------------------------

@dataclass
class JointSVDGenerator:
    """Fit a joint SVD to a market's days and generate new days from it.

    Parameters
    ----------
    n_components :
        K, the number of joint shapes kept.  Small K gives smoother, more
        idealized days; residuals are added back either way.
    clip_pct :
        Lower/upper percentiles at which the DA-RT error is clipped before
        the SVD.  ``None`` disables clipping (spikes then dominate the shapes).
    noise_scale :
        Size of the coefficient perturbation eta, as a multiple of each
        component's coefficient standard deviation.  0 reproduces donor days.
    noise_df :
        Degrees of freedom of the Student-t perturbation (must be > 2 so it
        can be scaled to unit variance).
    n_neighbors :
        The detail day is drawn from this many nearest neighbours of the donor
        within the stratum.  ``None`` draws it from the whole stratum.
    seed :
        Random seed, for reproducible output.  Successive ``generate`` calls
        continue the same stream; pass ``seed=`` to ``generate`` to restart it.
    strict_days :
        Raise when the market's days do not line up on midnight (see the
        module docstring); ``False`` warns instead.
    """

    n_components: int = 3
    clip_pct: Optional[tuple[float, float]] = (1.0, 99.0)
    noise_scale: float = 0.3
    noise_df: float = 4.0
    n_neighbors: Optional[int] = 5
    seed: Optional[int] = None
    strict_days: bool = True

    # Set by fit()
    market: Optional[EnergyMarket] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if int(self.n_components) < 1:
            raise ValueError("n_components must be at least 1")
        if self.noise_df <= 2:
            raise ValueError("noise_df must be > 2 so the noise has a variance")
        if self.noise_scale < 0:
            raise ValueError("noise_scale cannot be negative")
        if self.n_neighbors is not None and int(self.n_neighbors) < 1:
            raise ValueError("n_neighbors must be at least 1, or None")
        if self.clip_pct is not None and not (
                0 <= self.clip_pct[0] < self.clip_pct[1] <= 100):
            raise ValueError(f"clip_pct must be (low, high) percentiles, "
                             f"got {self.clip_pct}")

    # ------------------------------------------------------------------ fit
    @classmethod
    def from_csv(cls, path: str, dt: float = 1 / 12,
                 **kwargs: Any) -> "JointSVDGenerator":
        """Build and fit a generator from a PyBOSSy-style price CSV.

        ``dt`` defaults to 5-minute data; keyword arguments are generator
        settings.  Equivalent to ``JointSVDGenerator(**kwargs).fit(
        EnergyMarket.from_csv(path, dt))``.
        """
        return cls(**kwargs).fit(EnergyMarket.from_csv(path, dt=dt))

    def fit(self, market: Any, dt: Optional[float] = None) -> "JointSVDGenerator":
        """Fit to an :class:`EnergyMarket` (or a CSV-style DataFrame).

        A DataFrame needs ``da``/``rt`` price columns as ``from_csv`` would
        find them, and ``dt`` (default 5 minutes).  The market is kept on
        ``self.market`` for provenance and profit scores.
        """
        if not all(hasattr(market, a) for a in ("da", "rt", "dt")):
            market = EnergyMarket.from_frame(market, dt if dt else 1 / 12)
        self.market = market
        self.dt = float(market.dt)
        self.steps_per_hour = _steps_per_hour(self.dt)
        self.steps_per_day = market.steps_per_day
        self.start_step, self.n_days = _day_layout(market, self.strict_days)

        span = slice(self.start_step, self.start_step + self.n_days * self.steps_per_day)
        da5 = np.asarray(market.da[span], float).reshape(self.n_days, -1)
        rt5 = np.asarray(market.rt[span], float).reshape(self.n_days, -1)
        if not (np.isfinite(da5).all() and np.isfinite(rt5).all()):
            raise ValueError(f"{market.name} has missing prices in the days "
                             f"being fitted; use market.fill_missing() first")

        # DA resolution: hourly when held flat within each hour, else per step.
        sph = self.steps_per_hour
        hourly = sph > 1 and np.allclose(da5, np.repeat(da5[:, ::sph], sph, axis=1))
        self.da_step = sph if hourly else 1
        self.da = da5[:, ::self.da_step]                  # days x (24 or steps)
        self.err = da5 - rt5                               # days x steps, DA - RT
        self.n_da = self.da.shape[1]

        stamps = market.timestamps
        if stamps is not None:
            firsts = np.asarray(stamps)[span][::self.steps_per_day]
            self.dates = firsts.astype("datetime64[D]")
        else:
            self.dates = np.arange(self.n_days)
        self.rng = np.random.default_rng(self.seed)

        # Clip spikes; keep what was removed so it can be added back.
        if self.clip_pct is not None:
            lo, hi = np.percentile(self.err, self.clip_pct)
            err_c = np.clip(self.err, lo, hi)
        else:
            err_c = self.err.copy()
        self.spikes = self.err - err_c

        # Centre (mean day over the whole record) and scale each block.
        self.a_bar, self.e_bar = self.da.mean(0), err_c.mean(0)
        self.s_a = float(np.linalg.norm(self.da - self.a_bar))
        self.s_e = float(np.linalg.norm(err_c - self.e_bar))
        if self.s_a == 0 or self.s_e == 0:
            raise ValueError("every day is identical in DA or in the error; "
                             "there is no variation to model")
        Z = np.hstack([(self.da - self.a_bar) / self.s_a,
                       (err_c - self.e_bar) / self.s_e])

        self.U, self.s, self.Vt = np.linalg.svd(Z, full_matrices=False)
        K = int(self.n_components)
        if K > len(self.s):
            raise ValueError(f"n_components={K} but the record supports at "
                             f"most {len(self.s)}")
        self.coeffs = self.U[:, :K] * self.s[:K]          # c_{d,k}, days x K
        self.resid = Z - self.coeffs @ self.Vt[:K]        # eps, days x columns
        self.coef_std = self.coeffs.std(0, ddof=1)
        self.coef_std[self.coef_std == 0] = 1.0
        return self

    @property
    def fitted(self) -> bool:
        return self.market is not None

    def _require_fit(self) -> None:
        if not self.fitted:
            raise RuntimeError("call fit(market) first")

    @property
    def explained(self) -> np.ndarray:
        """Fraction of the (scaled) total sum of squares per component."""
        self._require_fit()
        return self.s ** 2 / (self.s ** 2).sum()

    def settings(self) -> dict:
        """The generator's settings, as recorded on every market it makes."""
        return {"method": "joint SVD", "n_components": int(self.n_components),
                "clip_pct": self.clip_pct, "noise_scale": self.noise_scale,
                "noise_df": self.noise_df, "n_neighbors": self.n_neighbors,
                "seed": self.seed}

    # ------------------------------------------------------- day selection
    def daily_score(self, score: ScoreLike = "mean_abs_error") -> np.ndarray:
        """One number per fitted day, used to pick a stratum.

        ``score`` is one of

        ``"mean_abs_error"``  mean |DA - RT| over the day (DA-RT mismatch)
        ``"mean_error"``      mean DA - RT (positive: DA above RT)
        ``"da_spread"``       max - min DA (the arbitrage opportunity)
        ``"da_mean"``         mean DA price
        ``"mahalanobis"``     sum of squared standardized coefficients over
                              the kept components: how unusual the day is

        or an array with one value per fitted day, or a
        ``dispatch.backtest`` result over the same days, which scores each
        day by the real-time profit the battery made on it (see
        :meth:`profit_score` to run that backtest here).
        """
        self._require_fit()
        if isinstance(score, str):
            if score == "mean_abs_error":
                return np.abs(self.err).mean(1)
            if score == "mean_error":
                return self.err.mean(1)
            if score == "da_spread":
                return self.da.max(1) - self.da.min(1)
            if score == "da_mean":
                return self.da.mean(1)
            if score == "mahalanobis":
                return ((self.coeffs / self.coef_std) ** 2).sum(1)
            raise ValueError(f"unknown score {score!r}; expected one of "
                             f"{', '.join(SCORES)}, an array, or a backtest")
        if hasattr(score, "blocks"):
            return self._score_from_backtest(score, "rt")
        x = np.asarray(score, float)
        if x.shape != (self.n_days,):
            raise ValueError(f"score must have one value per fitted day "
                             f"({self.n_days}), got shape {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("score has missing values")
        return x

    def _score_from_backtest(self, backtest: Any, settle: str) -> np.ndarray:
        """Per-day profit from a backtest whose blocks are the fitted days."""
        blocks = backtest.blocks
        starts = np.array([b.start for b in blocks])
        expected = self.start_step + self.steps_per_day * np.arange(self.n_days)
        if (len(blocks) != self.n_days or backtest.horizon != self.steps_per_day
                or not np.array_equal(starts, expected)):
            raise ValueError(
                f"the backtest's blocks ({len(blocks)} x {backtest.horizon} "
                f"steps from step {starts[0] if len(starts) else '-'}) are "
                f"not the {self.n_days} fitted days ({self.steps_per_day} "
                f"steps from step {self.start_step}). Run it on the same "
                f"market with one-day blocks, or use profit_score().")
        attr = {"rt": "rt_profit", "da": "da_profit"}[settle]
        x = np.array([getattr(b, attr) for b in blocks], dtype=float)
        if not np.isfinite(x).all():
            raise ValueError(f"{int(np.sum(~np.isfinite(x)))} day(s) of the "
                             f"backtest did not solve; no profit to rank by")
        return x

    def profit_score(self, battery: Any, model: str = "relaxLP",
                     settle: str = "rt", **options: Any) -> np.ndarray:
        """Each fitted day's profit for ``battery`` under a dispatch ``model``.

        Backtests the battery on exactly the fitted days (one-day blocks) and
        returns the real-time (``settle="rt"``) or day-ahead (``"da"``)
        profit per day -- the score for "the worst third of profit days"::

            lean = gen.generate(365, score=gen.profit_score(batt),
                                quantiles=(0, 1/3))

        ``options`` go to ``dispatch.backtest`` (``solver``, ``cyclic``...).
        """
        self._require_fit()
        if settle not in ("rt", "da"):
            raise ValueError("settle must be 'rt' or 'da'")
        if __package__:
            from .Dispatch import dispatch
        else:  # pragma: no cover - a flat folder of scripts
            import dispatch
        backtest = dispatch.backtest(
            model, battery, self.market, start=self.start_step,
            blocks=self.n_days, horizon=self.steps_per_day, attach=False,
            report=False, **options)
        return self._score_from_backtest(backtest, settle)

    def stratum(self, score: ScoreLike = "mean_abs_error",
                quantiles: tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
        """Indices of fitted days whose score lies in the given quantile band.

        ``quantiles=(0.9, 1.0)`` is the top 10% by score; ``(0.25, 0.75)``
        the middle 50%; ``(0, 1/3)`` the bottom third.
        """
        x = self.daily_score(score)
        q = tuple(float(v) for v in quantiles)
        if not (len(q) == 2 and 0 <= q[0] <= q[1] <= 1):
            raise ValueError(f"quantiles must be (low, high) in [0, 1], got {quantiles}")
        lo, hi = np.quantile(x, q)
        days = np.flatnonzero((x >= lo) & (x <= hi))
        if days.size < 2:
            raise ValueError("stratum has fewer than 2 days; widen the quantiles")
        return days

    # ------------------------------------------------------------ generate
    def _detail_days(self, donor: np.ndarray, pool: np.ndarray,
                     rng: np.random.Generator) -> np.ndarray:
        """For each donor, a random near neighbour (excluding itself) in pool."""
        if self.n_neighbors is None:
            return rng.choice(pool, donor.size)
        T = self.coeffs / self.coef_std
        out = np.empty_like(donor)
        for i, d in enumerate(donor):
            cand = pool[pool != d]
            dist = ((T[cand] - T[d]) ** 2).sum(1)
            near = cand[np.argsort(dist)[: int(self.n_neighbors)]]
            out[i] = rng.choice(near)
        return out

    def _t_noise(self, size, rng: np.random.Generator) -> np.ndarray:
        """Student-t draws scaled to unit variance."""
        nu = self.noise_df
        return rng.standard_t(nu, size) / np.sqrt(nu / (nu - 2))

    def _start_date(self, start: Any) -> Optional[np.datetime64]:
        if start is not None:
            return np.datetime64(start, "D")
        if np.issubdtype(self.dates.dtype, np.datetime64):
            return self.dates[-1] + np.timedelta64(1, "D")
        return None

    def generate(self, n_days: int, score: ScoreLike = "mean_abs_error",
                 quantiles: tuple[float, float] = (0.0, 1.0), *,
                 start: Any = None, seed: Optional[int] = None,
                 name: Optional[str] = None, add_residual: bool = True,
                 add_spikes: bool = True) -> EnergyMarket:
        """``n_days`` synthetic days drawn from the chosen stratum, as a market.

        Parameters
        ----------
        n_days
            How many days to generate.
        score, quantiles
            Which real days may donate: see :meth:`daily_score` and
            :meth:`stratum`.  The default is every day.
        start
            Date of the first synthetic day (anything ``np.datetime64``
            reads, e.g. ``"2026-01-01"``).  Defaults to the day after the
            fitted record ends; a record without timestamps gives a market
            without them.  The dates are labels: donors come from anywhere in
            the stratum, so day 1 of a synthetic year can be built on a July
            day.  The year as a whole carries the record's seasonal mix; for a
            seasonal scenario, fit on that season (``market.window(...)``) or
            pick the stratum by a score.
        seed
            Restart the random stream for this call only.
        name
            Market name; default ``"<source> (synthetic)"``.
        add_residual, add_spikes
            Add back the detail day's residual and clipped spikes.  Turning
            them off gives the smooth K-shape days.

        Returns
        -------
        EnergyMarket
            On the fitted market's ``dt``, ``n_days * steps_per_day`` steps
            long.  ``info["provenance"]`` names, for every synthetic day, the
            donor day that supplied its coefficients and the detail day that
            supplied its residual and spikes; ``info`` also records the
            generator settings, the stratum and the fitted record.
        """
        self._require_fit()
        n_days = int(n_days)
        if n_days < 1:
            raise ValueError("n_days must be at least 1")
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        K = int(self.n_components)
        pool = self.stratum(score, quantiles)
        donor = rng.choice(pool, n_days)
        detail = self._detail_days(donor, pool, rng)

        # Coefficients: donor's c plus scaled Student-t perturbation.
        eta = self.noise_scale * self.coef_std * self._t_noise((n_days, K), rng)
        c_new = self.coeffs[donor] + eta

        Zn = c_new @ self.Vt[:K]
        if add_residual:
            Zn = Zn + self.resid[detail]
        a_new = self.a_bar + self.s_a * Zn[:, :self.n_da]
        e_new = self.e_bar + self.s_e * Zn[:, self.n_da:]
        if add_spikes:
            e_new = e_new + self.spikes[detail]

        da = np.repeat(a_new, self.da_step, axis=1)
        rt = da - e_new

        first = self._start_date(start)
        stamps = None
        if first is not None:
            step = np.timedelta64(int(round(self.dt * 3600)), "s")
            stamps = (first.astype("datetime64[s]")
                      + step * np.arange(n_days * self.steps_per_day))
        provenance = self._provenance(n_days, first, donor, detail)

        source = self.market
        label = (score if isinstance(score, str)
                 else "backtest RT profit" if hasattr(score, "blocks")
                 else "custom")
        info = {
            "synthetic": True,
            "generator": self.settings(),
            "fitted_on": {
                "name": source.name, "source": source.source,
                "first_day": self.dates[0], "last_day": self.dates[-1],
                "days": self.n_days,
                "explained": float(self.explained[:K].sum()),
            },
            "stratum": {"score": label, "quantiles": tuple(quantiles),
                        "pool_days": int(pool.size)},
            "residual": add_residual, "spikes": add_spikes,
            "provenance": provenance,
        }
        return EnergyMarket(
            da=da.ravel(), rt=rt.ravel(), dt=self.dt,
            name=name or f"{source.name} (synthetic)",
            timestamps=stamps, units=source.units,
            source=f"joint-SVD synthetic, K={K}, from {source.name}",
            info=info)

    def _provenance(self, n_days: int, first: Optional[np.datetime64],
                    donor: np.ndarray, detail: np.ndarray):
        import pandas as pd

        frame = pd.DataFrame({
            "day": np.arange(n_days),
            "donor_day": donor, "donor_date": self.dates[donor],
            "detail_day": detail, "detail_date": self.dates[detail],
        })
        if first is not None:
            frame.index = pd.DatetimeIndex(
                first + np.arange(n_days).astype("timedelta64[D]"), name="date")
        else:
            frame.index.name = "day"
        return frame

    # ------------------------------------------------------------- checks
    def reconstruct(self) -> EnergyMarket:
        """The fitted days rebuilt from coefficients, residuals and spikes.

        No noise and no resampling, so it equals the fitted window of the
        input market to rounding -- the check that the decomposition loses
        nothing.
        """
        self._require_fit()
        K = int(self.n_components)
        Zr = self.coeffs @ self.Vt[:K] + self.resid
        a = self.a_bar + self.s_a * Zr[:, :self.n_da]
        e = self.e_bar + self.s_e * Zr[:, self.n_da:] + self.spikes
        da = np.repeat(a, self.da_step, axis=1)
        span = slice(self.start_step,
                     self.start_step + self.n_days * self.steps_per_day)
        stamps = (None if self.market.timestamps is None
                  else self.market.timestamps[span])
        return EnergyMarket(da=da.ravel(), rt=(da - e).ravel(), dt=self.dt,
                            name=f"{self.market.name} (rebuilt)",
                            timestamps=stamps, units=self.market.units)

    def check_reconstruction(self) -> float:
        """Max abs error ($/MWh) of :meth:`reconstruct`; should be ~1e-10."""
        rebuilt = self.reconstruct()
        span = slice(self.start_step,
                     self.start_step + self.n_days * self.steps_per_day)
        return float(max(np.abs(rebuilt.da - self.market.da[span]).max(),
                         np.abs(rebuilt.rt - self.market.rt[span]).max()))


# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------

def summary(market: EnergyMarket) -> dict[str, float]:
    """The statistics used to compare a generated record with the real one.

    Takes any market whose ``dt`` divides an hour.  The error is DA - RT;
    the hourly correlation pairs each hour's DA with that hour's mean RT.
    """
    sph = _steps_per_hour(market.dt)
    n = (len(market) // sph) * sph
    da, rt = np.asarray(market.da[:n], float), np.asarray(market.rt[:n], float)
    e = da - rt
    da_h = da.reshape(-1, sph)[:, 0]
    rt_h = rt.reshape(-1, sph).mean(1)
    q = np.percentile(rt, [1, 50, 99])
    return {
        "DA mean": da.mean(), "DA std": da_h.std(),
        "RT mean": rt.mean(), "RT std": rt.std(),
        "RT p1": q[0], "RT p50": q[1], "RT p99": q[2],
        "err mean": e.mean(), "err std": e.std(),
        "err p1": np.percentile(e, 1), "err p99": np.percentile(e, 99),
        "hourly DA-RT corr": np.corrcoef(da_h, rt_h)[0, 1],
    }


def compare(*markets: EnergyMarket, labels: Optional[Sequence[str]] = None):
    """:func:`summary` for several markets side by side, as a DataFrame."""
    import pandas as pd

    labels = list(labels) if labels is not None else [m.name for m in markets]
    if len(labels) != len(markets):
        raise ValueError("one label per market")
    return pd.DataFrame({lab: summary(m) for lab, m in zip(labels, markets)})


def validation_table(generator: JointSVDGenerator, runs: int = 10,
                     n_days: Optional[int] = None, seed: int = 0,
                     score: ScoreLike = "mean_abs_error",
                     quantiles: tuple[float, float] = (0.0, 1.0),
                     **generate_options: Any):
    """Real statistics against the mean and spread over ``runs`` synthetic draws.

    The table in the technical approach: one column for the real record (the
    stratum's days, when a stratum is chosen), and the mean and standard
    deviation of each statistic across independent synthetic records of
    ``n_days`` (default: as many days as the stratum has).
    """
    import pandas as pd

    generator._require_fit()
    days = generator.stratum(score, quantiles)
    spd = generator.steps_per_day
    steps = (generator.start_step + days[:, None] * spd
             + np.arange(spd)[None, :]).ravel()
    real = EnergyMarket(da=generator.market.da[steps],
                        rt=generator.market.rt[steps], dt=generator.dt)
    n = int(n_days) if n_days is not None else int(days.size)
    draws = pd.DataFrame([
        summary(generator.generate(n, score, quantiles, seed=seed + r,
                                   **generate_options))
        for r in range(int(runs))])
    return pd.DataFrame({"real": summary(real),
                         f"synthetic mean ({runs} runs)": draws.mean(),
                         "synthetic std": draws.std(ddof=1)})



# ----------------------------------------------------------------------------
# Classifier two-sample test
# ----------------------------------------------------------------------------
#
# Paste this section at the end of synthetic.py (below ``validation_table``).
# It only uses numpy and the standard library, plus pandas for the feature
# table, so it adds no dependencies.

import math


#: Per-day summary statistics used as features (``features="summary"``).
SUMMARY_FEATURES = (
    "DA mean", "DA std", "DA min", "DA max",
    "RT mean", "RT std", "RT min", "RT max",
    "err mean", "err std", "err min", "err max", "err p1", "err p99",
    "mean |err|", "RT lag-1 corr", "hourly DA-RT corr",
)


def _day_features(market: EnergyMarket, features: str,
                  strict_days: bool) -> tuple[np.ndarray, list[str]]:
    """One row of features per whole day of ``market``."""
    sph = _steps_per_hour(market.dt)
    spd = market.steps_per_day
    if spd != HOURS_PER_DAY * sph:
        raise ValueError(f"{market.name}: {spd} steps per day is not 24 hours "
                         f"of dt = {market.dt:g} h")
    start, n = _day_layout(market, strict_days)
    span = slice(start, start + n * spd)
    da = np.asarray(market.da[span], float).reshape(n, spd)
    rt = np.asarray(market.rt[span], float).reshape(n, spd)
    if not (np.isfinite(da).all() and np.isfinite(rt).all()):
        raise ValueError(f"{market.name} has missing prices; fill them first")
    err = da - rt
    da_h = da.reshape(n, HOURS_PER_DAY, sph).mean(2)
    rt_h = rt.reshape(n, HOURS_PER_DAY, sph).mean(2)

    parts, names = [], []
    if features in ("day", "both"):
        minutes = np.arange(spd) * int(round(market.dt * 60))
        parts += [da_h, err]
        names += [f"DA h{h:02d}" for h in range(HOURS_PER_DAY)]
        names += [f"err {m // 60:02d}:{m % 60:02d}" for m in minutes]
    if features in ("summary", "both"):
        def corr_rows(x, y):
            xc, yc = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
            den = np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
            return np.divide((xc * yc).sum(1), den, out=np.zeros(len(x)),
                             where=den > 0)

        stats = {
            "DA mean": da_h.mean(1), "DA std": da_h.std(1),
            "DA min": da_h.min(1), "DA max": da_h.max(1),
            "RT mean": rt.mean(1), "RT std": rt.std(1),
            "RT min": rt.min(1), "RT max": rt.max(1),
            "err mean": err.mean(1), "err std": err.std(1),
            "err min": err.min(1), "err max": err.max(1),
            "err p1": np.percentile(err, 1, axis=1),
            "err p99": np.percentile(err, 99, axis=1),
            "mean |err|": np.abs(err).mean(1),
            "RT lag-1 corr": corr_rows(rt[:, 1:], rt[:, :-1]),
            "hourly DA-RT corr": corr_rows(da_h, rt_h),
        }
        parts.append(np.column_stack([stats[k] for k in SUMMARY_FEATURES]))
        names += list(SUMMARY_FEATURES)
    if not parts:
        raise ValueError("features must be 'day', 'summary' or 'both'")
    return np.hstack(parts), names


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float,
                  max_iter: int = 100) -> np.ndarray:
    """L2-regularized logistic regression by Newton's method.

    Returns weights with the intercept last; the intercept is not penalized.
    """
    n, p = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])
    penalty = np.full(p + 1, float(l2))
    penalty[-1] = 0.0
    w = np.zeros(p + 1)
    for _ in range(max_iter):
        prob = 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -30, 30)))
        grad = Xb.T @ (prob - y) + penalty * w
        hess = (Xb * (prob * (1 - prob))[:, None]).T @ Xb + np.diag(penalty)
        step = np.linalg.solve(hess + 1e-10 * np.eye(p + 1), grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def _binomial_tails(correct: int, total: int) -> tuple[float, float]:
    """Exact P(X >= correct) and P(X <= correct) for X ~ Binomial(total, 1/2)."""
    upper = sum(math.comb(total, k) for k in range(correct, total + 1))
    lower = sum(math.comb(total, k) for k in range(0, correct + 1))
    return upper / 2 ** total, lower / 2 ** total


@dataclass
class ClassifierTestResult:
    """Outcome of :func:`classifier_test`.

    ``accuracy`` is the out-of-fold accuracy over all ``n_days`` tested days
    (half real, half synthetic). ``p_value`` is the two-sided exact binomial
    p-value against 50%. ``verdict`` is

    ``"indistinguishable"``  accuracy consistent with chance (the goal)
    ``"distinguishable"``    accuracy significantly above 50%: the classifier
                             tells synthetic from real
    ``"too close"``          accuracy significantly *below* 50%: synthetic
                             days are near-copies of particular real days, so
                             a test day's twin in the training set pulls it to
                             the wrong label

    ``top_features`` lists the features with the largest mean standardized
    weight; a positive weight means "larger values look synthetic".
    """

    accuracy: float
    p_value: float
    verdict: str
    reject: bool
    alpha: float
    n_days: int
    n_per_class: int
    fold_accuracy: np.ndarray
    features: str
    top_features: Any  # pandas DataFrame
    real_name: str
    synthetic_name: str

    @property
    def passed(self) -> bool:
        """True when accuracy is consistent with chance (good)."""
        return self.verdict == "indistinguishable"

    def __str__(self) -> str:
        verdict = {
            "indistinguishable": "PASS: accuracy is consistent with chance",
            "distinguishable": "FAIL: the classifier separates real from "
                               "synthetic",
            "too close": "FAIL: accuracy is below chance, so synthetic days "
                         "are near-copies of real days",
        }[self.verdict]
        folds = ", ".join(f"{a:.2f}" for a in self.fold_accuracy)
        lines = [
            f"Classifier two-sample test: {self.real_name} vs "
            f"{self.synthetic_name}",
            f"  features: {self.features}; {self.n_per_class} days per class; "
            f"{len(self.fold_accuracy)}-fold CV",
            f"  accuracy {self.accuracy:.3f} (folds: {folds}); chance = 0.500",
            f"  two-sided binomial p = {self.p_value:.3g} (alpha = "
            f"{self.alpha:g})",
            f"  {verdict}",
        ]
        if self.verdict == "distinguishable":
            lines.append("  Features the classifier leaned on most "
                         "(+ = larger looks synthetic):")
            for name, row in self.top_features.head(5).iterrows():
                lines.append(f"    {name:>18s}  {row['weight']:+.2f}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Scalar results, e.g. for one row of a results CSV."""
        return {"real": self.real_name, "synthetic": self.synthetic_name,
                "features": self.features, "n_per_class": self.n_per_class,
                "accuracy": self.accuracy, "p_value": self.p_value,
                "verdict": self.verdict, "passed": self.passed}


def classifier_test(real: Any, synthetic: EnergyMarket, *,
                    features: str = "summary", folds: int = 5, l2: float = 10.0,
                    alpha: float = 0.05, seed: int = 0,
                    strict_days: bool = True) -> ClassifierTestResult:
    """Can a classifier tell real days from synthetic ones?

    A classifier two-sample test (Lopez-Paz and Oquab, ICLR 2017). Every
    whole day of each market becomes one feature vector; the larger set is
    randomly cut down to the size of the smaller, so chance is exactly 50%.
    An L2-regularized logistic regression is trained and scored by stratified
    ``folds``-fold cross-validation, so every day is classified by a model
    that never saw it.

    H0: real and synthetic days come from the same distribution, so the
    out-of-fold accuracy is 50%. It is tested two-sided with an exact
    binomial test at level ``alpha``. Accuracy significantly *above* 50%
    means the classifier can tell them apart. Accuracy significantly
    *below* 50% means synthetic days are near-copies of particular real
    days (see :class:`ClassifierTestResult`). Not rejecting means *this*
    classifier, on *these* features, found no difference; a stronger
    classifier or other features might.

    Parameters
    ----------
    real
        The real market, or a fitted :class:`JointSVDGenerator`, in which
        case its fitted days are used.
    synthetic
        A market from :meth:`JointSVDGenerator.generate`.
    features
        ``"summary"`` (default): per-day statistics
        (:data:`SUMMARY_FEATURES`), which catch differences in level, tails,
        smoothness and DA-RT coupling. ``"day"``: the hourly DA prices and
        the per-step DA-RT errors (the same 24 + 288 numbers the SVD sees),
        which are the most sensitive to near-copies. ``"both"``: all of them;
        with this many features the copy effect can mask a summary-level
        difference, so running ``"summary"`` and ``"day"`` separately is
        more informative.
    folds
        Number of cross-validation folds.
    l2
        Ridge penalty on the standardized weights; larger is simpler.
    alpha
        Significance level of the test.
    seed
        Seed for subsampling and fold assignment.

    Notes
    -----
    Features are passed through ``arcsinh`` before standardizing, so a few
    spike days do not dominate the scaling. With 365 days per class, the
    accuracy must be outside roughly 0.46--0.54 to reject at the 5% level. The
    out-of-fold predictions share training data, so the p-value is a
    standard approximation rather than exact.
    """
    import pandas as pd

    if isinstance(real, JointSVDGenerator):
        real._require_fit()
        real = real.market
    if int(folds) < 2:
        raise ValueError("folds must be at least 2")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if abs(float(real.dt) - float(synthetic.dt)) > 1e-12:
        raise ValueError(f"the markets have different timesteps "
                         f"({real.dt:g} h vs {synthetic.dt:g} h)")

    Xr, names = _day_features(real, features, strict_days)
    Xs, _ = _day_features(synthetic, features, strict_days)
    m = min(len(Xr), len(Xs))
    if m < folds:
        raise ValueError(f"need at least {folds} days of each; have "
                         f"{len(Xr)} real and {len(Xs)} synthetic")
    rng = np.random.default_rng(seed)
    Xr = Xr[rng.choice(len(Xr), m, replace=False)]
    Xs = Xs[rng.choice(len(Xs), m, replace=False)]
    X = np.arcsinh(np.vstack([Xr, Xs]))
    y = np.r_[np.zeros(m), np.ones(m)]

    # Stratified folds: each fold gets the same number of real and synthetic.
    fold_of = np.empty(2 * m, dtype=int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        fold_of[rng.permutation(idx)] = np.arange(m) % folds

    correct = np.zeros(2 * m, dtype=bool)
    fold_acc, weights = [], []
    for f in range(int(folds)):
        train, test = fold_of != f, fold_of == f
        mu = X[train].mean(0)
        sd = X[train].std(0)
        sd[sd == 0] = 1.0
        w = _fit_logistic((X[train] - mu) / sd, y[train], l2)
        score = ((X[test] - mu) / sd) @ w[:-1] + w[-1]
        correct[test] = (score > 0) == (y[test] == 1)
        fold_acc.append(correct[test].mean())
        weights.append(w[:-1])

    n_correct = int(correct.sum())
    accuracy = n_correct / (2 * m)
    p_upper, p_lower = _binomial_tails(n_correct, 2 * m)
    p_value = min(1.0, 2 * min(p_upper, p_lower))
    if p_value >= alpha:
        verdict = "indistinguishable"
    elif p_upper < p_lower:
        verdict = "distinguishable"
    else:
        verdict = "too close"
    mean_w = np.mean(weights, axis=0)
    top = (pd.DataFrame({"weight": mean_w}, index=pd.Index(names, name="feature"))
           .assign(abs_weight=np.abs(mean_w))
           .sort_values("abs_weight", ascending=False)
           .drop(columns="abs_weight"))
    return ClassifierTestResult(
        accuracy=accuracy, p_value=p_value, verdict=verdict,
        reject=p_value < alpha,
        alpha=alpha, n_days=2 * m, n_per_class=m,
        fold_accuracy=np.array(fold_acc), features=features,
        top_features=top, real_name=real.name, synthetic_name=synthetic.name)