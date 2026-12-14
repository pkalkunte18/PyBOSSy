# PyBOSSy documentation

PyBOSSy (Python Battery Optimization, Sizing and Synthetic data) plans a utility-scale battery against a specific energy market before construction: load a market's prices, dispatch and size a battery against them, and stress-test the result on synthetic price scenarios.

## Installation

```bash
pip install pybossy
```

The LP and MILP models need a solver that Pyomo can find. The nonlinear models (`nlp`, `warmNLP`) need Ipopt, which is not on PyPI; install it with `conda install -c conda-forge ipopt`. `pybossy.available_solvers()` lists what Pyomo can see. See [Solvers](#solvers).

## Package layout

```
src/pybossy/
├── __init__.py               top-level API: import pybossy
├── battery.py                Battery
├── energyMarket.py           EnergyMarket
├── synthetic.py              JointSVDGenerator and validation tools
├── epSizing.py               size_battery (also available as pybossy.sizing)
├── horizon_optimization.py   optimize_horizon, optimize_einit, optimize_horizon_einit
└── Dispatch/
    ├── dispatch.py           shared machinery: run, backtest, run_all, solvers
    ├── d_relaxLP.py          relaxed LP
    ├── d_robustLP.py         robust LP
    ├── d_milp.py             MILP
    ├── d_nlp.py              NLP
    ├── d_warmNLP.py          LP-warm-started NLP
    └── d_composite.py        realizable composite battery
```

The most-used names are importable straight from the package:

```python
import pybossy
from pybossy import (Battery, EnergyMarket, JointSVDGenerator,
                     size_battery, backtest, run, run_all, dispatch)
```

Everything else is reached through its module, as in the sections below: `pybossy.synthetic`, `pybossy.epSizing`, `pybossy.horizon_optimization` and `pybossy.Dispatch.<module>`.

# `Battery`

Module: `pybossy.battery` (`from pybossy import Battery`)

Energy-reservoir (ERM) representation of a single utility-scale battery.

The `Battery` object owns the physical specs and the time discretization; it does not solve anything. Dispatch and sizing models read from it, and sizing models hand back updated specs via [`Battery.resize`](#resize).

## Units

| Quantity | Unit |
|----------|------|
| Power    | MW |
| Energy   | MWh |
| Time     | hours (`dt` is a fraction of an hour, `h` is a step count) |

**Sign convention:** positive power charges, negative power discharges.

## Quick start

```python
from pybossy import Battery

b = Battery.from_duration(pmax=100, duration=4)    # 100 MW / 4-hour unit
print(b)
print("steps/day:", b.steps_in(24), "| MWh per step:", b.discharge_per_step)

bigger = b.resize(emax=600, pmax=150)              # new object; b is untouched
print(bigger, "| pmin followed pmax:", bigger.pmin)

asym = Battery.from_duration(pmax=50, duration=4, pmin=-100)
print(asym, "| charge takes", asym.charge_duration, "h")

weekly = b.set_horizon(days=7)
print(weekly.h, "steps =", weekly.horizon_hours, "hours")
```

## Constructor

```python
Battery(emax=10.0, emin=0.0, pmax=10.0, pmin=None, einit=None,
        eta_c=0.95, eta_d=0.95, dt=1/12, h=None, name="battery", rho=1.0)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `emax` | `10.0` | Upper bound on state of energy (MWh). |
| `emin` | `0.0` | Lower bound on state of energy (MWh). This is the usable floor, not necessarily zero: a 10% reserve on a 400 MWh unit is `emin=40`. |
| `pmax` | `10.0` | Maximum charging power (MW), positive. In the signed convention this is the upper bound on power. |
| `pmin` | `None` | Maximum discharging power (MW), negative. `None` means symmetric (`-pmax`), which is the usual case. Together, `pmin <= p <= pmax` bounds net power directly. Models written with separate non-negative charge/discharge variables can read the magnitudes off `p_charge_max` and `p_discharge_max`. |
| `einit` | `None` | State of energy at t=0 (MWh). `None` means half full, the conventional hedge and the starting point for the initial-SOC sweep. |
| `eta_c` | `0.95` | One-way charge efficiency, in (0, 1]. |
| `eta_d` | `0.95` | One-way discharge efficiency, in (0, 1]. |
| `dt` | `1/12` | Timestep length in hours. `dt = 1/12` is 5-minute steps, `dt = 1` is hourly. |
| `h` | `None` | Horizon length in *timesteps*. `None` means one day, i.e. `24 / dt` steps. |
| `name` | `"battery"` | Label used in reprs and result tables. |
| `rho` | `1.0` | Self-discharge, as the fraction of stored energy *retained* over one timestep, in (0, 1]: $e_{t+1} = \rho\,e_t + \Delta t\,(\text{charge} - \text{discharge})$. `1.0` is no self-discharge. It is per step, so it depends on `dt`: build it from an hourly loss with [`retention_per_step`](#conversions-and-grids), and [`at_timestep`](#at_timestepdt) converts it. Every dispatch model and the sizing LP use it. |

### Validation

Fields are validated on construction **and** on assignment, so `batt.emax = -5` raises immediately. If an assignment fails, the previous value is restored so the object stays usable.

Because of this, a pair of edits that is only valid together (for example shrinking `emax` below the current `einit`) must go through [`resize`](#resize), which applies them at once.

`validate()` raises `ValueError` if any of these fail:

- `dt > 0`
- `h >= 1`
- `emax > 0`
- `emin >= 0`
- `emin < emax`
- `pmax > 0`
- `pmin < 0` (it is the discharge limit: `-100` means 100 MW of discharge)
- `emin <= einit <= emax`
- `0 < eta_c <= 1` and `0 < eta_d <= 1`
- `0 < rho <= 1`

It returns the battery itself on success.

## Alternative constructors

### `Battery.from_duration(pmax, duration, **kwargs)`

Build from a power rating and a duration in hours. `Battery.from_duration(100, 4)` is the usual 100 MW / 4-hour unit.

Duration is measured against the *discharge* rating, since that is what "a 4-hour battery" means, so pass `pmin` too if the unit is asymmetric. Any `emin` sits underneath the usable window, so duration always means usable hours at full power. Other keyword arguments go to the constructor.

### `Battery.from_dict(specs)`

Rebuild from [`to_dict`](#to_dict) output (config files, saved runs). Derived entries such as `duration` are ignored rather than fought over, so a round trip through `to_dict` just works.

## Derived properties

All read-only.

| Property | Description |
|----------|-------------|
| `usable_energy` | Energy between the bounds, `emax - emin` (MWh). |
| `p_charge_max` | Charge rating as a positive magnitude (MW). |
| `p_discharge_max` | Discharge rating as a positive magnitude (MW), i.e. `-pmin`. |
| `is_symmetric` | `True` when the charge and discharge ratings match (to a relative 1e-9), the usual case. |
| `ratio` | Discharge rating over charge rating, `p_discharge_max / p_charge_max`; `1.0` on a symmetric unit. |
| `hourly_retention` | Fraction of stored energy kept over one hour, `rho ** (1/dt)`. |
| `duration` | Hours to run the usable window down at full discharge. |
| `charge_duration` | Hours to fill the usable window at full charge. Equal to `duration` on a symmetric unit. |
| `eta_rt` | Round-trip efficiency, `eta_c * eta_d`. |
| `soc_init` | Initial state of charge as a fraction of the usable window. |
| `horizon_hours` | Horizon length in hours. |
| `horizon_days` | Horizon length in days. Fractional for sub-daily horizons. |
| `charge_per_step` | Energy drawn in one step at full charge, before losses (MWh). |
| `discharge_per_step` | Energy delivered in one step at full discharge, before losses (MWh). |


## Conversions and grids

| Method | Description |
|--------|-------------|
| `soc(e)` | Energy (MWh) → state of charge on [0, 1] over the usable window. Accepts a scalar or array. |
| `energy(soc)` | State of charge on [0, 1] → energy (MWh). Accepts a scalar or array. |
| `steps_in(hours)` | Number of timesteps spanning `hours`, rounded to the nearest step. |
| `time_index(hours=True)` | Grid of step start times over the horizon, length `h`. `hours=False` returns step indices instead. |
| `covers(n_prices)` | `True` if a price series of length `n_prices` fills whole horizons. |
| `Battery.retention_per_step(loss_per_hour, dt)` | Static. The `rho` for a battery losing `loss_per_hour` of its stored energy each hour, `(1 - loss_per_hour) ** dt`. E.g. `rho=Battery.retention_per_step(0.001, 1/12)` is 0.1 %/h on 5-minute steps. |

## Updates

None of these modify the battery in place; each returns a new `Battery`. Attached dispatch results are deliberately **not** carried over, since a battery with different specs has different results.

### `resize`

```python
resize(emax=None, pmax=None, keep_soc=True, **kwargs) -> Battery
```

Return a new battery with updated specs, leaving this one alone. This is the hand-back path from the sizing algorithms: they solve on one configuration and return the next one to test.

- **`keep_soc=True`** holds the initial state of *charge* fixed while the capacity changes, so a half-full 400 MWh unit resized to 600 MWh starts at 300 MWh rather than 200.
- Pass **`einit`** explicitly to set it outright, or **`keep_soc=False`** to hold the MWh value and merely clip it to the new bounds.
- **The charge/discharge ratio is kept:** resizing `pmax` moves `pmin` with it at the current `ratio` unless you pass `pmin` yourself, so a symmetric unit stays symmetric and an asymmetric one keeps its inverter's proportions. Power sizing solves for one rating, so without this the ratio would drift the moment the sizing loop moved.
- `rho` and every other spec not passed are carried over unchanged.

### `at_timestep(dt)`

Return a copy on a different timestep, horizon preserved in hours. The physical specs are unaffected (MW and MWh do not depend on how finely time is sliced), so `dt` and `h` change, and `rho`, which is a per-step retention, is converted (`rho ** (dt_new / dt_old)`) so the hourly loss stays the same. This is the explicit way to reconcile a battery with a market on another timestep; nothing in the package does it silently.

### `require_dt(dt, source="the data")`

Raise `ValueError` unless `dt` matches this battery's timestep.

A mismatch is invisible downstream: hourly prices against a 5-minute battery solve happily and report every profit and every MWh scaled by the ratio of the two. Both objects carry a timestep because someone set it, so a disagreement is a question for that someone. The error message suggests rebuilding the battery with the right `dt` or converting it with `at_timestep`.

### `set_horizon(steps=None, hours=None, days=None)`

Return a new battery with a different horizon. Give exactly one of `steps`, `hours` or `days`; the horizon optimizer works in steps, while a user setting up a case is more likely to think in days.

## Dispatch results

Results are stored on the battery in `battery.models`, a dict keyed by model name. It is filled by the `d_*.py` modules and by `dispatch.backtest` via `attach_model`. It is not a constructor argument and is not carried over by `resize` or `set_horizon`.

A single-horizon run and a multi-day backtest of the same model share a key, so the latest one wins. `compare_models` shows the number of days each covers.

| Method | Description |
|--------|-------------|
| `attach_model(result, name=None)` | Store a dispatch result under its model name (or `result.name`), replacing any prior one. After `d_relaxLP.run(batt, market)` the result is at `batt.models["relaxLP"]`. |
| `get_model(name)` | Fetch one attached result. Raises a `KeyError` listing what *is* attached when it is missing. |
| `model_names()` | Attached model names, in display order. |
| `clear_models()` | Drop every attached result, e.g. before re-running on new prices. |
| `compare_models(show=True)` | One row per attached result: days, DA profit, RT profit, runtime, simultaneous charge/discharge flag and solver status. Works for single-horizon results and multi-day backtests alike. Prints a table when `show=True` and returns the rows either way, so they can go straight into a DataFrame. |

**Display order** (`Battery.MODEL_ORDER`): `relaxLP`, `robustLP`, `2stageLP`, `milp`, `nlp`, `warmNLP`, `composite`. Anything attached under some other name still shows, just after these.

## Serialization and display

### `to_dict`

Plain-dict view of the specs, for logging and result tables. Covers specs only; attached dispatch results are left out. Adds the derived entries `duration`, `charge_duration`, `p_discharge_max`, `eta_rt`, `soc_init` and `horizon_hours`.

### `str(battery)`

One-line summary, e.g.:

```
battery: 100 MW / 400 MWh (4 h), eta_rt 0.902, SOC0 50%, horizon 288 steps @ 5 min
```

Asymmetric units show the rating as `charge/discharge MW ch/dis`. A battery with `rho < 1` adds its hourly self-discharge, e.g. `, self-discharge 0.1%/h`.

# `EnergyMarket`

Module: `pybossy.energyMarket` (`from pybossy import EnergyMarket`)

One location's day-ahead and real-time prices on a common timestep.

The `EnergyMarket` object holds one location's price history and hands the dispatch and sizing code the two series they need. Loading, checking and slicing live here. New days of prices are generated by the `synthetic` module (the joint-SVD generator), with [`synthesize`](#synthesize) as the one-line route.

## Quick start

```python
from pybossy import EnergyMarket

market = EnergyMarket.from_csv("ak_hub_2025.csv", dt=1/12)
market.da        # day-ahead prices, $/MWh
market.rt        # real-time prices, $/MWh
market.dt        # timestep in hours, as declared (checked, not guessed)

result = d_relaxLP.run(battery, market)                 # first horizon
result = d_relaxLP.run(battery, market, start=288)      # second day
year   = dispatch.backtest("relaxLP", battery, market)  # every day
```

Every dispatch and sizing entry point takes the market object directly and checks its `dt` against the battery's. Bare arrays still work (`run(battery, da, rt)`) and are wrapped by [`EnergyMarket.coerce`](#coerce) on the way in, so there is one code path either way.

Synthetic scenarios come back as ordinary markets:

```python
scenario = market.synthesize(365, quantiles=(0.9, 1.0), seed=0)
dispatch.backtest("relaxLP", battery, scenario)
```

## Key concepts

### Timestep (`dt`)

`dt` is the spacing between rows in hours and is **required**: `1/12` for 5-minute data, `1` for hourly. It is not guessed.

A battery states the timestep it runs at, and so should a market. A wrong `dt` does not fail; it silently rescales every profit and every MWh the package reports, by exactly the ratio of the two timesteps.

The timestamps, when there are any, are used to *check* what was declared rather than to supply it. If the rows turn out to be five minutes apart and `dt=1` was passed, loading stops and says so (within a 1% tolerance). If the spacing matches but some gaps differ (DST folds or missing intervals), a warning is issued and the series is treated as evenly spaced from then on. [`suggest_dt`](#suggest_dt) reads a file and reports the spacing it sees, for when the answer isn't at hand.

### Column detection

The day-ahead and real-time columns are found by name when they are not given:

- **Day-ahead:** one of the name's words is `da`, `dam` or `dayahead` (also `daprice`, `daprices`), or the name contains both "day" and "ahead".
- **Real-time:** the matching rule for `rt` / `rtm` / `realtime` (also `rtprice`, `rtprices`), or "real" + "time".

Words are split on non-alphanumeric characters, so `da_prices`, `DA_LMP` and `lmp-da` all match while `date` does not. Pass `da_col` and `rt_col` when the names are unusual, which is faster than arguing with the guesser.

The timestamp column is found the same way, by a word such as `time`, `timestamp`, `datetime`, `date`, `interval`, `period`, `begin`, `beginning`, `start`, `hour` or `he`.

### Timestamp parsing

`1/1/2024 0:00` is ambiguous, and a wrong guess is worse than a loud failure: pandas parses the early days of each month happily and turns everything from the 13th onward into NaT, which quietly halves the data. So when no `time_format` is given, each candidate layout (inferred, day-first, `%m/%d/%Y %H:%M`, `%d/%m/%Y %H:%M`, `%Y-%m-%d %H:%M:%S`) is scored by how much of the column it parses, and the best one wins. A warning is raised if any timestamps still fail to parse.

## Constructor

```python
EnergyMarket(da, rt, dt, name="market", timestamps=None,
             units="$/MWh", source=None, info={})
```

Build it from a CSV with [`from_csv`](#from_csv), or directly from arrays when the data is already in hand.

| Field | Default | Description |
|-------|---------|-------------|
| `da` | required | Day-ahead prices, one-dimensional. |
| `rt` | required | Real-time prices, one-dimensional, same length as `da`. |
| `dt` | required | Timestep in hours, positive. |
| `name` | `"market"` | Label for the location. |
| `timestamps` | `None` | Optional array of timestamps, same length as the prices. |
| `units` | `"$/MWh"` | Price units. |
| `source` | `None` | Where the data came from (e.g. the file path). |
| `info` | `{}` | Free-form metadata. A synthetic market records how it was made here: `info["synthetic"]`, the generator settings, the stratum, and a `provenance` table naming the real days behind each synthetic one. Slices share it, so a lookup by date still works on a window. |

On construction, `ValueError` is raised if the series aren't one-dimensional, differ in length, are empty, if `dt` isn't positive, or if `timestamps` doesn't match the price length. Missing (NaN) prices produce a warning rather than an error: fill or drop them before dispatching, since an LP will fail on NaN.

## Loading

### `from_csv`

```python
EnergyMarket.from_csv(path, dt, da_col=None, rt_col=None, time_col=None,
                      name=None, name_col=None, units="$/MWh",
                      time_format=None, dayfirst=False, strict_dt=True,
                      **read_csv_kwargs)
```

Read a CSV and split it into the two price series. `dt` is required. Column names are guessed when not given. Extra keyword arguments go to `pandas.read_csv`.

- **`strict_dt`:** when the file has timestamps they are checked against `dt`, and a disagreement raises, since it means one of the two is wrong and neither failure is visible downstream. `strict_dt=False` downgrades that to a warning.
- **`name`:** defaults to the location when the file names one (a text column holding a single value, such as `LMP = ARKANSAS.HUB` in the MISO exports) and to the file name otherwise. `name_col` says which column to read it from when the guess would be wrong.
- **`time_format`:** worth passing for a file of US-style dates, e.g. `"%m/%d/%Y %H:%M"` for `1/1/2024 0:00`. Left out, the layouts above are tried in turn; see [Timestamp parsing](#timestamp-parsing).

### `from_frame`

```python
EnergyMarket.from_frame(frame, dt, ...)   # same options as from_csv, plus source=
```

Build from a pandas DataFrame laid out like the CSVs. Same column guessing, timestamp parsing and `dt` check as `from_csv`, for data that is already in memory.

### `coerce`

```python
EnergyMarket.coerce(prices, rt=None, dt=None, name=None)
```

Whatever a caller passed, as an `EnergyMarket`. This is how the dispatch and sizing code accept either form:

```python
run(battery, market)        # a market: returned as it is
run(battery, da, rt)        # two series: wrapped, dt from battery
```

- Series with a `DatetimeIndex` keep their timestamps, which are then checked against `dt` exactly as `from_csv` checks a file, and must agree between `da` and `rt` (align them first, e.g. `rt = rt.reindex(da.index)`).
- A single-column DataFrame is accepted as a series.
- A market is recognised by its attributes rather than its class, so one built before an `importlib.reload` in a notebook still passes.
- Passing a market *and* an `rt` series raises `TypeError`, as does passing `da` without `rt`. Wrapping bare series requires `dt`.

### `concat`

```python
EnergyMarket.concat(markets, name=None)
```

Join markets end to end, e.g. two years of the same hub. They must share `dt` and units. Timestamps are kept when every piece has them, and must then run forward: pass the markets in date order and drop any overlap. If any piece carries `info`, the result records each piece under `info["parts"]`.

### `suggest_dt`

```python
EnergyMarket.suggest_dt(path, time_col=None, time_format=None,
                        dayfirst=False, **read_csv_kwargs) -> float
```

Report the timestep a file appears to use, in hours: the median spacing between timestamps, plus how many gaps differ from it. For deciding what to pass as `dt`; it reports, it does not decide.

## Shape

| Member | Description |
|--------|-------------|
| `len(market)` / `steps` | Number of timesteps. |
| `hours` | Length in hours, `steps * dt`. |
| `days` | Length in days. |
| `steps_per_day` | Timesteps in one day, `24 / dt`. |
| `spread` | Real-time minus day-ahead, the error a day-ahead plan is exposed to. |

## Slicing

All slicing returns a new `EnergyMarket` that keeps `dt`, the timestamps and a copy of `info`.

| Method | Description |
|--------|-------------|
| `market[key]` | Slice into a shorter market. An integer index gives a one-step market. |
| `window(start=0, steps=None)` | `steps` timesteps from `start`; the whole tail when `steps` is `None`. |
| `n_blocks(steps, start=0)` | How many whole chunks of `steps` fit after `start`. |
| `blocks(steps, start=0, count=None)` | Walk the series in whole chunks of `steps`, dropping any remainder. Chunks of `battery.h` are what the sizing code and a day-by-day backtest both want. `count` stops after that many chunks. |
| `day(index)` | The `index`-th whole day of the series (0-based). Raises `IndexError` past the last whole day. |
| `by_day()` | Yield `(date, market)` per calendar day, from the timestamps. Falls back to fixed-size chunks of `steps_per_day` when there are no timestamps, in which case the date is the day's index. |

## Working with a battery

### `matches(battery, warn=True) -> bool`

Check the timestep agrees with a battery's, and that there is enough data for one horizon (`len(market) >= battery.h`). A mismatch in `dt` is the quiet failure worth catching: hourly prices against a 5-minute battery run without error and report profits twelve times too small. Warns on each problem when `warn=True`.

## Synthetic prices

### `synthesize`

```python
market.synthesize(n_days, *, score="mean_abs_error", quantiles=(0.0, 1.0),
                  start=None, name=None, **generator_options) -> EnergyMarket
```

`n_days` of new prices that look like this market's. Fits the joint-SVD generator (`synthetic.JointSVDGenerator`) to this market's whole days and draws from it in one step:

```python
year  = market.synthesize(365, seed=0)
worst = market.synthesize(100, quantiles=(0.9, 1.0))   # top 10% |DA-RT|
lean  = market.synthesize(365, score=backtest, quantiles=(0, 1/3))
```

`score` and `quantiles` pick the stratum of real days to draw from (see `JointSVDGenerator.generate`). `generator_options` go to the generator (`n_components`, `noise_scale`, `seed`, ...). Fit once and call `generate` repeatedly when drawing many scenarios from the same record.

### `is_synthetic`

`True` for a market made by `synthetic`, or joined from one.

## Missing data

| Method | Description |
|--------|-------------|
| `missing(start=0, steps=None)` | Count of non-finite prices per series in a window (whole series by default), as `{"da": n, "rt": n}`. |
| `fill_missing()` | A copy with gaps linearly interpolated (ends held flat). |

Filling is a deliberate step rather than something dispatch does on its own: an LP cannot take a NaN price, and a silently filled one is a modelling choice the user should know they made.

## Export and reporting

| Method | Description |
|--------|-------------|
| `to_csv(path, **to_csv_kwargs)` | Write the prices in the layout `from_csv` reads back: `Start Time` (when there are timestamps), `da_prices` and `rt_prices`, so `EnergyMarket.from_csv(path, dt=market.dt)` round-trips. A synthetic market's provenance table is not written; save `market.info["provenance"]` separately if needed. |
| `to_frame()` | As a pandas DataFrame with `da` and `rt` columns, indexed by timestamp when there is one. |
| `describe()` | Summary statistics, including the ones that decide arbitrage value: length, `dt`, units, synthetic flag, and per series the mean, min, max, count of negative prices and count of missing prices, plus start and end timestamps when available. |
| `str(market)` | One-line summary: name, steps, timestep, days and date span, DA and RT means, and the number of negative prices if any. |

## Module-level helpers

| Function | Description |
|----------|-------------|
| `find_price_columns(columns)` | Guess the day-ahead and real-time column names using the [column detection](#column-detection) rules. Returns `None` for either when unsure. |
| `find_time_column(columns)` | Guess the timestamp column. |

# `synthetic`

Module: `pybossy.synthetic` (`from pybossy import synthetic`)

Synthetic day-ahead / real-time price days for PyBOSSy.

Generates new days of paired day-ahead (DA) and real-time (RT) prices that share the distribution, intraday shapes and DA-RT dependence of a real `EnergyMarket`, and hands them back as another `EnergyMarket`, so everything downstream (dispatch, backtests, sizing) runs on them unchanged.

## Quick start

```python
from pybossy import EnergyMarket
from pybossy.synthetic import JointSVDGenerator

ak24 = EnergyMarket.from_csv("ak_hub_2024.csv", dt=1/12)
gen = JointSVDGenerator(seed=0).fit(ak24)

year  = gen.generate(365)                          # a synthetic year
worst = gen.generate(100, quantiles=(0.9, 1.0))    # top 10% by |DA - RT|
bt    = dispatch.backtest("relaxLP", battery, ak24)
lean  = gen.generate(365, score=bt, quantiles=(0, 1/3))   # worst third by profit

dispatch.backtest("relaxLP", battery, worst)       # just another market
```

Or, in one line: `ak24.synthesize(365, seed=0)`.

## Method

This follows the EE 6120 technical approach.

**The day, not the time step, is the sample.** Day-level prices are not stationary across the hours of a day, so each day is one realization of a random vector. For day $d$, $a_d$ holds the hourly DA prices and $e_d$ the per-step errors $e_d[m] = \mathrm{DA} - \mathrm{RT}$ ($/MWh).

**Decomposition.** The errors are clipped at their 1st/99th percentiles, both blocks are centred on the mean day and scaled by their Frobenius norms, and each day becomes one row of

```math
Z = \left[\ \frac{a_d - \bar a}{s_a}\ \middle|\ \frac{e_d^c - \bar e}{s_e}\ \right], \qquad Z = U S V^\top
```

Each right singular vector pairs a DA shape with the error shape that comes with it; $c_{dk} = S_k U_{dk}$ are the day's coefficients.

**Generation.** A synthetic day takes:

1. **Coefficients** $\tilde c = c_{d^*} + \eta$ from a donor day $d^*$ drawn from the chosen stratum, plus Student-t noise ($\nu = 4$, scaled to 0.3 of each coefficient's spread). One $\tilde c$ drives both blocks, which keeps DA and RT dependent.
2. **Residual:** the part the $K$ shapes miss, taken whole from a detail day $d^\dagger$ among the donor's nearest neighbours in standardized coefficient space. Residual size grows with price level, so it must come from a similar day.
3. **Spikes:** the clipped-off spikes from the same detail day (real spikes, re-used).

```math
\tilde a = \bar a + s_a\Big(\sum_k \tilde c_k v_k^a + \varepsilon^a\Big), \qquad
\tilde e = \bar e + s_e\Big(\sum_k \tilde c_k v_k^e + \varepsilon^e\Big) + p
```

```math
\widetilde{\mathrm{RT}}[m] = \tilde a[\mathrm{hour}(m)] - \tilde e[m]
```

With no noise and $K = \operatorname{rank} Z$ the record is rebuilt exactly (see [`check_reconstruction`](#reconstruct--check_reconstruction)).

## Requirements on the input

### Timestep

Any market whose `dt` divides an hour works: 5-minute data gives 24 + 288 columns, hourly data 24 + 24. DA is taken at hourly resolution when it is held constant within each hour, as in MISO, and at full resolution otherwise. The synthetic market has the input's `dt`.

### Days

Rows must be whole calendar days. With timestamps, fitting starts at the first midnight and every day must start at midnight. A DST fold or a gap would slide the shapes against each other, so it raises (`strict_days=False` warns instead); fill the gaps or convert the timestamps to a fixed UTC offset first. Leading and trailing partial days are dropped with a warning. At least two whole days are needed, and the fitted days must have no missing prices (use `market.fill_missing()` first).

## `JointSVDGenerator`

Fit a joint SVD to a market's days and generate new days from it.

```python
JointSVDGenerator(n_components=3, clip_pct=(1.0, 99.0), noise_scale=0.3,
                  noise_df=4.0, n_neighbors=5, seed=None, strict_days=True)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_components` | `3` | $K$, the number of joint shapes kept. Small $K$ gives smoother, more idealized days; residuals are added back either way. |
| `clip_pct` | `(1.0, 99.0)` | Lower/upper percentiles at which the DA-RT error is clipped before the SVD. `None` disables clipping (spikes then dominate the shapes). |
| `noise_scale` | `0.3` | Size of the coefficient perturbation $\eta$, as a multiple of each component's coefficient standard deviation. `0` reproduces donor days. |
| `noise_df` | `4.0` | Degrees of freedom of the Student-t perturbation. Must be > 2 so it can be scaled to unit variance. |
| `n_neighbors` | `5` | The detail day is drawn from this many nearest neighbours of the donor within the stratum. `None` draws it from the whole stratum. |
| `seed` | `None` | Random seed, for reproducible output. Successive `generate` calls continue the same stream; pass `seed=` to `generate` to restart it. |
| `strict_days` | `True` | Raise when the market's days do not line up on midnight; `False` warns instead. |

Settings are validated on construction and raise `ValueError` when out of range.

### Fitting

#### `fit(market, dt=None)`

Fit to an `EnergyMarket` (or a CSV-style DataFrame). A DataFrame needs `da`/`rt` price columns as `from_csv` would find them, and `dt` (default 5 minutes). The market is kept on `self.market` for provenance and profit scores. Returns the generator, so calls chain.

#### `JointSVDGenerator.from_csv(path, dt=1/12, **kwargs)`

Build and fit a generator from a PyBOSSy-style price CSV. `dt` defaults to 5-minute data; keyword arguments are generator settings. Equivalent to `JointSVDGenerator(**kwargs).fit(EnergyMarket.from_csv(path, dt))`.

#### Fitted state

| Member | Description |
|--------|-------------|
| `fitted` | `True` once `fit` has run. Methods that need a fit raise `RuntimeError` otherwise. |
| `explained` | Fraction of the (scaled) total sum of squares per component. |
| `settings()` | The generator's settings, as recorded on every market it makes. |
| `market` | The market it was fitted to. |
| `start_step`, `n_days` | First step and number of whole days fitted. |
| `dates` | Date of each fitted day, or day indices when there are no timestamps. |
| `da`, `err` | Fitted DA (days × 24 or steps) and DA − RT error (days × steps). |
| `a_bar`, `e_bar`, `s_a`, `s_e` | Mean day and Frobenius scale for each block. |
| `U`, `s`, `Vt` | The SVD of $Z$. |
| `coeffs` | $c_{dk}$, days × K. |
| `resid` | $\varepsilon$, what the K shapes miss, days × columns. |
| `spikes` | What clipping removed, so it can be added back. |

### Choosing which days donate

#### `daily_score(score="mean_abs_error")`

One number per fitted day, used to pick a stratum. `score` is one of:

| Score | Meaning |
|-------|---------|
| `"mean_abs_error"` | Mean \|DA − RT\| over the day (DA-RT mismatch). |
| `"mean_error"` | Mean DA − RT (positive: DA above RT). |
| `"da_spread"` | Max − min DA (the arbitrage opportunity). |
| `"da_mean"` | Mean DA price. |
| `"mahalanobis"` | Sum of squared standardized coefficients over the kept components: how unusual the day is. |

It can also be an array with one value per fitted day, or a `dispatch.backtest` result over the same days, which scores each day by the real-time profit the battery made on it. The built-in names are listed in `synthetic.SCORES`.

#### `profit_score(battery, model="relaxLP", settle="rt", **options)`

Each fitted day's profit for `battery` under a dispatch `model`. Backtests the battery on exactly the fitted days (one-day blocks) and returns the real-time (`settle="rt"`) or day-ahead (`"da"`) profit per day, the score for "the worst third of profit days":

```python
lean = gen.generate(365, score=gen.profit_score(batt), quantiles=(0, 1/3))
```

`options` go to `dispatch.backtest` (`solver`, `cyclic`, ...). A backtest passed directly as a score must use the same one-day blocks, or it raises and points you here.

#### `stratum(score="mean_abs_error", quantiles=(0.0, 1.0))`

Indices of fitted days whose score lies in the given quantile band. `quantiles=(0.9, 1.0)` is the top 10% by score; `(0.25, 0.75)` the middle 50%; `(0, 1/3)` the bottom third. A stratum needs at least two days.

### Generating

#### `generate`

```python
generate(n_days, score="mean_abs_error", quantiles=(0.0, 1.0), *,
         start=None, seed=None, name=None,
         add_residual=True, add_spikes=True) -> EnergyMarket
```

`n_days` synthetic days drawn from the chosen stratum, as a market.

| Parameter | Description |
|-----------|-------------|
| `n_days` | How many days to generate. |
| `score`, `quantiles` | Which real days may donate; see `daily_score` and `stratum`. The default is every day. |
| `start` | Date of the first synthetic day (anything `np.datetime64` reads, e.g. `"2026-01-01"`). Defaults to the day after the fitted record ends; a record without timestamps gives a market without them. |
| `seed` | Restart the random stream for this call only. |
| `name` | Market name; default `"<source> (synthetic)"`. |
| `add_residual`, `add_spikes` | Add back the detail day's residual and clipped spikes. Turning them off gives the smooth K-shape days. |

> **Dates are labels.** Donors come from anywhere in the stratum, so day 1 of a synthetic year can be built on a July day. The year as a whole carries the record's seasonal mix; for a seasonal scenario, fit on that season (`market.window(...)`) or pick the stratum by a score.

**Returns** an `EnergyMarket` on the fitted market's `dt`, `n_days * steps_per_day` steps long. Its `info` records:

- `info["provenance"]`: a table naming, for every synthetic day, the donor day that supplied its coefficients and the detail day that supplied its residual and spikes.
- `info["generator"]`: the generator settings.
- `info["stratum"]`: the score, quantiles and pool size.
- `info["fitted_on"]`: the fitted record (name, source, date range, days, variance explained by the K components).
- `info["synthetic"] = True`, plus whether residuals and spikes were added.

### Checks

#### `reconstruct()` / `check_reconstruction()`

`reconstruct()` returns the fitted days rebuilt from coefficients, residuals and spikes. No noise and no resampling, so it equals the fitted window of the input market to rounding: the check that the decomposition loses nothing.

`check_reconstruction()` returns the max absolute error ($/MWh) of `reconstruct`; it should be ~1e-10.

## Validation

### `summary(market)`

The statistics used to compare a generated record with the real one: DA mean and std, RT mean, std, p1, p50 and p99, error mean, std, p1 and p99, and the hourly DA-RT correlation. Takes any market whose `dt` divides an hour. The error is DA − RT; the hourly correlation pairs each hour's DA with that hour's mean RT.

### `compare(*markets, labels=None)`

`summary` for several markets side by side, as a DataFrame. Labels default to the market names.

### `validation_table`

```python
validation_table(generator, runs=10, n_days=None, seed=0,
                 score="mean_abs_error", quantiles=(0.0, 1.0),
                 **generate_options)
```

Real statistics against the mean and spread over `runs` synthetic draws. This is the table in the technical approach: one column for the real record (the stratum's days, when a stratum is chosen), and the mean and standard deviation of each statistic across independent synthetic records of `n_days` (default: as many days as the stratum has).

## Classifier two-sample test

### `classifier_test`

```python
classifier_test(real, synthetic, *, features="summary", folds=5, l2=10.0,
                alpha=0.05, seed=0, strict_days=True) -> ClassifierTestResult
```

Can a classifier tell real days from synthetic ones? A classifier two-sample test (Lopez-Paz and Oquab, ICLR 2017).

Every whole day of each market becomes one feature vector; the larger set is randomly cut down to the size of the smaller, so chance is exactly 50%. An L2-regularized logistic regression is trained and scored by stratified `folds`-fold cross-validation, so every day is classified by a model that never saw it.

**Hypothesis.** H0: real and synthetic days come from the same distribution, so the out-of-fold accuracy is 50%. It is tested two-sided with an exact binomial test at level `alpha`.

- Accuracy significantly **above** 50% means the classifier can tell them apart.
- Accuracy significantly **below** 50% means synthetic days are near-copies of particular real days.
- Not rejecting means *this* classifier, on *these* features, found no difference; a stronger classifier or other features might.

| Parameter | Description |
|-----------|-------------|
| `real` | The real market, or a fitted `JointSVDGenerator`, in which case its fitted days are used. |
| `synthetic` | A market from `JointSVDGenerator.generate`. Must share `dt` with `real`. |
| `features` | `"summary"` (default): per-day statistics (`SUMMARY_FEATURES`), which catch differences in level, tails, smoothness and DA-RT coupling. `"day"`: the hourly DA prices and the per-step DA-RT errors (the same 24 + 288 numbers the SVD sees), which are the most sensitive to near-copies. `"both"`: all of them; with this many features the copy effect can mask a summary-level difference, so running `"summary"` and `"day"` separately is more informative. |
| `folds` | Number of cross-validation folds (at least 2). |
| `l2` | Ridge penalty on the standardized weights; larger is simpler. |
| `alpha` | Significance level of the test. |
| `seed` | Seed for subsampling and fold assignment. |

**Notes**

- Features are passed through `arcsinh` before standardizing, so a few spike days do not dominate the scaling.
- With 365 days per class, the accuracy must be outside roughly 0.46–0.54 to reject at the 5% level.
- The out-of-fold predictions share training data, so the p-value is a standard approximation rather than exact.
- It uses only numpy and the standard library, plus pandas for the feature table, so it adds no dependencies.

### `SUMMARY_FEATURES`

The per-day statistics used when `features="summary"`: DA mean, std, min and max; RT mean, std, min and max; error mean, std, min, max, p1 and p99; mean |err|; RT lag-1 correlation; and hourly DA-RT correlation.

### `ClassifierTestResult`

Outcome of `classifier_test`.

| Member | Description |
|--------|-------------|
| `accuracy` | Out-of-fold accuracy over all `n_days` tested days (half real, half synthetic). |
| `p_value` | Two-sided exact binomial p-value against 50%. |
| `verdict` | See below. |
| `reject` | `True` when `p_value < alpha`. |
| `passed` | `True` when accuracy is consistent with chance (good). |
| `fold_accuracy` | Accuracy in each fold. |
| `top_features` | DataFrame of features ranked by largest mean standardized weight; a positive weight means "larger values look synthetic". |
| `alpha`, `n_days`, `n_per_class`, `features`, `real_name`, `synthetic_name` | The test's settings and inputs. |
| `to_dict()` | Scalar results, e.g. for one row of a results CSV. |
| `str(result)` | A readable PASS/FAIL report; on a "distinguishable" result it also lists the five features the classifier leaned on most. |

| Verdict | Meaning |
|---------|---------|
| `"indistinguishable"` | Accuracy consistent with chance (the goal). |
| `"distinguishable"` | Accuracy significantly above 50%: the classifier tells synthetic from real. |
| `"too close"` | Accuracy significantly *below* 50%: synthetic days are near-copies of particular real days, so a test day's twin in the training set pulls it to the wrong label. |

# Dispatch

Package: `pybossy.Dispatch` (`from pybossy.Dispatch import dispatch, d_relaxLP`, ...)

Shared machinery and the dispatch models for PyBOSSy.

The `d_*.py` modules differ only in how they handle the **exclusivity of charge and discharge**. Everything else lives in `Dispatch/dispatch.py`: reading the battery and market, the energy balance, solver selection, result extraction, the marginal values the sizing code reads, and walking a long market day by day. A fix lands once instead of six times.

| Model | Module | How exclusivity is handled | Problem class | Default solver | Marginal values |
|-------|--------|----------------------------|---------------|----------------|-----------------|
| `relaxLP` | `d_relaxLP` | Dropped (convex relaxation) | LP | `DEFAULT_SOLVER` | ✓ |
| `robustLP` | `d_robustLP` | One signed power variable with two energy envelopes | LP | `DEFAULT_SOLVER` | ✓ | 
| `milp` | `d_milp` | One binary per interval | MILP | `DEFAULT_SOLVER` | ✗ |
| `nlp` | `d_nlp` | Complementarity $u^c_t u^d_t \le \varepsilon$ | Non-convex NLP | `ipopt` | ✗ |
| `warmNLP` | `d_warmNLP` | relaxLP solve, then nlp warm-started from it | LP → NLP | both | ✗ |
| `composite` | `d_composite` | Power plane and energy buffer (Theorem 1) | LP | `DEFAULT_SOLVER` | ✓ |

`DEFAULT_SOLVER` is `"glpk"` and `DEFAULT_NLP_SOLVER` is `"ipopt"`; see [Solvers](#solvers).

Every model handles self-discharge (`battery.rho`) and any horizon length. Every model except **composite** also handles asymmetric charge and discharge ratings (`pmin != -pmax`); composite requires a symmetric battery and raises `ValueError` otherwise (see its [assumptions](#assumptions-checked-in-composite_params)).

## Quick start

Every model takes the two PyBOSSy objects:

```python
from pybossy.Dispatch import dispatch, d_relaxLP

result = d_relaxLP.run(battery, market)               # first horizon
result = d_relaxLP.run(battery, market, start=288)    # from step 288
battery.models["relaxLP"] is result                   # attached on the way out

result = d_relaxLP.run(battery, da, rt)               # bare arrays work too

year = dispatch.backtest("relaxLP", battery, market)  # every whole day
dispatch.run_all(battery, market, days=7)             # every model, a week
dispatch.run("milp", battery, market)                 # one model by name
```

Bare arrays are wrapped into an `EnergyMarket` on the battery's timestep.

## Conventions

**Sign.** Power is signed the way the battery is: $p > 0$ charges, $p < 0$ discharges, $p_{\min} \le p \le p_{\max}$. The models still carry non-negative charge and discharge magnitudes $u^c, u^d$, because that is what the complementarity constraint needs, with $p = u^c - u^d$.

**Units.** Everything is in physical units: power in MW, energy in MWh, prices in $/MWh, time in hours. $\Delta t$ appears explicitly in the balance and the objective.

**Indexing.** Energy is indexed over $h + 1$ states and power over $h$ intervals. So $e_0 = e^{\text{init}}$ is a state rather than a traded period, and every interval pays for itself.

**Self-discharge.** Every energy balance carries $\rho$ = `battery.rho`, the fraction of stored energy retained per step: $e_{t+1} = \rho\,e_t + \Delta t(\eta_c u^c_t - u^d_t/\eta_d)$. The default $\rho = 1$ is a lossless reservoir.

**Ratings.** The charge rating $P^c$ and discharge rating $P^d$ are read separately, so an asymmetric battery needs no special handling (composite excepted). Symmetric, $P^c = P^d$, is the default.

**Horizon.** The horizon is `horizon=` or `battery.h`, in steps, and need not be a day: 12, 24 or 36 hours, on 5-minute or hourly data, all work the same way.

**Foresight.** Only day-ahead prices enter an objective. Real-time prices are used afterwards to settle the same schedule, so no real-time foresight leaks into the plan.

### Notation

| Symbol | Code | Meaning |
|--------|------|---------|
| $T = \{0,\dots,h-1\}$ | `m.T` | Power intervals |
| $S = \{0,\dots,h\}$ | `m.S` | Energy states |
| $\Delta t$ | `m.dt` | Timestep (h) |
| $\pi_t$ | `m.price[t]` | Day-ahead price of interval $t$ ($/MWh) |
| $\pi^{RT}_t$ | `win.rt[t]` | Real-time price, used only for settlement |
| $\eta_c,\ \eta_d$ | `m.eta_c`, `m.eta_d` | One-way charge / discharge efficiency |
| $\rho$ | `m.rho` | Self-discharge retention per step, `battery.rho` (1 = none) |
| $P^c$ | `m.Pmax` | Charge rating, `battery.p_charge_max` (MW) |
| $P^d$ | `m.Pdis` | Discharge rating, `battery.p_discharge_max` $= -p_{\min}$ (MW) |
| $E^{\max},\ E^{\min}$ | `m.Emax`, `m.Emin` | Energy bounds (MWh) |
| $e^{\text{init}}$ | `m.einit` | Starting energy: a parameter at `battery.einit`, or a free variable with `free_einit=True` |
| $u^c_t,\ u^d_t \ge 0$ | `m.uc`, `m.ud` | Charge / discharge power magnitudes (MW) |
| $p_t$ | `m.p` (expression), `m.pnet` (robustLP variable) | Signed net power (MW) |
| $e_s$ | `m.e` | Energy state (MWh) |

### Settlement

After any solve, `extract` settles the schedule at both prices:

```math
\text{DA profit} = \sum_{t\in T} \Delta t\,\pi_t\,(u^d_t - u^c_t),
\qquad
\text{RT profit} = \sum_{t\in T} \Delta t\,\pi^{RT}_t\,(u^d_t - u^c_t)
```

It also reports:

- `cycles`: $\Delta t \sum_t u^d_t \,/\, (E^{\max} - E^{\min})$.
- **Simultaneous operation:** the intervals where $\min(u^c_t, u^d_t) > 10^{-3}\max(P^c, P^d)$, with the energy pushed through both at once.

The threshold is small enough to catch any real simultaneous operation and large enough to ignore the NLP's complementarity slack.

---

## Common `run` parameters

Every model's `run(battery, market, rt=None, horizon=None, *, ...)` accepts these. Model-specific parameters are listed in each model's section.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `battery` | required | Supplies every spec and the horizon; receives the result. |
| `market`, `rt` | required | An `EnergyMarket`, or day-ahead and real-time arrays. |
| `horizon` | `battery.h` | Number of steps to dispatch. |
| `start` | `0` | Market step to start from. |
| `cyclic` | `True` | End the horizon at the starting energy. |
| `free_einit` | `False` | Let the optimizer choose the starting energy instead of holding it at `battery.einit`. The chosen value comes back as `result.einit`. |
| `solver` | package default | Any name `pyo.SolverFactory` accepts. |
| `executable` | `None` | Path to the solver binary, when it is not on the path. |
| `attach` | `True` | Store the result in `battery.models`. |
| `report` | `True` | Print a one-line summary. |
| `keep_model` | `True` | Keep the solved Pyomo model on `result.model`. Backtests turn it off to save memory. |

Each module also exposes `run_det = run`, the pre-package name.

---

## Models

### Relaxed LP: `relaxLP`

*Proposal section 2.1.3. Module `d_relaxLP`.*

The complementarity constraint is simply dropped, so this is a plain LP. It is fast, and it is the source of the duals the sizing algorithms read. The cost is that the solver may charge and discharge in the same interval, which no real battery can do. When that happens the modelled state of energy is a **lower bound** on the true one, so the plan risks overcharging. The result reports how many intervals were affected instead of leaving it to be discovered downstream.

Every other $u^c/u^d$ model (milp, nlp, warmNLP, composite) starts from this model, built by `dispatch.build_base`.

#### Formulation

```math
\begin{aligned}
\max_{u^c,\,u^d,\,e}\quad & \sum_{t\in T} \Delta t\,\pi_t\,\big(u^d_t - u^c_t\big) \\
\text{s.t.}\quad
& 0 \le u^c_t \le P^c && t\in T && \mathtt{C\_pcharge}\\
& 0 \le u^d_t \le P^d && t\in T && \mathtt{C\_pdischarge}\\
& u^c_t + \frac{P^c}{P^d}\,u^d_t \le P^c && t\in T && \mathtt{C\_couple}\\
& e_{t+1} = \rho\,e_t + \Delta t\left(\eta_c\,u^c_t - \frac{u^d_t}{\eta_d}\right) && t\in T && \mathtt{C\_balance}\\
& E^{\min} \le e_s \le E^{\max} && s\in S && \mathtt{C\_emin},\ \mathtt{C\_emax}\\
& e_0 = e^{\text{init}} && && \mathtt{C\_init}\\
& e_h = e^{\text{init}} && && \mathtt{C\_cyclic}
\end{aligned}
```

- **`C_couple`** is present only with `couple_power=True` (the default). It is constraint (2.23) of the proposal and valid inequality (2.11) of Prat's thesis, written so its right-hand side is the power rating. It removes no physically realizable schedule, and on a symmetric battery it reads $u^c_t + u^d_t \le P^c$.
- **`C_cyclic`** is present only with `cyclic=True`.
- **$e^{\text{init}}$** is the parameter `battery.einit`, or with `free_einit=True` an unbounded decision variable. The energy limits on $e_0$ already bound it, and keeping the limit on a constraint rather than a variable bound is what lets its dual reach the marginal values.
- **With `duals=True`** (the default) the power and energy limits are explicit constraints, named as above, so their shadow prices exist. With `duals=False` they are variable bounds and the constraint names `C_pcharge`, `C_pdischarge`, `C_emin` and `C_emax` do not exist.

#### Parameters

Model-specific, in addition to the common parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `couple_power` | `True` | Add `C_couple`. |
| `duals` | `True` | State the energy and power limits as constraints and import their shadow prices. |

#### Outputs

`result.marginal_energy` and `result.marginal_power` are filled; see [Marginal values of size](#marginal-values-of-size). With `duals=True`, `result.extras` also holds the following, all as d(profit)/d(right-hand side):

| Key | Description |
|-----|-------------|
| `dual_emax` | Per state: value of another MWh of headroom (`C_emax`). |
| `dual_emin` | Per state, from `C_emin`. |
| `dual_energy` | Per interval: value of energy in storage (`C_balance`). |
| `dual_note` | Present instead of the above if the solver returned no duals. |

#### Size terms

| Constraint | $\partial b/\partial E^{\max}$ | $\partial b/\partial P^c$ | When |
|------------|------|------|------|
| `C_emax` | $1$ | 0 | always |
| `C_emin` | $E^{\min}/E^{\max}$ | 0 | always |
| `C_pcharge` | 0 | $1$ | always |
| `C_pdischarge` | 0 | $P^d/P^c$ | always |
| `C_init`, `C_cyclic` | $e^{\text{init}}/E^{\max}$ | 0 | fixed `einit` |
| `C_couple` | 0 | $1$ | `couple_power=True` |

---

### Robust LP: `robustLP`

*Proposal section 2.1.4. Module `d_robustLP`. The formulation of Nazir and Almassalkhi (2023), thesis eq. (2.13).*

A single signed power variable with $p_{\min} \le p_t \le p_{\max}$, which is exactly the pair of bounds the battery already carries. With one variable there is nothing to charge and discharge simultaneously *with*, so exclusivity holds structurally: no binaries, no second solve, no post-hoc repair.

#### Why two state trajectories

One variable cannot carry two efficiencies. The true energy change is $\Delta t\,\eta_c\,p$ when charging ($p \ge 0$) and $\Delta t\,p/\eta_d$ when discharging ($p < 0$), which is

```math
\Delta t \cdot \min\!\left(\eta_c\,p,\ \frac{p}{\eta_d}\right) \quad \text{for every } p,
```

a concave, kinked function of $p$. A concave function can be bounded above by a line but not below, so no single linear state equation is safe in both directions. The model therefore carries two trajectories, each with the inequality pointing the safe way:

- **$U$** runs at or above the true trajectory and is held under $E^{\max}$.
- **$L$** runs at or below it and is held over $E^{\min}$.

So the schedule cannot overcharge or over-discharge whichever way the losses actually fall. $L$ is tight wherever the floor binds, which makes the lower half exact. $U$ drifts above the truth across discharge intervals. That drift is the conservatism Nazir and Almassalkhi report, and it gets worse as the efficiencies get worse.

#### Formulation

```math
\begin{aligned}
\max_{p,\,U,\,L}\quad & \sum_{t\in T} -\Delta t\,\pi_t\,p_t \\
\text{s.t.}\quad
& -P^d \le p_t \le P^c && t\in T && \mathtt{C\_pmin},\ \mathtt{C\_pmax}\\
& U_0 = e^{\text{init}}, \qquad L_0 = e^{\text{init}} && && \mathtt{C\_U0},\ \mathtt{C\_L0}\\
& U_{t+1} \ge \rho\,U_t + \Delta t\,\eta_c\,p_t && t\in T && \mathtt{C\_U\_charge}\\
& U_{t+1} \ge \rho\,U_t + \Delta t\,p_t/\eta_d && t\in T && \mathtt{C\_U\_discharge}\\
& L_{t+1} \le \rho\,L_t + \Delta t\,\eta_c\,p_t && t\in T && \mathtt{C\_L\_charge}\\
& L_{t+1} \le \rho\,L_t + \Delta t\,p_t/\eta_d && t\in T && \mathtt{C\_L\_discharge}\\
& E^{\min} \le U_s \le E^{\max} && s\in S && \mathtt{C\_U\_floor},\ \mathtt{C\_U\_cap}\\
& E^{\min} \le L_s \le E^{\max} && s\in S && \mathtt{C\_L\_floor},\ \mathtt{C\_L\_cap}\\
& L_h \ge e^{\text{init}} && && \mathtt{C\_cyclic}
\end{aligned}
```

Each pair of envelope constraints is the linear form of

```math
U_{t+1} \ge \rho\,U_t + \Delta t\,\max\!\left(\eta_c p_t,\ \tfrac{p_t}{\eta_d}\right),
\qquad
L_{t+1} \le \rho\,L_t + \Delta t\,\min\!\left(\eta_c p_t,\ \tfrac{p_t}{\eta_d}\right).
```

- **$\rho$** (`battery.rho`; `m.rho` in the model) multiplies the previous state in both envelopes and in the reported trajectory. $\rho = 1$, the default, is a lossless reservoir.
- **The cyclic condition is an inequality on the pessimistic trajectory** ($L_h \ge e^{\text{init}}$), unlike the equality in the $u^c/u^d$ models. The battery ends at least as full as it started however the losses fall. Present only with `cyclic=True`.
- **There is no `couple_power` option:** with one power variable there is nothing to couple.
- **With `duals=True`** (the default) every limit is an explicit constraint, named as above. With `duals=False` the limits are variable bounds: $p_t \in [p_{\min}, p_{\max}]$ and $U_s, L_s \in [E^{\min}, E^{\max}]$.

#### Reported trajectory

The envelopes bracket the energy the battery really holds; neither one is that energy. Once the schedule is fixed (and it is exclusive by construction here), the true trajectory is just the sign-dependent balance, recomputed by `nominal_soc(battery, p, einit)`:

```math
e_{t+1} = \rho\,e_t + \Delta t \cdot \begin{cases} \eta_c\,p_t & p_t \ge 0 \\ p_t/\eta_d & p_t < 0 \end{cases}
```

That trajectory is reported as `result.soc`. $u^c = \max(p, 0)$ and $u^d = \max(-p, 0)$ are split from $p$, which is exact here.

#### Outputs

`result.marginal_energy` and `result.marginal_power` are filled when `duals=True`. `result.extras` also holds:

| Key | Description |
|-----|-------------|
| `envelope_upper`, `envelope_lower` | $U$ and $L$ (MWh, $h+1$ states). |
| `headroom_lost` | $\max_s (U_s - e_s)$: how much usable headroom the conservatism costs at its worst point. |
| `floor_margin_lost` | $\max_s (e_s - L_s)$. |
| `soc_within_bounds` | Whether the nominal trajectory stays within $[E^{\min}, E^{\max}]$ (tolerance $10^{-6}$). |

#### Size terms

With $r = P^d/P^c$:

| Constraint | $\partial b/\partial E^{\max}$ | $\partial b/\partial P^c$ | When |
|------------|------|------|------|
| `C_U_cap`, `C_L_cap` | $1$ | 0 | always |
| `C_U_floor`, `C_L_floor` | $E^{\min}/E^{\max}$ | 0 | always |
| `C_pmax` | 0 | $1$ | always |
| `C_pmin` | 0 | $-r$ (bound is $-r P^c$) | always |
| `C_U0`, `C_L0` | $e^{\text{init}}/E^{\max}$ | 0 | fixed `einit` |
| `C_cyclic` | $e^{\text{init}}/E^{\max}$ | 0 | fixed `einit` and `cyclic` |

> **History.** Rewritten from the pre-package version, whose envelopes were `xub[t] = xub[t-1] + eta_c * y[t]` with `y = ud - uc`. That added energy on discharge and removed it on charge, so the upper envelope ran backwards. That version also kept separate `uc`/`ud` variables with no complementarity between them, so it did not prevent simultaneous charge and discharge, the one thing the formulation exists to do.

---

### Two-stage LP: `2stageLP`

*Proposal two-step method 2.* Listed in `MODEL_NAMES` so results sort correctly once it exists. There is no module yet: `model_module("2stageLP")` raises `ModelUnavailable`, and `run_all` skips it.

---

### Mixed-integer LP: `milp`

*Proposal section 2.1.2. Module `d_milp`.*

Exclusivity is enforced exactly, with one binary per interval. No simultaneous charge and discharge is possible, which makes this the reference every other model is measured against, at the price of a branch-and-bound solve.

#### Formulation

```math
\begin{aligned}
\max_{u^c,\,u^d,\,e,\,z}\quad & \sum_{t\in T} \Delta t\,\pi_t\,\big(u^d_t - u^c_t\big) \\
\text{s.t.}\quad
& 0 \le u^c_t \le P^c,\quad 0 \le u^d_t \le P^d && t\in T && \text{variable bounds}\\
& u^c_t + \frac{P^c}{P^d}\,u^d_t \le P^c && t\in T && \mathtt{C\_couple}\\
& e_{t+1} = \rho\,e_t + \Delta t\left(\eta_c\,u^c_t - \frac{u^d_t}{\eta_d}\right) && t\in T && \mathtt{C\_balance}\\
& E^{\min} \le e_s \le E^{\max} && s\in S && \text{variable bounds}\\
& e_0 = e^{\text{init}} && && \mathtt{C\_init}\\
& e_h = e^{\text{init}} && && \mathtt{C\_cyclic}\\
& u^c_t \le P^c\,z_t && t\in T && \mathtt{C\_charge\_on}\\
& u^d_t \le P^d\,(1 - z_t) && t\in T && \mathtt{C\_discharge\_on}\\
& z_t \in \{0, 1\} && t\in T &&
\end{aligned}
```

- $z_t = 1$ permits charging only; $z_t = 0$ permits discharging only.
- `C_couple` (with `couple_power=True`) and `C_cyclic` (with `cyclic=True`) are optional, as in relaxLP. Given the binaries, `C_couple` is implied, but it tightens the LP relaxation the branch-and-bound works from.
- No duals and no marginal values: a MILP has no shadow prices to read. Size with one of the LP models and use this one to check the sized battery.
- Profits should come in at or below the relaxed LP's.

#### Parameters

Model-specific, in addition to the common parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `couple_power` | `True` | Add `C_couple`. |
| `mip_gap` | `None` | Relative MIP gap, fractional (e.g. `0.001`). |
| `time_limit` | `None` | Time limit in seconds. A solve stopped by the time limit still returns its best schedule, with the gap on `result.gap`. |
| `options` | `None` | Anything else, passed to the solver verbatim. Overrides the translated `mip_gap`/`time_limit`. |

A long horizon at 5-minute resolution is a lot of binaries, and stopping at a small gap is usually the difference between seconds and minutes.

`mip_gap` and `time_limit` are translated to each solver's own option names by `solver_options(solver, mip_gap, time_limit)`. Only the matching name is sent, because passing a name a solver does not know makes most of them stop with an error. An unknown solver raises `ValueError` and asks for `options={...}` instead.

| Solver | Gap option | Time option |
|--------|-----------|-------------|
| `cplex`, `cplex_direct`, `cplex_persistent` | `mipgap` | `timelimit` |
| `gurobi`, `gurobi_direct`, `gurobi_persistent` | `MIPGap` | `TimeLimit` |
| `appsi_highs`, `highs` | `mip_rel_gap` | `time_limit` |
| `cbc` | `ratioGap` | `sec` |
| `glpk` | `mipgap` | `tmlim` (integer) |

#### Outputs

`result.extras`:

| Key | Description |
|-----|-------------|
| `binaries` | Number of binaries ($h$). |
| `charging_intervals` | $\sum_t z_t$. |

> **History.** Corrected from the pre-package version, which had `ud[t] <= -Pmin * z[t]`. Sharing $z$ across both constraints meant $z = 1$ allowed charge *and* discharge together while $z = 0$ forbade both, so the binaries enforced nothing and the model was really the relaxation with an extra useless variable.

---

### Nonlinear program: `nlp`

*Proposal section 2.1.1. Module `d_nlp`.*

The exact model, with exclusivity written as a complementarity constraint. $\varepsilon$ is a small positive number rather than zero, because interior-point solvers cannot approach an exact complementarity from the inside. The problem is non-convex, so IPOPT returns a local optimum with no global certificate. That is why the relaxed LP exists and why the MILP is the reference for exactness.

#### Formulation

```math
\begin{aligned}
\max_{u^c,\,u^d,\,e}\quad & \sum_{t\in T} \Delta t\,\pi_t\,\big(u^d_t - u^c_t\big) \\
\text{s.t.}\quad
& 0 \le u^c_t \le P^c,\quad 0 \le u^d_t \le P^d && t\in T && \text{variable bounds}\\
& u^c_t + \frac{P^c}{P^d}\,u^d_t \le P^c && t\in T && \mathtt{C\_couple}\\
& e_{t+1} = \rho\,e_t + \Delta t\left(\eta_c\,u^c_t - \frac{u^d_t}{\eta_d}\right) && t\in T && \mathtt{C\_balance}\\
& E^{\min} \le e_s \le E^{\max} && s\in S && \text{variable bounds}\\
& e_0 = e^{\text{init}} && && \mathtt{C\_init}\\
& e_h = e^{\text{init}} && && \mathtt{C\_cyclic}\\
& u^c_t\,u^d_t \le \varepsilon && t\in T && \mathtt{C\_complementarity}
\end{aligned}
```

- **$\varepsilon$** defaults to `default_epsilon(battery)` $= 10^{-6}\,P^c P^d$ (MW²; `EPSILON_REL = 1e-6`). The product $u^c u^d$ is in MW², so an absolute $\varepsilon$ tuned on one battery is meaningless on another; this one scales with the ratings.
- **`couple_power`** was commented out in the pre-package version and is on here by default, since the constraint is valid and tightens the feasible region the solver has to search.
- **Starting point.** Before the solve, `warm_start_from` gives every variable without a value the midpoint of its bounds (0 for an unbounded free $e^{\text{init}}$), so IPOPT has a defined starting point.

#### Parameters

Model-specific, in addition to the common parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `epsilon` | `default_epsilon(battery)` | Complementarity tolerance (MW²). |
| `couple_power` | `True` | Add `C_couple`. |
| `solver` | `DEFAULT_NLP_SOLVER` | Must be a nonlinear solver. |
| `options` | `None` | Override `IPOPT_OPTIONS`. |
| `tee` | `False` | Stream solver output. |

The default solver is `DEFAULT_NLP_SOLVER` (`"ipopt"`) rather than the LP one. If IPOPT is not on the path, pass `executable=...`.

#### IPOPT options

`IPOPT_OPTIONS` is tuned for this problem. The complementarity makes the constraint Jacobian nearly rank-deficient at the solution, so IPOPT needs to be told to accept a slightly infeasible but usable point rather than restoring forever.

| Option | Value |
|--------|-------|
| `required_infeasibility_reduction` | `1e-4` |
| `bound_relax_factor` | `1e-8` |
| `constr_viol_tol` | `1e-8` |
| `acceptable_tol` | `1e-3` |
| `acceptable_iter` | `5` |
| `acceptable_dual_inf_tol` | `1e-1` |
| `acceptable_constr_viol_tol` | `1e-6` |
| `hessian_approximation` | `limited-memory` |

`ipopt_options(solver, options)` merges these with any overrides; the tuned set is applied only when the solver name contains "ipopt". For Pyomo's `ipopt` executable interface every name is sent with the `OF_` prefix, which puts it in an options file instead of on the command line. The command line only takes the subset of options the AMPL interface registers (`acceptable_iter` is not among them in IPOPT 3.13, and IPOPT exits without solving), whereas the options file takes all of them, on every version.

`add_complementarity(m, epsilon)` adds `C_complementarity` to a model; warmNLP reuses it.

#### Outputs

`result.extras`:

| Key | Description |
|-----|-------------|
| `epsilon` | The tolerance used. |
| `note` | `"local optimum; non-convex, so no global guarantee"`. |

No marginal values.

---

### Warm-started NLP: `warmNLP`

*Proposal section 2.1.5, two-step method 1. Module `d_warmNLP`.*

Solve the relaxation first and keep its solution as the starting point. Then add the complementarity constraint and hand the whole thing to IPOPT. The LP solution is already optimal for a superset of the feasible region and is usually exclusive in most intervals, so the NLP starts close and converges in far fewer iterations than from a cold start.

#### Formulation

**Stage 1** is the [relaxLP problem](#formulation) with the limits as variable bounds (no duals), and the same `couple_power`, `cyclic` and `free_einit`:

```math
\begin{aligned}
(u^{c,(1)},\,u^{d,(1)},\,e^{(1)}) \in \arg\max\quad & \sum_{t\in T} \Delta t\,\pi_t\,(u^d_t - u^c_t) \\
\text{s.t.}\quad & \text{the relaxLP constraints}
\end{aligned}
```

It is solved with the LP solver. If stage 1 errors or does not return a usable solution, the run is recorded as failed (`"LP stage: ..."`).

**Stage 2** is the same model object with the complementarity constraint added, which is exactly the [nlp problem](#formulation-3):

```math
\begin{aligned}
\max\quad & \sum_{t\in T} \Delta t\,\pi_t\,(u^d_t - u^c_t) \\
\text{s.t.}\quad & \text{the relaxLP constraints} \\
& u^c_t\,u^d_t \le \varepsilon \qquad t\in T \qquad \mathtt{C\_complementarity}
\end{aligned}
```

It is solved with the NLP solver, starting from $(u^{c,(1)}, u^{d,(1)}, e^{(1)})$, with $\varepsilon$ and the IPOPT options as in nlp.

The pre-package version relied on this implicitly: Pyomo leaves the LP's values on the variables, and IPOPT reads them as its initial point. That is still what happens, but it is now explicit. Every variable is checked for a defined value before the second solve (`warm_start_from`), so a variable the LP never touched cannot hand IPOPT a `None` and silently become zero.

#### Parameters

Model-specific, in addition to the common parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `solver` | `DEFAULT_SOLVER` | LP solver for stage 1. |
| `nlp_solver` | `DEFAULT_NLP_SOLVER` | Nonlinear solver for stage 2. No single solver takes both problems. |
| `executable`, `nlp_executable` | `None` | Binary paths for each. |
| `epsilon`, `options`, `tee`, `couple_power` | | As in `nlp`. |

#### Outputs

`result.extras`:

| Key | Description |
|-----|-------------|
| `lp_solver` | Stage-1 solver. |
| `stage1_profit` | Stage-1 objective value (DA profit of the relaxed plan). |
| `stage1_simultaneous` | Stage-1 intervals with both $u^c, u^d > 10^{-9}$. |
| `stage1_seconds` | Time to the end of stage 1. |
| `epsilon` | The tolerance used. |

With `report=True` and a successful solve, a second line prints the stage-1 profit and the **exclusivity cost**, `stage1_profit - result.da_profit`. `result.solver` is the NLP solver. No marginal values.

---

### Realizable Composite Battery: `composite`

*Proposal section 2.1.8. Module `d_composite`.*

Implements Theorem 1 of Elsaadany, Almassalkhi & Tindemans, equations (16a)–(16f), with the Priority Stack Controller of their Algorithm 1 available for verification.

The relaxed LP drops complementarity and keeps $u^c + u^d \le P^c$. That is convex and fast, but the solver can charge and discharge at once to burn energy at negative prices, so the modelled state of energy is only a lower bound on the true one and the plan may be unexecutable. This model replaces that cutting plane with two conditions that make every feasible composite schedule realizable by the underlying elements under the PSC, with no binaries.

#### Fleet quantities

The battery is treated as a fleet of $n$ elements with power limits $P_i$ and capacities $E_i$.

- **Homogeneous** (the default): the nameplate is split evenly, $P_i = P^c/n$ and $E_i = E^{\max}/n$.
- **Heterogeneous:** pass `elements=[(P_i, E_i), ...]`.

```math
\alpha = \frac{P_i}{E_i}\ \ \text{(uniform across } i\text{)}, \qquad
\Delta t_{\text{ctrl}} = \frac{\Delta t}{m_{\text{ctrl}}}, \qquad
\tilde\varepsilon = \Delta t_{\text{ctrl}}\left(\eta_c\,\alpha + \frac{\alpha}{\eta_d}\right) \quad \text{(eq. 14)}
```

```math
\bar P = \sum_i P_i - \max_i P_i, \qquad E_{\text{tot}} = \sum_i E_i
```

For a homogeneous fleet, $\alpha = P^c/E^{\max}$, $\bar P = P^c(1 - 1/n)$ and $E_{\text{tot}} = E^{\max}$.

$\tilde\varepsilon$ is derived, not chosen: it follows from $\Delta t_{\text{ctrl}}$ and $\alpha$. Passing `eps_tilde` directly is supported. Since (14) is a bijection for fixed $\alpha$, the implied control step $\Delta t_{\text{ctrl}} = \tilde\varepsilon / (\eta_c\alpha + \alpha/\eta_d)$ and $m_{\text{ctrl}} = \Delta t/\Delta t_{\text{ctrl}}$ (possibly fractional) are reported back.

#### Formulation

The relaxLP base with `couple_power` **off**, since the power plane replaces the usual cutting plane, plus (16e) and (16f):

```math
\begin{aligned}
\max_{u^c,\,u^d,\,e}\quad & \sum_{t\in T} \Delta t\,\pi_t\,\big(u^d_t - u^c_t\big) \\
\text{s.t.}\quad
& 0 \le u^c_t \le P^c && t\in T && \mathtt{C\_pcharge}\\
& 0 \le u^d_t \le P^d && t\in T && \mathtt{C\_pdischarge}\\
& e_{t+1} = \rho\,e_t + \Delta t\left(\eta_c\,u^c_t - \frac{u^d_t}{\eta_d}\right) && t\in T && \mathtt{C\_balance}\\
& E^{\min} \le e_s \le E^{\max} && s\in S && \mathtt{C\_emin},\ \mathtt{C\_emax}\\
& e_0 = e^{\text{init}} && && \mathtt{C\_init}\\
& e_h = e^{\text{init}} && && \mathtt{C\_cyclic}\\
& u^c_t + u^d_t \le \bar P && t\in T && \mathtt{C\_plane}\ \text{(16e)}\\
& e_s \ge \tilde\varepsilon\,E_{\text{tot}} && s\in S && \mathtt{C\_band\_lo}\ \text{(16f)}\\
& e_s \le (1 - \tilde\varepsilon)\,E_{\text{tot}} && s\in S && \mathtt{C\_band\_hi}\ \text{(16f)}
\end{aligned}
```

- **(16e), the power plane.** Proposition 1 makes element complementarity hold without binaries.
- **(16f), the energy buffer.** It keeps the composite far enough from both rails that no individual element can hit its own energy limit. The battery's own window $[E^{\min}, E^{\max}]$ is enforced separately, so the effective band is $[e_{lo}, e_{hi}] = [\max(\tilde\varepsilon E_{\text{tot}}, E^{\min}),\ \min((1-\tilde\varepsilon)E_{\text{tot}}, E^{\max})]$.
- **`C_cyclic`** is present only with `cyclic=True`. The limits are explicit constraints with `duals=True` and variable bounds otherwise.
- **A free $e^{\text{init}}$** is confined to the band automatically, because the band applies at every state including $s = 0$. A fixed one outside $[e_{lo}, e_{hi}]$ raises `ValueError` before solving: the composite model structurally cannot start at the rails.

#### Two independent conservatism dials

- **`n_elements`** tightens only the power plane. For a homogeneous fleet the cap is $P^c(1 - 1/n)$, so the power given up is $1/n$ and vanishes as the fleet grows.
- **`m_ctrl`** (control steps per scheduling step) tightens only the energy buffer, through eq. (14). For a homogeneous fleet $\alpha$ is the battery's own ratio regardless of fleet size, so $\tilde\varepsilon$ does not depend on `n_elements`; it is set by how often the priority stack re-sorts.

#### Assumptions (checked in `composite_params`)

1. **Symmetric element power limits.** The battery must have `pmin == -pmax` (equal to a relative 1e-9, as `battery.is_symmetric` tests). An asymmetric battery raises `ValueError`, both here and in composite sizing (`epSizing.size_battery(..., model="composite")`). Use relaxLP or robustLP for an asymmetric unit.
2. **Uniform power-to-energy ratios across elements.** The paper calls this the most restrictive assumption in practice. A heterogeneous fleet must first be limited to a common $\alpha$ (the paper's Fig. 4 / eq. 17), which is not implemented here.
3. **Homogeneous efficiencies.**

**Self-discharge** ($\rho < 1$) is outside the paper. Every element loses the same fraction of its energy, which only shrinks the spread of their normalized states, so the model carries $\rho$ in its balance like the others and the priority stack applies the same decay (see below). The PSC check, not Theorem 1, is the guarantee in that case.

`composite_params` raises `ValueError` if:

- $n < 2$: at $n = 1$, (16e) gives $u^c + u^d \le 0$.
- Assumption 1 or 2 fails.
- `eps_tilde` $\le 0$.
- $\tilde\varepsilon \ge 1/2$, which leaves the band in (16f) empty. $\tilde\varepsilon$ scales as $1/m_{\text{ctrl}}$, and the error suggests an `m_ctrl` that would suffice. A high power-to-energy ratio with a coarse step is the usual cause.

#### Tie-break on the starting energy

With `free_einit=True` the value of a day is often flat over a range of starting energies, so the solver's choice is arbitrary and not reproducible between runs. With `einit_tiebreak=True` (the default), a second lexicographic solve takes the smallest optimal starting energy:

```math
\begin{aligned}
\min\quad & e^{\text{init}} \\
\text{s.t.}\quad & \text{all constraints above} \\
& \sum_{t\in T} \Delta t\,\pi_t\,(u^d_t - u^c_t) \;\ge\; V^* - 10^{-7}\max(1, |V^*|) \qquad \mathtt{einit\_lock}
\end{aligned}
```

$V^*$ is the first solve's optimum. "Smallest" is arbitrary but fixed; what is not defensible is leaving it to the solver. Duals and marginal values are read **before** this second solve, whose duals belong to a different objective. If the tie-break fails, a message says the reported `einit` is solver-dependent.

#### Fixed schedule

`fixed_schedule` pins $e_s$ to a given trajectory (length at least $h + 1$) instead of optimizing it, for evaluating one day's plan against another day's prices. In this mode `C_plane`, `C_band_lo` and `C_band_hi` are not added and duals are off. `C_init`, `C_balance`, `C_cyclic` and the ratings still apply.

#### Parameters

Model-specific, in addition to the common parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_elements` | `4` | Number of elements in a homogeneous fleet. |
| `m_ctrl` | `1` | Control steps per scheduling step. |
| `eps_tilde` | `None` | Choose $\tilde\varepsilon$ directly; overrides `m_ctrl`. |
| `elements` | `None` | Explicit fleet, a list of `(P_max_i MW, E_max_i MWh)`. |
| `einit_tiebreak` | `True` | Lexicographic second solve for a free `einit`. |
| `fixed_schedule` | `None` | Pin the energy trajectory. |
| `duals` | `True` | Explicit constraints and marginal values. |
| `verbose` | `False` | Print the derived plane and band. |

#### Outputs

`result.marginal_energy` and `result.marginal_power` are filled when duals are on and the fleet is homogeneous; they are NaN for an explicit `elements` list, which has no single way to scale. `result.extras` holds:

| Key | Description |
|-----|-------------|
| `composite_params` | Every Theorem 1 quantity (see below). Both the cutting plane and the band are derived, so both are reported alongside the profit. |
| `eps_tilde`, `cut_cap`, `band` | $\tilde\varepsilon$, $\bar P$ and $(e_{lo}, e_{hi})$. |
| `dual_energy` | Per-interval dual of `C_balance` (when duals are on). |
| `binding_plane` | Intervals where (16e) binds (slack $< 10^{-7}$). |
| `binding_band` | States at either edge of the band. |
| `band_margin_lo`, `band_margin_hi` | Closest approach to each edge (MWh). |
| `theorem1_applies` | `True`. Guaranteed realizable by Theorem 1 when the assumptions hold; `verify_realizability()` checks it numerically. |

The binding and margin keys are not computed with `fixed_schedule`.

`composite_params(battery, n_elements=4, m_ctrl=1, eps_tilde=None, elements=None, verbose=False)` returns a dict with: `n_elements`, `m_ctrl`, `homogeneous`, `eps_source` (`"derived_from_m_ctrl"` or `"chosen_directly"`), `rate` $= \eta_c\alpha + \alpha/\eta_d$, `p_el`, `e_el`, `alpha_c`, `alpha_d`, `dt`, `dt_ctrl`, `eps_tilde`, `e_total`, `p_total`, `cut_cap`, `band_lo`, `band_hi` (16f on its own), `e_lo`, `e_hi` (intersected with the battery window) and `max_init_spread_norm`.

#### Size terms

The marginals follow the sizing LP's reading of the dials: `n_elements` and `m_ctrl` are held fixed. With $\tilde\varepsilon$ derived from `m_ctrl`, the buffer is $\tilde\varepsilon E^{\max} = \Delta t_{\text{ctrl}}(\eta_c + 1/\eta_d)\,P^c$, so it moves with power, not capacity. With `eps_tilde` chosen directly, the buffer is $\tilde\varepsilon E^{\max}$ instead.

The [relaxLP terms](#size-terms) except `C_couple`, plus:

| Constraint | $\partial b/\partial E^{\max}$ | $\partial b/\partial P^c$ | When |
|------------|------|------|------|
| `C_plane` | 0 | $1 - 1/n$ | always |
| `C_band_lo` | 0 | $\Delta t_{\text{ctrl}}(\eta_c + 1/\eta_d)$ | $\tilde\varepsilon$ from `m_ctrl` |
| `C_band_hi` | $1$ | $-\Delta t_{\text{ctrl}}(\eta_c + 1/\eta_d)$ | $\tilde\varepsilon$ from `m_ctrl` |
| `C_band_lo` | $\tilde\varepsilon$ | 0 | `eps_tilde` given |
| `C_band_hi` | $1 - \tilde\varepsilon$ | 0 | `eps_tilde` given |

#### Verification: Algorithm 1

##### `priority_stack_controller(battery, uc, ud, cp, e0=None, spread_frac=1.0, soc_reference=None, einit=None)`

Algorithm 1, implemented as written rather than as one would like it. Each scheduling interval is split into $\lceil m_{\text{ctrl}} \rceil$ control steps. A fractional implied `m_ctrl` is rounded up, because a finer control step than $\tilde\varepsilon$ assumes is conservative, never optimistic.

At the start of each scheduling interval every element's energy is multiplied by $\rho$, once, exactly as the LP's balance applies it, so the element total tracks the LP trajectory. Then, at each control step:

1. Sort elements by normalized energy $E^i/E_i$ (lines 3–4).
2. Fill the charge command into the emptiest elements first, each capped at $P_i$ and the remaining command (lines 6–9).
3. Drain the discharge command from the fullest elements first, likewise (lines 10–13).
4. Update $E^i \leftarrow E^i + \Delta t_{\text{ctrl}}(\eta_c\,p^c_i - p^d_i/\eta_d)$.

It deliberately does not clamp on element energy headroom and does not force the charging and discharging sets to be disjoint. Algorithm 1 does neither: it caps only against each element's power limit and the remaining aggregate command. Element energy limits and complementarity are exactly what (16f) and (16e) are supposed to guarantee, so clamping them here would hide a failure of the conditions instead of exposing it.

- `soc_reference` is the LP's own trajectory. Passing it turns the sum of element energies into a check on the model, which is how the old interval-0 free-revenue bug was caught.
- `einit` is the composite's starting energy, default `battery.einit`; pass the solved one when it was free.
- Element starting energies default to `admissible_initial_soe`.

It returns a dict:

| Key | Description |
|-----|-------------|
| `feasible` | No complementarity, energy or unallocated violations, and tracking error $\le 10^{-6}$. |
| `aggregate_tracking_error` | Max $\lvert\sum_i E^i - e_{t+1}\rvert$ against `soc_reference`. |
| `v_complementarity`, `v_energy`, `v_unallocated` | Violation counts. |
| `worst_energy_viol`, `worst_unallocated` | Worst magnitudes. |
| `init_spread_norm`, `init_spread_ok` | Initial normalized spread, and whether it is $\le \tilde\varepsilon$. |
| `max_spread_norm`, `prop2_bound`, `prop2_holds` | Proposition 2 check: spread stays $\le \max(\text{initial spread}, \tilde\varepsilon)$. |
| `m_steps`, `eps_tilde` | Settings used. |
| `element_energy` | Element energies, $n \times (h\,m + 1)$. |

##### `admissible_initial_soe(cp, einit, spread_frac=1.0)`

Element initial energies satisfying (16b), $\sum_i E^i_0 = e_0$, and the theorem's proviso that the normalized spread is at most $\tilde\varepsilon$. `spread_frac` scales how much of that allowance is used: 1.0 is the worst admissible case, 0.0 identical elements.

##### `verify_realizability(battery, result=None, spread_frac=1.0)`

Run the PSC on a solved composite schedule and summarize. Defaults to the composite result attached to the battery. Starts the elements from the result's own `einit`, which differs from the battery's when it was solved with `free_einit`. Raises `ValueError` for an unsolved result or a backtest.

##### `sweep_dials(battery, market, rt=None, n_sweep=(2, 4, 8, 16, 32), m_sweep=(1, 2, 4, 12), check_realizability=False, **kwargs)`

Grid over the two conservatism dials. `n_elements` moves (16e) only and `m_ctrl` moves (16f) only, so a one-dimensional sweep understates how much conservatism is recoverable. Every point is an LP, so the grid is cheap.

Nothing is attached to the battery; the rows come back for a DataFrame and a heatmap. Each row holds the dials, $\tilde\varepsilon$, $\bar P$, the band, the profits, cycles, simultaneous count, binding counts, marginals and runtime, plus `realizable`, `v_energy` and `v_compl` with `check_realizability=True`. Points that raise or fail record an `error` instead. `kwargs` such as `start` or `horizon` go to `run`.

> **History.** `fix_t0` is gone. It existed to plug a free-revenue hole in the old `socRule`, where `soc[0] == Einit` left interval 0's power in the objective but in no balance. `build_base` indexes energy over $h+1$ states and power over $h$ intervals, so the hole does not exist, and pinning interval 0 would now just throw away a real trading interval. `discharge_convention` is gone too: every model now divides by $\eta_d$, so there is no legacy convention left to compare against, and Theorem 1 is stated for the physical one.

---

## Marginal values of size

The three LP models (relaxLP, robustLP, composite) report `result.marginal_energy` and `result.marginal_power`: the derivatives of the horizon's day-ahead profit $V$ with respect to $E^{\max}$ and $P^c$, in $/MWh and $/MW. These are the numbers the notes' grow/stop rule compares with the daily capex, and the sizing module reads them from here.

By the envelope theorem, applied one constraint family at a time:

```math
\frac{\partial V}{\partial E^{\max}} = \sum_{f}\ \frac{\partial b_f}{\partial E^{\max}} \sum_{c\in f} \sigma\,\lambda_c,
\qquad
\frac{\partial V}{\partial P^c} = \sum_{f}\ \frac{\partial b_f}{\partial P^c} \sum_{c\in f} \sigma\,\lambda_c
```

- $f$ ranges over constraint families (e.g. `C_emax`).
- $b_f$ is the family's constant side.
- $\lambda_c$ is the solver's dual of constraint $c$.
- $\sigma = \pm 1$ is the solver's dual sign.

**Scaling.** The derivative follows the sizing LP's scaling, so the two agree: $E^{\min}$ and a fixed $e^{\text{init}}$ stay at their fractions of $E^{\max}$, and the discharge rating stays at its ratio to the charge rating.

**Self-discharge** adds no size terms: $\rho$ multiplies state variables, not the constant sides that move with the battery's size. Its effect on the marginal values comes through the duals themselves.

**Dual sign.** Solvers disagree on the sign of a dual in a maximization, so `dual_sign(solver, executable)` calibrates $\sigma$ once per solver. It solves $\max\ x - y - 2z$ s.t. $x \le 1$, $y \ge 1$, $z = 1$, whose duals are known ($+1, -1, -2$). The result is cached. If the solver returns no duals or inconsistent ones, $\sigma$ is NaN with a warning, and the marginal values come back NaN rather than wrong.

| Function / class | Description |
|------------------|-------------|
| `SizeTerm(name, d_emax=0.0, d_pmax=0.0)` | How one constraint family's bound moves when the battery is resized. Each `d_*` module lists the terms for the constraints it builds. |
| `common_size_terms(battery, free_einit, init_names=("C_init", "C_cyclic"))` | Terms every $u^c/u^d$ model shares: energy window, ratings, fixed `einit`. |
| `size_marginals(m, terms, sign)` | `(dV/dEmax, dV/dPmax)` from the solved model's duals. Families absent from the model are skipped. NaN when the model carries no duals or the solver left any out, since a partial sum would read as a confident, wrong answer. |

## Solvers

LP and MILP models use `DEFAULT_SOLVER` (`"glpk"`) and the two nonlinear ones use `DEFAULT_NLP_SOLVER` (`"ipopt"`), unless a `solver=` argument says otherwise. Both defaults are read when a model *runs*, not when it is imported, so `dispatch.set_default_solver("appsi_highs")` changes every later call. Known to work: cplex, gurobi, appsi_highs, highs, cbc, glpk.

| Function | Description |
|----------|-------------|
| `set_default_solver(lp=None, nlp=None)` | Change the session-wide defaults; returns `(lp, nlp)` as now set. |
| `resolve_solver(solver, nonlinear=False)` | The solver a run will use: the one named, or the current default. |
| `get_solver(solver=None, executable=None, nonlinear=False)` | The named Pyomo solver, or `SolverUnavailable` saying plainly that it is missing. Solver objects are cached, since a backtest asks for the same one hundreds of times, so options are passed per solve rather than set on the shared object. |
| `available_solvers(candidates=(...))` | Which of cplex, gurobi, appsi_highs, highs, cbc, glpk and ipopt this machine can actually run. |
| `solve(opt, m, options=None, tee=False)` | `opt.solve` with per-call options, so a cached solver stays clean. |
| `solution_ok(results, m=None)` | Whether the solve left a usable solution (see below). |

`solution_ok` rules:

- Optimal, locally optimal, globally optimal or feasible always counts.
- A time, iteration or evaluation limit counts when a solution was loaded anyway: a MILP stopped at its time limit with an incumbent is a valid, if unproven, schedule.
- Infeasible, unbounded and errored solves do not count, whatever the status says.

## Inputs

| Function / class | Description |
|------------------|-------------|
| `as_market(battery, market, rt=None)` | The market a run will read, checked against the battery's timestep. Accepts an `EnergyMarket` or a `(da, rt)` pair of arrays or pandas Series. A pair is taken to be on the battery's timestep (and checked against its timestamps if it has any). A market states its own `dt`, and a disagreement with the battery raises, because it would otherwise scale every profit by the ratio, silently. |
| `prepare(battery, market, rt=None, horizon=None, start=0)` | Validate the inputs and cut out the `horizon` steps being dispatched, as a `Window`. Raises `ValueError` for a horizon under one step, a negative or out-of-range `start`, too few steps (suggesting a fix), or missing prices in the window (pointing to `market.fill_missing()`). |
| `Window` | The slice one run optimizes over: `da`, `rt`, `h`, `start`, `start_time`, `market`, and the property `stop = start + h`. |
| `check_prices(battery, da, rt, horizon=None)` | The pre-object interface: `(da, rt, h)` for the first horizon. |

## Model building blocks

The pieces `build_base` assembles, available for writing new models.

| Function | Adds |
|----------|------|
| `new_model(battery, prices, h, duals=False)` | Sets $T$, $S$; parameters $\Delta t$, $\eta_c$, $\eta_d$, $\rho$, $P^c$, $P^d$, $E^{\max}$, $E^{\min}$, $\pi_t$; the `dual` import suffix when `duals=True`. |
| `add_einit(m, battery, free_einit=False)` | `m.einit`: a parameter at `battery.einit`, or an unbounded variable. |
| `add_power_vars(m, couple_power=True, explicit_bounds=False)` | $u^c, u^d$, the expression $p_t = u^c_t - u^d_t$, `C_couple`, and `C_pcharge`/`C_pdischarge` when `explicit_bounds`. |
| `add_energy_balance(m, battery, cyclic=True, free_einit=False, explicit_bounds=False)` | $e_s$, `C_init`, `C_balance` (with $\rho$), `C_cyclic`, and `C_emax`/`C_emin` when `explicit_bounds`. |
| `add_profit_objective(m)` | `m.revenue[t]` $= \Delta t\,\pi_t(u^d_t - u^c_t)$ and the maximization objective. |
| `build_base(battery, prices, h, couple_power=True, cyclic=True, free_einit=False, duals=False, explicit_bounds=False)` | All of the above: the relaxed dispatch model. `explicit_bounds` covers both the energy and the power limits; ask for it together with `duals` whenever marginal values are wanted. |
| `warm_start_from(m)` | Fill any variable left at `None` with the midpoint of its bounds, which makes IPOPT's start point well defined. |

## Results

### `DispatchResult`

What one dispatch run produced. Lands in `battery.models[name]`.

| Field | Description |
|-------|-------------|
| `name`, `solver`, `status`, `termination`, `solved_ok` | Identity and solver outcome. |
| `horizon`, `dt` | Steps and timestep. |
| `da_profit` | Settled at the prices it optimized against ($). |
| `rt_profit` | The same dispatch settled at realized prices ($). |
| `elapsed_s` | Wall time. |
| `gap` | Optimality gap in %, $\lvert ub - lb\rvert \cdot 100 / \max(0.1, \lvert ub\rvert)$, when the solver reports both bounds. |
| `soc` | Energy (MWh, $h+1$). |
| `p_net`, `uc`, `ud` | Signed power and magnitudes (MW, $h$). |
| `revenue` | DA revenue per step ($). |
| `simultaneous`, `simultaneous_mwh` | Intervals charging and discharging at once, and the energy pushed through both. |
| `cycles` | Equivalent full cycles. |
| `einit` | Starting energy used (the optimizer's choice when free). |
| `marginal_energy`, `marginal_power` | d(DA profit)/d(Emax) in $/MWh and d(DA profit)/d(Pmax) in $/MW. LP models only; NaN elsewhere. |
| `start`, `start_time`, `market` | Where in the market the run sat. |
| `battery_specs` | `battery.to_dict()` at run time. |
| `extras` | Model-specific outputs (see each model). |
| `model` | The solved Pyomo model, if kept. |

| Member | Description |
|--------|-------------|
| `hours`, `days`, `n_blocks` (=1) | Shape. |
| `profit_per_day`, `rt_profit_per_day` | Profit scaled to a 24-hour day, for comparing unequal horizons. |
| `summary()`, `report()`, `str()` | One-line summary, plus a warning line when the schedule is not physically realizable. |
| `to_row()` | Flat dict for a comparison table or DataFrame. |

### `extract(...)` and `failed(...)`

- **`extract(...)`** pulls the solution off a solved model, settles it, computes the marginals, attaches the result and prints one line. A net-power model (robustLP) passes `p_net` and `soc` instead of reading `uc`, `ud` and `e`. Marginals come either precomputed (`marginals=`, for a model that re-solved after reading its duals) or from `size_terms` and the duals still on the model.
- **`failed(...)`** records a run that could not be solved, rather than raising, so a sweep over days or initial states can log the bad cell and carry on. Status `"error"`, NaN arrays.

### `BacktestResult`

One model dispatched over consecutive horizons of a market. It exposes the same headline attributes as `DispatchResult`, summed over the blocks, so it can sit in `battery.models` and in `compare_models` next to a single-day run. The per-block results are on `blocks`.

| Member | Description |
|--------|-------------|
| `blocks`, `n_blocks`, `n_failed`, `solved_ok` | Per-block results and failure count. |
| `hours`, `days` | Length covered. |
| `da_profit`, `rt_profit`, `profit_per_day`, `rt_profit_per_day` | Summed over the blocks that solved; check `n_failed`. |
| `simultaneous`, `simultaneous_mwh`, `cycles` | Summed. |
| `marginal_energy`, `marginal_power` | Summed over every block; NaN if any block lacks it. |
| `termination` | E.g. `"optimal x 365"` or `"3 of 365 blocks failed"`. |
| `p_net` | Signed power over the whole backtest (concatenated). |
| `soc` | One row of $h+1$ states per block. |
| `einit` | Starting energy of each block, which is what the initial-SOC study reads. |
| `to_frame()` | One row per block, as a DataFrame. |
| `summary()`, `report()`, `to_row()` | As for `DispatchResult`. |

## Running models

### `run(model, battery, market, rt=None, **options)`

Run one model by name: `dispatch.run("milp", battery, market)`.

### `backtest`

```python
backtest(model, battery, market, rt=None, *, days=None, blocks=None, start=0,
         horizon=None, carry_soc=None, attach=True, report=True,
         progress=False, **options) -> BacktestResult
```

Dispatch `model` over consecutive horizons of `market`. The market is cut into whole blocks of `horizon` steps (default `battery.h`, normally a day) from `start`, and each block is solved on its own. This is how a battery that re-plans every day operates, and how the sizing LP treats the same data. Each block sees only its own day-ahead prices; nothing looks past the end of a block.

- **`days` or `blocks`** (not both) limits how much of the market is used; the default is all of it. A leftover partial block is dropped.
- **`carry_soc`** starts each block where the last one ended, by running the next block on `battery.resize(einit=end)` with the end energy clipped to the battery window. It defaults to on when `cyclic=False` is passed (otherwise every day would restart from the same `einit` however the previous one finished), stays off with `free_einit=True`, and changes nothing under the default `cyclic=True`. After a failed block, the next starts from the last successful end.
- **Everything else** (`solver`, `free_einit`, `n_elements`, ...) goes to the model's `run`. A block that fails is recorded and the walk goes on; `n_failed` and the summary say so.
- **`progress=True`** (or an integer interval) prints a line every so many blocks.

The result is attached under the model's name, replacing any single-horizon result for that model.

### `run_all`

```python
run_all(battery, market, rt=None, *, models=MODEL_NAMES, days=None, start=0,
        horizon=None, solver=None, nlp_solver=None, model_options=None,
        skip_unavailable=True, **common) -> dict
```

Run each model in turn on the same battery and market, then print `battery.compare_models()`.

- **`days=None`:** each model solves one horizon from `start`. With `days` set, each is backtested over that many days.
- **`solver`** goes to the LP and MILP models and the first stage of `warmNLP`. **`nlp_solver`** goes to `nlp` and the second stage of `warmNLP`.
- **`common`** keyword arguments go to every model whose `run` accepts them (`cyclic`, `free_einit`, ...); a warning lists any that no model accepted. **`model_options`** holds per-model ones, e.g. `{"milp": {"mip_gap": 1e-3}, "composite": {"n_elements": 8}}`.
- **`skip_unavailable`:** a model whose solver or module is missing is noted and skipped.

Returns `battery.models`.

## Model lookup

| Name | Description |
|------|-------------|
| `MODEL_NAMES` | `("relaxLP", "robustLP", "2stageLP", "milp", "nlp", "warmNLP", "composite")`, in proposal order. |
| `LP_MODELS` | `("relaxLP", "robustLP", "composite")`: models whose duals give marginal values, and so can drive sizing. |
| `ALIASES` | Friendlier spellings accepted anywhere a model name is: `relaxed`, `relax`, `robust`, `mip`, `warm`, `rcb`, and lower-case forms. |
| `canonical_name(name)` | `"relaxed"` → `"relaxLP"`; canonical names pass through; unknown names raise `ValueError`. |
| `model_module(model)` | The `d_*` module for a model name (or the module itself). Raises `ModelUnavailable` when the module does not exist yet. |
| `SolverUnavailable` | `RuntimeError` for a solver that is not installed or not on the path. |
| `ModelUnavailable` | `ImportError` for a model name with no `d_*` module. |

# `epSizing`

Module: `pybossy.epSizing` (`from pybossy import epSizing`, or `pybossy.sizing`)

Energy and power sizing (proposal sections 2.2.1 and 3.2.1).

Given a starting battery and a market, `epSizing` chooses the energy capacity $E^{\max}$ and the power rating $P^c$ that maximise day-ahead arbitrage profit less capital cost. It does this with **one linear program** that dispatches the battery and sizes it at the same time, rather than by iterating the grow/stop rule. It also runs the chosen dispatch model before and after, so the rule can be checked by hand against the answer.

## Quick start

```python
from pybossy import Battery, EnergyMarket, epSizing

market = EnergyMarket.from_csv("ak_hub_2025.csv", dt=1/12)
batt = Battery.from_duration(pmax=10, duration=2)

result = epSizing.size_battery(batt, market)
result = epSizing.size_battery(batt, market, model="robust",
                               cost_per_kwh=150, cost_per_kw=400, years=15)
batt = result.battery        # the resized battery

epSizing.size_battery(batt, market, pmax_bounds=(10, 10))   # size energy, power fixed
epSizing.size_battery(batt, market, emax_bounds=(40, 40))   # size power, energy fixed
epSizing.size_battery(batt, market, duration=2)             # verdict on a 2-hour battery
epSizing.compare_models(batt, market)                       # all three models side by side
```

Bare `da`/`rt` arrays or Series work in place of the market (`size_battery(batt, da, rt)`) and are checked the same way.

## Workflow

One call to `size_battery` runs the left-hand side of the PyBOSSy workflow diagram:

1. **Initial run.** Backtest the battery as specified with the chosen model's `d_*` dispatch module (`dispatch.backtest`), over exactly the blocks the sizing LP will use, and read the grow/stop test off its [marginal values](#marginal-values-of-size). Kept on `result.before`.
2. **Sizing.** Solve the joint dispatch-and-sizing LP (below) against the day-ahead prices, which is where the schedule is committed.
3. **Check run.** Backtest the resized battery the same way. Its day-ahead profit must equal the sizing LP's gross profit, because the two are the same model at the same size; `result.extras["check_gap"]` reports any difference and the summary warns if it exceeds $10^{-5}$ of the gross profit. At an interior optimum the grow/stop test should now balance. Kept on `result.after`, and attached to `result.battery.models` like any other backtest.
4. **Finite-difference marginals** (`compute_marginals=True`). Four more backtests at sizes nudged by ±1 % give the value of the last and the next unit of energy and power, the bracket the rule is checked against.

`run_dispatch=False` skips steps 1 and 3, and `compute_marginals=False` skips step 4; turn both off inside a sweep, since each is one LP per block.

## Sizing models

| `model` | Dispatch module | Notes |
|---------|-----------------|-------|
| `"relaxed"` (default) | `d_relaxLP` | Overstates what a battery earns, so it **oversizes**. |
| `"robust"` | `d_robustLP` | Conservative: the upper envelope drifts above the true state on discharge. |
| `"composite"` | `d_composite` | Conservative in a different way (power plane and energy buffer). **Symmetric batteries only**: an asymmetric one raises `ValueError`. |

The internal names (`"relaxLP"`, `"robustLP"`) are accepted too. The choice matters more for sizing than for dispatch, and the spread between the three is a more honest answer than any one of them; see [`compare_models`](#compare_models).

## The sizing LP

### Data and decisions

A long price series is cut into $B$ blocks of $h$ steps (`block_steps`, default `battery.h`), indexed $b \in \mathcal B$. Every block is dispatched independently, but all share **one** $E^{\max}$ and **one** $P^c$. Any remainder shorter than a block is dropped. The sample covers

```math
N = \frac{B\,h\,\Delta t}{24}\ \text{days}.
```

The battery's other specs are held at their *proportions*, so they scale with the size being chosen:

| Symbol | Meaning | From the starting battery |
|--------|---------|---------------------------|
| $m$ | Floor as a fraction of capacity | `emin / emax` |
| $f$ | Starting (and, when cyclic, ending) energy as a fraction of capacity, held fixed | `einit / emax` |
| $r$ | Discharge rating over charge rating | `battery.ratio` |
| $\rho$ | Self-discharge retention per step | `battery.rho` |
| $\eta_c,\ \eta_d$ | Efficiencies | `eta_c`, `eta_d` |

The decisions are the two sizes $E^{\max}$ and $P^c$ (written `Emax`, `Pmax` in the model) and, per block, the dispatch variables of the chosen model.

### Formulation (relaxed)

```math
\begin{aligned}
\max\quad & \sum_{b\in\mathcal B}\sum_{t\in T} \Delta t\,\pi_{bt}\,\big(u^d_{bt} - u^c_{bt}\big) \;-\; N\big(D_E\,E^{\max} + D_P\,P^c\big) \\
\text{s.t.}\quad
& u^c_{bt} + u^d_{bt}/r \le P^c && \mathtt{C\_couple}\\
& e_{b,t+1} = \rho\,e_{bt} + \Delta t\left(\eta_c\,u^c_{bt} - \frac{u^d_{bt}}{\eta_d}\right) && \mathtt{C\_balance}\\
& m\,E^{\max} \le e_{bs} \le E^{\max} && \mathtt{C\_emin},\ \mathtt{C\_emax}\\
& e_{b0} = f\,E^{\max} && \mathtt{C\_init}\\
& e_{bh} = f\,E^{\max} && \mathtt{C\_cyclic}\\
& \underline E \le E^{\max} \le \overline E,\qquad \underline P \le P^c \le \overline P && \text{variable bounds}\\
& u^c_{bt},\ u^d_{bt},\ e_{bs} \ge 0
\end{aligned}
```

- $u^c \le P^c$ and $u^d \le r P^c$ are not stated: with $u^c, u^d \ge 0$ they are implied by `C_couple`, and leaving them out takes a third of the rows off a year-long LP.
- `C_emin` is built only when $m > 0$; otherwise $e \ge 0$ is already the domain.
- `C_cyclic` is present only with `cyclic=True`.
- The starting energy is always $f E^{\max}$, the same fraction in every block. It is an operating choice rather than a size, so sizing does not optimise it; choose $f$ with [`horizon_optimization`](#horizon_optimization), together with the horizon (`optimize_horizon_einit`) or on its own at a fixed horizon (`optimize_einit`), which rank candidates on real-time profit, and size the battery that comes back.
- $D_E$ and $D_P$ are the daily capital costs; see [Capex](#capex).

Everything that was a fixed limit in the dispatch model is a multiple of a decision variable here, which is what keeps the problem linear. At fixed sizes the LP separates into one dispatch per block, which is what the check run confirms.

### Robust variant

One signed power variable per step and two envelopes, as in [robustLP](#robust-lp-robustlp). The $u^c/u^d$ rows above are replaced by

```math
\begin{aligned}
& -r\,P^c \le p_{bt} \le P^c && \mathtt{C\_pmin},\ \mathtt{C\_pmax}\\
& U_{b0} = f\,E^{\max},\qquad U_{bs} \le E^{\max},\qquad U_{bs} \ge 0 && \mathtt{C\_U0},\ \mathtt{C\_U\_cap}\\
& U_{b,t+1} \ge \rho\,U_{bt} + \Delta t\,\eta_c\,p_{bt},\qquad U_{b,t+1} \ge \rho\,U_{bt} + \Delta t\,p_{bt}/\eta_d && \mathtt{C\_U\_c},\ \mathtt{C\_U\_d}\\
& e_{b,t+1} \le \rho\,e_{bt} + \Delta t\,\eta_c\,p_{bt},\qquad e_{b,t+1} \le \rho\,e_{bt} + \Delta t\,p_{bt}/\eta_d && \mathtt{C\_e\_c},\ \mathtt{C\_e\_d}
\end{aligned}
```

with revenue $-\Delta t\,\pi_{bt}\,p_{bt}$. Here $e$ is the pessimistic trajectory (robustLP's $L$) and keeps the energy limits, `C_init` and `C_cyclic` above. robustLP's floor on $U$ is implied ($U$ starts with $L$ and never falls below it), so it is left out.

### Composite variant

The relaxed model with `C_couple` replaced by (16e) and the (16f) band. With `n_elements` $= n$ and `m_ctrl` held fixed, the buffer $\tilde\varepsilon E^{\max}$ has $\tilde\varepsilon \propto P^c/E^{\max}$, so $E^{\max}$ cancels and the buffer is a fixed quantity of energy set by power alone:

```math
k = \frac{\Delta t}{m_{\text{ctrl}}}\left(\eta_c + \frac{1}{\eta_d}\right), \qquad \text{buffer} = k\,P^c .
```

```math
\begin{aligned}
& u^c_{bt} + u^d_{bt} \le \left(1 - \tfrac1n\right) P^c && \mathtt{C\_plane}\\
& k\,P^c \le e_{bs} \le E^{\max} - k\,P^c && \mathtt{C\_band\_lo},\ \mathtt{C\_band\_hi}\\
& 2\,k\,P^c \le E^{\max} && \mathtt{C\_eps\_half}\ (\tilde\varepsilon \le 1/2)
\end{aligned}
```

All of it stays linear. Like the dispatch model, the composite sizing LP needs a symmetric battery (`pmin == -pmax`, to a relative 1e-9) and raises `ValueError` otherwise; `n_elements` must be at least 2.

### Fixed duration

`duration=d` adds one more linear constraint: usable energy equals $d$ hours at the full discharge rating, which is how `Battery.duration` is defined.

```math
(1 - m)\,E^{\max} = d\,r\,P^c \qquad \mathtt{C\_duration}
```

This pins the ratio and leaves the scale, which is exactly the part with no interior optimum (see [below](#what-the-lp-decides-and-what-it-cannot)), so the answer always sits on a bound. Read it as a **verdict** on whether a battery of that duration clears its capex here, and size it by choosing the bound:

```python
epSizing.size_battery(batt, market, duration=2)                       # verdict
epSizing.size_battery(batt, market, duration=2, pmax_bounds=(50, 50)) # 50 MW / 2 h
```

Give one of `emax_bounds`/`pmax_bounds` and the other is derived through $E^{\max} = k_d P^c$, $k_d = d\,r/(1-m)$; give both and the line must cross the box, or a `ValueError` says which bound to widen.

## The marginal rule

The rule in the notes is marginal: capacity is worth adding while the value of one more MWh, per day, beats its daily cost $D_E$, and likewise one more MW against $D_P$. That rule is the stationarity condition of the sizing LP in $E^{\max}$ and $P^c$, which is why one solve replaces the loop.

The value of one more MWh is **not** the sum of the energy-cap duals alone. Because the floor, the starting energy and the ending energy all scale with $E^{\max}$, the derivative of the profit $V$ (with $\bar\nu$ and $\underline\nu$ the duals of the cap and the floor and $\mu$ the energy-balance duals, summed over every block and state) is

```math
\frac{\partial V}{\partial E^{\max}} = (1 - f)\sum \bar\nu \;+\; (f - m)\sum \underline\nu \;-\; f\,(1-\rho)\sum \mu ,
```

which reduces to $\sum\bar\nu$ only for a battery that starts empty with no floor and no self-discharge. The marginal value of power is the sum of the power-limit duals. At an interior answer

```math
\frac{\partial V}{\partial E^{\max}} = N\,D_E, \qquad \frac{\partial V}{\partial P^c} = N\,D_P :
```

grow while the marginal value beats the marginal cost, stop when it doesn't. The full derivation is in the dual appendix.

The profit is piecewise linear in size, so the optimum usually sits on a kink, where the derivative from the left (the value of the last unit installed) and from the right (the next unit) differ. The rule then says the daily cost must lie **between** them, which is what [`brackets_cost`](#sizingresult) checks.

## What the LP decides, and what it cannot

A price-taking battery's arbitrage profit is exactly linear in its size: double $E^{\max}$ and $P^c$ together and the revenue doubles, because nothing in the model reacts to how big the battery is. Capex is linear too, so the objective is linear along every ray from the origin, and the **scale has no interior optimum**. If a MW-and-MWh of capacity pays for itself, more of it pays more, and the answer runs to whatever upper bound it is given; if it doesn't, it runs to the lower bound. (In dual terms: every right-hand side of the LP is zero except the size bounds, so at an interior answer the net value is exactly zero.)

So what sizing determines is the **ratio** (the duration, hours of storage per MW) plus a verdict on whether the project clears its capex at all. A result on a bound should be read as "this ratio, and bigger" rather than as a recommended nameplate, and the summary says so when it happens.

Fixing one side reproduces the workflow diagram's two steps, and each of those *does* have an interior optimum, because once power is capped, capacity has diminishing returns (and vice versa):

```python
epSizing.size_battery(batt, market, pmax_bounds=(p, p))   # energy
epSizing.size_battery(batt, market, emax_bounds=(e, e))   # power
```

## Capex

The installed cost $C$ ($/kWh for energy, $/kW for power) is turned into a daily cost per MWh or MW by the capital recovery factor at annual discount rate $r_d$ over $Y$ years:

```math
D = \frac{1000\,C\cdot\mathrm{CRF}(r_d, Y)}{365}, \qquad
\mathrm{CRF}(r_d, Y) = \frac{r_d\,(1+r_d)^Y}{(1+r_d)^Y - 1}.
```

$\mathrm{CRF}$ is the level annual payment that repays one dollar; at $r_d = 0$ (the default) it is $1/Y$, the notes' straight-line $D = 1000\,C/(365\,Y)$. The factor 1000 converts $/kWh to $/MWh (and $/kW to $/MW). No inflation and no degradation. Capex is charged once per day covered, $N(D_E E^{\max} + D_P P^c)$.

| Function | Description |
|----------|-------------|
| `capital_recovery_factor(discount_rate, years)` | $\mathrm{CRF}$ above. Raises `ValueError` for `years <= 0` or a negative rate. |
| `daily_capex(cost_per_kwh_or_kw, years=10, discount_rate=0)` | $D$ above, in $/MWh/day or $/MW/day. Raises `ValueError` for a negative cost. |

## Sizing over more than one day

Each block is dispatched on its own and all blocks share the sizes, with capex charged once per day covered. The dispatch runs in the initial and check runs use the same blocks (and, with `cyclic=False`, start every block at $f E^{\max}$ exactly as the LP does, rather than carrying the end state forward). To size on part of the data, slice the market first, e.g. `market.window(0, 90 * 288)` for the first 90 days of 5-minute data.

The answer is neither the mean nor the median of per-day sizes. It is the one size that maximises total profit less total capex over every block at once, so at an interior optimum the *average* marginal value per day equals the daily capex: good days and bad days are weighed by what they earn, not by the size each would have picked alone.

`per_horizon=True` (or `per_horizon_csv="path.csv"`) also sizes every block on its own, one small LP each, and keeps one row per block next to how that block fared at the joint size. This is a diagnostic of how much the answer moves from day to day, not an input to the joint answer. With both sizes free, each block's scale runs to a bound like the joint one does, so pin one side (or read only the `duration` column) for numbers worth comparing.

## What carries over to the sized battery

`result.battery` is a resized copy of the input; the input is not modified. Efficiencies, timestep, horizon and self-discharge (`rho`) are kept. `emin` and `einit` are held at their fractions of `emax`, in the LP and on the returned battery alike, and the discharge rating at its ratio to the charge rating, so a reserve floor, a starting state of charge and an asymmetric inverter all survive a resize.

## `size_battery`

```python
size_battery(battery, market, rt=None, *, model="relaxed",
             cost_per_kwh=125, cost_per_kw=500, years=10, discount_rate=0,
             emax_bounds=None, pmax_bounds=None, block_steps=None,
             cyclic=True, n_elements=4, m_ctrl=1,
             duration=None, compute_marginals=True, run_dispatch=True,
             per_horizon=False, per_horizon_csv=None,
             solver=None, executable=None, report=True) -> SizingResult
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `battery` | required | The starting point. Its efficiencies, timestep, horizon, self-discharge and its `emin`/`einit` *fractions* and discharge/charge ratio are kept; `emax` and `pmax` are what get decided. The horizon and the `einit` fraction are inputs here; choose them first with `optimize_horizon_einit`, or `einit` alone with `optimize_einit`. |
| `market`, `rt` | required | An `EnergyMarket` on the battery's timestep, or day-ahead and real-time series. The sizing LP runs on day-ahead prices; the dispatch runs settle at both. Missing prices anywhere raise `ValueError` before any solve (use `market.fill_missing()`). |
| `model` | `"relaxed"` | `"relaxed"`, `"robust"` or `"composite"`; see [Sizing models](#sizing-models). |
| `cost_per_kwh` | `125` | Installed energy cost, $/kWh. The proposal's figure. |
| `cost_per_kw` | `500` | Installed power (inverter) cost, $/kW. A rough figure that wants better sourcing. |
| `years` | `10` | Years to recover the whole project's capex. |
| `discount_rate` | `0` | Annual rate for annualising capex (0.07 = 7 %); `0` is straight-line. |
| `emax_bounds`, `pmax_bounds` | a third to three times the current value | `(low, high)` in MWh and MW. Pin one to `(x, x)` to size the other alone. The lower bound must be positive and the pair not inverted. |
| `block_steps` | `battery.h` | Block length for the sizing LP and the dispatch runs. At least one whole block of prices is needed. |
| `cyclic` | `True` | End every block at its starting energy. |
| `n_elements`, `m_ctrl` | `4`, `1` | The composite model's dials; ignored by the other two. |
| `duration` | `None` | Hold the answer to this many hours of usable energy at full discharge; see [Fixed duration](#fixed-duration). |
| `compute_marginals` | `True` | Finite-difference marginals at the answer: four extra backtests at sizes nudged by ±1 %. |
| `run_dispatch` | `True` | The initial and check backtests. |
| `per_horizon`, `per_horizon_csv` | `False`, `None` | Also size every block on its own; with a path, also write the rows to that CSV. |
| `solver`, `executable` | `dispatch.DEFAULT_SOLVER` | LP solver for everything. |
| `report` | `True` | Print the summary. |

The LP is built before anything is solved, so bad bounds, an impossible duration or an unsupported battery fail fast. A solve that does not finish returns a `SizingResult` with `solved_ok=False`, NaN sizes and profits, and the termination message.

## `SizingResult`

What the sizing LP decided, and the marginal numbers behind it.

| Field | Description |
|-------|-------------|
| `model`, `solver`, `solved_ok`, `termination`, `elapsed_s` | Identity and solver outcome. |
| `battery` | The resized copy of the input (the input itself if the solve failed). |
| `emax`, `pmax` | The sized capacity (MWh) and charge rating (MW). |
| `emax_before`, `pmax_before` | The starting battery's. |
| `gross_profit` | DA arbitrage revenue over the sample ($). |
| `capex` | Capex charged over the same sample ($). |
| `net_value` | The objective, `gross_profit - capex`. |
| `days`, `blocks`, `horizon` | $N$, $B$ and $h$. |
| `cost_per_kwh`, `cost_per_kw`, `years`, `discount_rate` | What was passed in. |
| `cost_energy`, `cost_power` | $D_E$ ($/MWh/day) and $D_P$ ($/MW/day). |
| `marginal_energy`, `marginal_power` | Finite-difference value of the last unit installed, $/unit/day (NaN without `compute_marginals`). |
| `emax_bounds`, `pmax_bounds` | The bounds actually used. |
| `emax_at_bound`, `pmax_at_bound` | `"lower"`, `"upper"` or `None`. A pinned size (equal bounds) is `None`: it was fixed on purpose, not stopped by a limit. |
| `duration_fixed` | The `duration` passed, or `None`. |
| `before`, `after` | The initial and check runs, as [`MarginalTest`](#marginaltest)s (`None` with `run_dispatch=False`). |
| `per_horizon` | Per-block rows, or `None`. |
| `market` | The market's name. |
| `extras` | See below. |
| `pyomo_model` | The solved sizing LP. |

| Member | Description |
|--------|-------------|
| `duration` | Hours of discharge at the sized power (`battery.duration`). |
| `profit_per_day` | `gross_profit / days`. |
| `scale_unbounded` | `"grow"` when both sizes sit on their upper bounds (this clears capex and wants to be bigger), `"shrink"` when both sit on their lower bounds (it does not clear capex at any scale), else `None`. Either way the nameplate is the bounds', not the market's. |
| `brackets_cost()` | `{"energy": ..., "power": ...}`: `True` when the daily cost lies between the next and the last unit's value (the rule satisfied exactly), `False` when the answer is on a bound instead, `None` for a pinned size, missing marginals, or a fixed duration (sizes then move together, so neither one's rule describes the optimum). |
| `summary()`, `report()`, `str()` | The readable report: sizes and duration, capex rates, net value per day, the marginal brackets against cost, the initial and check runs, a per-horizon digest, a warning if `check_gap` is large, and a plain-language reading of any bound the answer hit. |
| `per_horizon_frame()` | The per-block rows as a DataFrame. Raises if `per_horizon` was not requested. |
| `per_horizon_to_csv(path, **to_csv_kwargs)` | Write them to `path`; returns the path. |

`extras`:

| Key | Description |
|-----|-------------|
| `energy_left`, `energy_right`, `power_left`, `power_right` | Finite-difference derivatives of DA profit, $/unit/day: `_left` is the last unit installed, `_right` the next. Each point is a backtest at a size nudged by 1 %, with `emin`, `einit` and the discharge rating scaled as in the LP. |
| `check_gap` | Check run's DA profit minus the sizing LP's gross profit ($); should be ~0. |
| `duration_before` | The starting battery's duration. |
| `einit` | Starting energy of the first block in the LP. |
| `lp_solve_s` | Time spent in the sizing LP solve. |
| `internal_model` | `"relaxLP"`, `"robustLP"` or `"composite"`. |

Per-horizon rows hold `block`, `start_step`, `start_time`, `days`, the block's own `emax`, `pmax`, `duration`, `emax_at_bound`, `pmax_at_bound`, `gross_profit`, `capex`, `net_value`, `solved_ok` and `termination`, and, when the check run was made, `joint_da_profit`, `joint_rt_profit` and `joint_net_value` for that block at the joint size.

## `MarginalTest`

The notes' grow/stop test at one battery size, from a dispatch backtest (the initial and check runs).

| Member | Description |
|--------|-------------|
| `emax`, `pmax`, `days` | The size tested and the days covered. |
| `da_profit_per_day`, `rt_profit_per_day` | Backtest profit per day at DA and RT prices. |
| `marginal_energy`, `marginal_power` | Value of one more MWh and one more MW per day, read off the dispatch model's duals (see [Marginal values of size](#marginal-values-of-size)). They include the parts of the derivative that run through `emin`, `einit` and the discharge rating, so they are a supergradient of the same value function the sizing LP maximises: at the sized battery they fall inside the finite-difference bracket. |
| `cost_energy`, `cost_power` | $D_E$ and $D_P$. |
| `grow_energy`, `grow_power` | `True` (grow) when the marginal value is at least the daily cost, `False` (stop) otherwise, `None` when the marginal is NaN. |
| `dispatch` | The underlying `BacktestResult`. |
| `summary(label)` | A short report: profits per day, then each marginal against its cost with the verdict. |

## `compare_models`

```python
compare_models(battery, market, rt=None, *,
               models=("relaxed", "robust", "composite"),
               report=True, **kwargs) -> list[SizingResult]
```

Size the same battery under each linear model and show the spread. Takes the same arguments as `size_battery` (costs, years, bounds and so on go through `kwargs`). The relaxation overstates profit and so oversizes; the robust and composite models are conservative in different ways, and the range between them is the honest answer. A model that cannot run (for example composite on an asymmetric battery, or a missing solver) is printed as skipped and the rest go ahead. With `report=True` a table of MW, MWh, hours and net $/day follows.

## Module constants

| Name | Value | Meaning |
|------|-------|---------|
| `DEFAULT_ENERGY_COST_PER_KWH` | `125.0` | Installed energy cost, $/kWh. |
| `DEFAULT_POWER_COST_PER_KW` | `500.0` | Installed power cost, $/kW. |
| `DEFAULT_YEARS` | `10.0` | Capex recovery period. |
| `DEFAULT_DISCOUNT_RATE` | `0.0` | Annual discount rate. |
| `DEFAULT_BOUND_FACTORS` | `(1/3, 3)` | Default bounds as multiples of the starting size. |
| `MODELS` | `{"relaxed": "relaxLP", "robust": "robustLP", "composite": "composite"}` | Public model names and the dispatch module behind each. |
| `DEFAULT_MODEL` | `"relaxed"` | |

# `horizon_optimization`

Module: `pybossy.horizon_optimization`

Choose the dispatch horizon, the starting energy, or both.

The package dispatches in consecutive horizons of `battery.h` steps, each starting at `battery.einit` and, being cyclic, returning to it. This module asks which horizon length and which starting energy, inside the window an operator can actually see, earn the most **real-time** profit over a market's price history. Both are operating choices rather than sizes, so they live here and not in [`epSizing`](#epsizing).

| Function | Searches | Default candidates |
|----------|----------|--------------------|
| [`optimize_horizon`](#optimize_horizon) | Horizon only, at the battery's `einit` | 24, 25, …, 36 h |
| [`optimize_einit`](#optimize_einit) | Starting energy only, at the battery's horizon | SOC 10, 20, …, 90 % |
| [`optimize_horizon_einit`](#optimize_horizon_einit) | Both together | 24, 25, …, 36 h × SOC 10, 30, 50, 70, 90 % |

The battery's own SOC is always added to the candidates.

## Quick start

```python
from pybossy.horizon_optimization import (optimize_horizon, optimize_einit,
                                          optimize_horizon_einit)

search = optimize_horizon(battery, market)                  # horizon only
search = optimize_horizon(battery, market, min_hours=24, max_hours=48,
                          step_hours=0.5, solver="appsi_highs")
search.best_hours, search.best_battery

search = optimize_einit(battery, market)                    # einit only, one-day horizon
search.best_soc, search.best_einit, search.best_battery

search = optimize_horizon_einit(battery, market)            # both, every pair
search = optimize_horizon_einit(battery, market, method="alternate")
search.table()                                              # RT profit, horizons x SOC
```

A full sweep is one backtest per candidate, minutes each at 5-minute resolution, so `cache_dir=` keeps every finished candidate on disk and a rerun picks up where it stopped.

## How a candidate is scored

Each candidate is a full [`dispatch.backtest`](#backtest) of the chosen model (`relaxLP` by default), so the plan is made on day-ahead prices only, with no foresight of real-time prices, and the result is settled at real-time prices. Candidates are ranked on that real-time profit alone.

**Every candidate covers the whole market.** `backtest` walks whole blocks and drops any remainder, so the leftover steps are dispatched here as one final, shorter horizon (still cyclic), and every candidate is scored on exactly the same prices.

**The horizons must be cyclic, and `einit` fixed per candidate.** `cyclic=False` and `free_einit=True` raise `ValueError`: the starting energy is something these searches choose, not something each horizon may pick for itself.

### Flat delivery of the day-ahead plan

Day-ahead prices are hourly, but the battery may plan on a finer grid (5-minute steps). Inside an hour every step has the same day-ahead price, so the LP has many equally optimal ways to place the hour's energy, and which one the solver returns depends on the solver and the formulation. Real-time prices move inside the hour, so those tied plans settle differently: on the 2025 Arkansas hub data the same 24-hour relaxLP backtest settled anywhere from \$233k to \$239k depending only on solver options, a spread as large as the horizon effect being measured.

With `flat_delivery=True` (the default) each interval of constant day-ahead price within a horizon is delivered at its average power, which is how a day-ahead award is actually scheduled. That schedule earns the same day-ahead profit and stays within the power limits, and its real-time profit no longer depends on the solver. `flat_delivery=False` scores the schedule exactly as the solver returned it.

The averaged schedule also follows the planned energy trajectory, staying within the energy limits and ending every horizon at `einit`, *exactly* when the plan keeps one sign of power within each hour and there is no self-discharge (`rho = 1`). Otherwise the averaged schedule's energy can differ slightly from the plan: netting charge against discharge inside an hour changes the losses, and with `rho < 1` the decay acts on different intermediate levels. Flat delivery does not re-check the energy limits, so treat the real-time profit as an estimate in those cases.

### Ties and failures

- **Ties.** Candidates whose real-time profits differ by less than `TIE_TOLERANCE` (a relative $10^{-6}$) are tied. The shorter horizon wins, since it needs less of the forecast; between equal horizons, the SOC nearest the battery's own wins.
- **Failed blocks.** A candidate with any failed block is reported but never chosen, with a warning. If every candidate failed, a `RuntimeError` says so.
- **Refused candidates.** In the einit searches, a candidate the model refuses outright, such as composite with an `einit` outside its (16f) band, is recorded as a failed cell (`x` in the summary, with the reason) and the search carries on.

## Choosing the starting energy

Every horizon starts at `einit` and, being cyclic, returns to it, so `einit` is the level the battery is held to at every re-plan, and what that costs depends on how long the horizon is. Candidates are given as states of charge on the usable window (`soc_fractions`; 0 = `emin`, 1 = `emax`), and each becomes `battery.resize(einit=battery.energy(soc))`.

**The two choices interact.** `optimize_horizon_einit` therefore searches them together:

- **`method="grid"`** (the default) backtests every (horizon, SOC) pair.
- **`method="alternate"`** sweeps the horizons at the battery's own SOC, then the SOCs at the best horizon, and repeats until the pair stops changing or `max_rounds` is reached. It needs far fewer backtests, but it can stop at a pair that no *single* change improves while a different horizon and SOC together do better. On six July 2025 days at the Arkansas hub it settled on 30 h at 50 % (\$1,948) while the grid found 24 h at 10 % (\$2,029, +4 %). Use it for a quick look and the grid for the answer.

Either way the answer is the best pair among all those backtested.

`optimize_einit` is the same search with a single horizon, for keeping the horizon (one day, say) and choosing only the starting energy.

### Fitting this together with sizing

[`size_battery`](#size_battery) holds `einit` at a fixed fraction of capacity and uses the battery's horizon as its block length, so the natural order is:

1. Size at the defaults.
2. Choose the horizon and starting energy here (or just the starting energy with `optimize_einit`).
3. Size again with `search.best_battery`.

One extra pass normally settles it.

## `optimize_horizon`

```python
optimize_horizon(battery, market, min_hours=24.0, max_hours=36.0,
                 step_hours=1.0, *, model="relaxLP", flat_delivery=True,
                 baseline_hours=24.0, cache_dir=None, verbose=True,
                 **options) -> HorizonSearch
```

Find the horizon between `min_hours` and `max_hours` with the most real-time profit, at the battery's own `einit`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `battery`, `market` | required | A `Battery` and an `EnergyMarket` (or anything `dispatch.as_market` accepts) on the same timestep. The battery's own `h` is ignored; every candidate is tested. |
| `min_hours`, `max_hours`, `step_hours` | `24`, `36`, `1` | The grid, inclusive at both ends. Each candidate must be a whole number of timesteps, or a `ValueError` names the ones that are not. |
| `model` | `"relaxLP"` | Dispatch model, any name `dispatch.model_module` accepts. |
| `flat_delivery` | `True` | See [Flat delivery](#flat-delivery-of-the-day-ahead-plan). |
| `baseline_hours` | `24` | Horizon the gains are reported against; run separately if not on the grid. `None` skips it. |
| `cache_dir` | `None` | Folder for finished runs, keyed on everything that decides them (battery specs including `einit` and `rho`, prices, model, settlement rule, options, horizon). Cached runs carry profits but not schedules. |
| `verbose` | `True` | Print each candidate as it finishes, then the summary. |
| `**options` | | Passed to the model's `run` for every block, e.g. `solver="appsi_highs"`. `duals` defaults to off, since the search does not read them. |

A warning is raised when the market is shorter than the longest horizon tested; such horizons are one partial block.

## `optimize_einit`

```python
optimize_einit(battery, market, *, soc_fractions=(0.1, 0.2, ..., 0.9),
               hours=None, model="relaxLP", flat_delivery=True,
               cache_dir=None, verbose=True, **options) -> HorizonEinitSearch
```

Choose only the starting energy, at a fixed horizon.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `soc_fractions` | 10, 20, …, 90 % | Starting SOCs to try (`DEFAULT_EINIT_SOC_FRACTIONS`), as fractions of the usable window in [0, 1]. The battery's own is always added. Finer than the joint search's default, since there is only one horizon. |
| `hours` | `battery.horizon_hours` | The fixed horizon, one day unless the battery's was changed. |
| others | | As in `optimize_horizon`. |

It runs [`optimize_horizon_einit`](#optimize_horizon_einit) with that one horizon and the grid method, so it returns the same `HorizonEinitSearch`. The gain is reported against the battery's own SOC at the same horizon, and `best_battery` keeps the horizon and sets only `einit`.

## `optimize_horizon_einit`

```python
optimize_horizon_einit(battery, market, min_hours=24.0, max_hours=36.0,
                       step_hours=1.0, *,
                       soc_fractions=(0.1, 0.3, 0.5, 0.7, 0.9),
                       method="grid", max_rounds=4, model="relaxLP",
                       flat_delivery=True, baseline_hours=24.0,
                       cache_dir=None, verbose=True,
                       **options) -> HorizonEinitSearch
```

Find the horizon and starting energy with the most real-time profit, together.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `min_hours`, `max_hours`, `step_hours` | `24`, `36`, `1` | The horizon grid, as in `optimize_horizon`. |
| `soc_fractions` | 10, 30, 50, 70, 90 % | Starting SOCs to try (`DEFAULT_SOC_FRACTIONS`), fractions of the usable window in [0, 1]; the battery's own is always added. |
| `method` | `"grid"` | `"grid"` or `"alternate"`; see [Choosing the starting energy](#choosing-the-starting-energy). |
| `max_rounds` | `4` | Alternating rounds before it stops without converging. |
| `baseline_hours` | `24` | Gains are reported against this horizon at the battery's own SOC. `None` skips it. |
| others | | As in `optimize_horizon`. |

Every cell is memoized within a call and, with `cache_dir`, cached on disk exactly as `optimize_horizon` caches; runs cached before `einit` was recorded still load.

## Results

### `HorizonSearch`

Returned by `optimize_horizon`.

| Member | Description |
|--------|-------------|
| `best_hours`, `best_steps`, `best_profit` | The winning horizon and its RT profit. |
| `best_battery` | The input battery with its horizon set to the winner. |
| `baseline`, `gain_vs_baseline` | The baseline run and the best's RT profit minus its ($). |
| `runs` | Every `HorizonRun`. |
| `run_at(hours)` | The run for a tested horizon. |
| `rows()`, `to_frame()` | One row per horizon, with the gain against the baseline and a `best` flag. |
| `summary()`, `str()` | A table of horizon, blocks, RT profit and gain. |

### `HorizonEinitSearch`

Returned by `optimize_horizon_einit` and `optimize_einit`.

| Member | Description |
|--------|-------------|
| `best_hours`, `best_steps` | The winning horizon. |
| `best_soc`, `best_einit` | The winning starting energy, as a fraction of the usable window and in MWh. |
| `best_profit` | Its RT profit. |
| `best_battery` | The input battery with the winning horizon and `einit`, ready for `size_battery`. |
| `baseline`, `gain_vs_baseline` | The baseline pair and the best's RT profit minus its ($). |
| `method`, `rounds`, `converged` | How it searched. For `"alternate"`, the (hours, SOC) pair after each round and whether it stopped by converging. |
| `runs`, `n_evaluated` | Every pair backtested, and how many. |
| `run_at(hours, soc)` | The run for a tested pair. |
| `table()` | RT profit as a DataFrame, horizons down and SOCs across; pairs never tested are NaN. |
| `rows()`, `to_frame()` | One row per pair, indexed by horizon and SOC, with the gain against the baseline and a `best` flag. |
| `summary()`, `str()` | The profit grid in \$k (`*` best, `.` not tested, `x` failed), the winner, the gain against the baseline, and the first refused pair's reason, if any. |

### `HorizonRun`

One whole-market dispatch at one horizon (and starting energy).

| Field | Description |
|-------|-------------|
| `horizon_steps`, `horizon_hours` | The horizon. |
| `n_blocks`, `tail_steps` | Blocks dispatched, including the final shorter one, and its length. |
| `rt_profit` | What the search ranks on (flat delivery, unless turned off). |
| `rt_profit_raw` | The solver's own schedule, unaveraged. |
| `days` | Length of the market. |
| `simultaneous`, `n_failed` | Intervals charging and discharging at once, and failed blocks. |
| `elapsed_s` | Wall time. |
| `einit`, `soc_init` | The starting energy, in MWh and as a fraction of the usable window. |
| `error` | Why the run could not be made, for a refused candidate; empty otherwise. |
| `backtest`, `tail` | The `BacktestResult` and the final shorter `DispatchResult` (`None` for a cached run). |
| `ok` | No failed blocks and a finite RT profit. |
| `p_net` | Signed power over the whole market as the solver returned it. |
| `as_row()`, `from_row(row)` | To and from the flat dict the cache stores. |

## Helpers

| Function | Description |
|----------|-------------|
| `dispatch_horizon(battery, market, horizon_steps=None, model="relaxLP", flat_delivery=True, **options)` | One `HorizonRun`: whole blocks through `dispatch.backtest`, any remainder as one shorter horizon, settled at RT prices. |
| `horizon_grid(dt, min_hours, max_hours, step_hours)` | Candidate horizons in steps, inclusive at both ends. Raises when a candidate is not a whole number of timesteps, rather than rounding two candidates onto the same horizon. |
| `soc_grid(fractions, include=None)` | Sorted, de-duplicated starting SOCs in [0, 1], plus `include`. |
| `delivery_segments(da, block_steps)` | Segment id per step: runs of constant day-ahead price within a block, never straddling a horizon boundary. |
| `flatten_schedule(p_net, da, block_steps)` | `p_net` with each segment set to its mean. |
| `settle(p_net, prices, dt)` | Profit of a signed schedule (`p > 0` charges) at `prices`, \$. |
| `pick_best(runs)`, `pick_best_joint(runs, prefer_soc)` | The tie-breaking rules above, for horizon-only and joint searches. |

| Constant | Value |
|----------|-------|
| `TIE_TOLERANCE` | `1e-6` (relative) |
| `DEFAULT_SOC_FRACTIONS` | `(0.1, 0.3, 0.5, 0.7, 0.9)` |
| `DEFAULT_EINIT_SOC_FRACTIONS` | `(0.1, 0.2, ..., 0.9)` |
