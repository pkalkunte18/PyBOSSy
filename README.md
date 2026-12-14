# PyBOSSy

**Python Battery Optimization, Sizing and Synthetic data**: plan a utility-scale battery against a specific energy market before construction.

PyBOSSy takes a market's day-ahead and real-time price history and answers three questions:

1. **How would a battery operate here?** Six dispatch models, from a fast convex LP to an exact MILP, schedule the battery against day-ahead prices and settle the plan at real-time prices.
2. **How big should it be?** A single joint dispatch-and-sizing LP chooses energy capacity (MWh) and power rating (MW) to maximise arbitrage profit after capital cost. It also reports the marginal values behind the answer, so you can check it by hand.
3. **How does it hold up?** A joint-SVD generator produces synthetic price years that resemble the real record, including stress scenarios drawn from its worst days, and runs the sized battery through them.

## Installation

```bash
pip install pybossy
```

This installs NumPy, pandas, Pyomo and the HiGHS solver, which is enough for every linear and mixed-integer model. The two nonlinear models (`nlp`, `warmNLP`) also need Ipopt, which isn't on PyPI:

```bash
conda install -c conda-forge ipopt
```

To see which solvers Pyomo can find:

```python
import pybossy
pybossy.available_solvers()        # e.g. ['appsi_highs', 'highs']
```

Requires Python 3.10 or newer.

## Quick start

```python
import pybossy

pybossy.set_default_solver("appsi_highs")    # use the solver installed with the package

# Load a market: 5-minute day-ahead and real-time prices
market = pybossy.EnergyMarket.from_csv("ak_hub_2025.csv", dt=1/12)

# Start from a guess: 10 MW, 2-hour battery
guess = pybossy.Battery.from_duration(pmax=10, duration=2)

# Size it (LP), then check the sized battery with the exact MILP
sized = pybossy.size_battery(guess, market).battery
pybossy.backtest("milp", sized, market)
sized.compare_models()

# Stress test: a synthetic year built from the 10% of days with the worst DA-RT mismatch
worst = market.synthesize(365, quantiles=(0.9, 1.0))
pybossy.backtest("milp", sized, worst)
```

The CSV needs a timestamp column plus day-ahead and real-time price columns. Columns named like `da_prices` / `rt_prices` or `DA_LMP` / `RT_LMP` are detected automatically. Otherwise pass `da_col=` and `rt_col=`. The timestep `dt` (in hours) is required and is checked against the timestamps, because a wrong `dt` silently scales every profit.

## What's inside

| Module | What it does |
|--------|--------------|
| `pybossy.battery` | `Battery`: specs (MW, MWh, efficiencies, self-discharge) and the time grid |
| `pybossy.energyMarket` | `EnergyMarket`: loads, checks and slices day-ahead / real-time prices |
| `pybossy.Dispatch` | Dispatch models (`relaxLP`, `robustLP`, `milp`, `nlp`, `warmNLP`, `composite`), backtests and model comparison |
| `pybossy.epSizing` | `size_battery`: joint energy and power sizing with capital cost |
| `pybossy.horizon_optimization` | Choose the dispatch horizon and starting state of charge |
| `pybossy.synthetic` | `JointSVDGenerator`: synthetic price days, plus validation and a classifier two-sample test |

## Documentation

Full reference for every class, function and option: [doc.md](doc.md).

## Citation

If you use PyBOSSy in academic work, please cite the project. *(Add the citation for the proposal or paper here.)*

## License

See [LICENSE](LICENSE).
