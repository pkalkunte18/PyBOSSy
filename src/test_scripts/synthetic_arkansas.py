"""
synthetic_arkansas.py -- synthetic price scenarios from MISO's ARKANSAS.HUB.

Fits the joint-SVD generator to 2024, checks the synthetic year against the
real one (the table in the technical approach), draws stress scenarios, and
runs the same battery through each -- the scenario analysis the proposal
describes, using the market objects end to end.

    python examples/synthetic_arkansas.py --data /path/to/csvs
    python examples/synthetic_arkansas.py --data . --solver appsi_highs --days 60

Writes synthetic_all_days.csv, synthetic_worst10.csv and
synthetic_vs_donor.png to --out (default: the current folder).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout

import pybos                                                    # noqa: E402
from pybos import Battery, EnergyMarket, JointSVDGenerator, dispatch, synthetic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--data", default=".", help="folder with ak_hub_2024.csv")
    parser.add_argument("--out", default=".", help="where to write files")
    parser.add_argument("--solver", default=None, help="LP solver for the backtests")
    parser.add_argument("--days", type=int, default=None,
                        help="days per scenario backtest (default: a full year)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 160)

    # ---- fit -------------------------------------------------------------
    ak24 = EnergyMarket.from_csv(Path(args.data) / "ak_hub_2024.csv", dt=1 / 12)
    gen = JointSVDGenerator(n_components=3, seed=args.seed).fit(ak24)
    print(f"{ak24}\nfitted {gen.n_days} days; first 5 components explain "
          f"{np.round(gen.explained[:5], 3)}")
    print(f"reconstruction check (should be ~0): "
          f"{gen.check_reconstruction():.2e} $/MWh\n")

    # ---- validate: the table in the technical approach -------------------
    print("== real 2024 vs 10 synthetic years")
    print(synthetic.validation_table(gen, runs=10).round(2).to_string(), "\n")
    print("== the worst 10% of days by |DA - RT|, real vs synthetic")
    print(synthetic.validation_table(gen, runs=10, quantiles=(0.9, 1.0))
          .round(2).to_string(), "\n")

    # ---- scenarios are markets -------------------------------------------
    year = gen.generate(gen.n_days)                       # starts 2025-01-01
    worst = gen.generate(100, quantiles=(0.9, 1.0), name="AR worst-10% days")
    year.to_csv(out / "synthetic_all_days.csv")
    worst.to_csv(out / "synthetic_worst10.csv")
    year.info["provenance"].to_csv(out / "synthetic_all_days_provenance.csv")
    print(year)
    print(worst, "\n")

    # ---- the same battery through each scenario --------------------------
    solver = args.solver or next(iter(dispatch.available_solvers(
        ("cplex", "gurobi", "appsi_highs", "cbc", "glpk"))), None)
    if solver:
        pybos.set_default_solver(solver)
        battery = Battery.from_duration(pmax=10, duration=2, name="AR 10 MW / 2 h")
        n = args.days or gen.n_days
        print(f"== {battery.name}: relaxed-LP backtests over {n} days each ({solver})")
        real_bt = dispatch.backtest("relaxLP", battery, ak24, days=n, attach=False)

        # "The worst third of profit days": rank 2024 by what the battery made.
        profit = gen.profit_score(battery)                 # RT profit per real day
        scenarios = {
            "real 2024": ak24,
            "synthetic year": year,
            "lean third (by profit)": gen.generate(n, score=profit,
                                                   quantiles=(0, 1 / 3)),
            "rich third (by profit)": gen.generate(n, score=profit,
                                                   quantiles=(2 / 3, 1)),
            "worst 10% |DA-RT|": gen.generate(n, quantiles=(0.9, 1.0)),
        }
        rows = []
        for label, mkt in scenarios.items():
            bt = (real_bt if label == "real 2024" else
                  dispatch.backtest("relaxLP", battery, mkt, days=n,
                                    attach=False, report=False))
            rows.append({"scenario": label, "days": bt.days,
                         "DA $/day": bt.profit_per_day,
                         "RT $/day": bt.rt_profit_per_day,
                         "RT $/yr": bt.rt_profit_per_day * 365,
                         "cycles/day": bt.cycles / bt.days})
        print(pd.DataFrame(rows).set_index("scenario").round(2).to_string(), "\n")
    else:
        print("no LP solver installed; skipping the battery backtests\n")

    # ---- figure: three synthetic days next to their donor days -----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; no figure")
        return
    spd, sph = gen.steps_per_day, gen.steps_per_hour
    hrs = (np.arange(spd) + 0.5) / sph
    prov = year.info["provenance"]
    fig, ax = plt.subplots(2, 3, figsize=(12, 5.5), sharex=True)
    for j in range(3):
        donor = int(prov.donor_day.iloc[j])
        da_r = np.repeat(gen.da[donor], gen.da_step)
        ax[0, j].plot(hrs, da_r - gen.err[donor], color="#c0504d", lw=0.7, label="RT")
        ax[0, j].step(hrs, da_r, where="mid", color="#1f4e79", lw=1.2, label="DA")
        ax[0, j].set_title(f"Real donor day {donor} ({gen.dates[donor]})", fontsize=9)
        day = year.day(j)
        ax[1, j].plot(hrs, day.rt, color="#c0504d", lw=0.7, label="RT")
        ax[1, j].step(hrs, day.da, where="mid", color="#1f4e79", lw=1.2, label="DA")
        ax[1, j].set_title(f"Synthetic day {j} ({prov.index[j].date()})", fontsize=9)
        ax[1, j].set_xlabel("Hour of day")
        for a in ax[:, j]:
            a.set_xlim(0, 24)
            a.set_xticks(range(0, 25, 4))
    ax[0, 0].set_ylabel("Price ($/MWh)")
    ax[1, 0].set_ylabel("Price ($/MWh)")
    ax[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Arkansas Hub 2024: synthetic days vs. the real days that "
                 "supplied their coefficients", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "synthetic_vs_donor.png", dpi=200)
    print(f"wrote CSVs and synthetic_vs_donor.png to {out.resolve()}")


if __name__ == "__main__":
    main()
