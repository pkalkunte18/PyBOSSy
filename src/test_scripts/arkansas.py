from pybos import Battery, EnergyMarket, dispatch, epSizing   
from pybos.horizon_optimization import optimize_horizon  

market = EnergyMarket.from_csv("Data\\ak_hub_2024.csv", dt=1 / 12)
#initial guess, 2 hour 10 mw battery
guess = Battery.from_duration(pmax=10, duration=2, name="AR guess")
dispatch.run_all(guess, market) 

result = epSizing.size_battery(guess, market, model="relaxed")
sized = result.battery
print(f"\nsized battery: {sized}")

free = dispatch.backtest("relaxLP", sized, market, free_einit=True, attach=False)


search = optimize_horizon(battery, market)                       # 24–36 h, 1 h steps
search = optimize_horizon(battery, market, min_hours=24, max_hours=36,
                          step_hours=1, solver="appsi_highs", cache_dir="cache")
search.best_hours, search.best_battery, search.to_frame()