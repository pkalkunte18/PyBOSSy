"""
d_composite.py -- the Realizable Composite Battery (proposal section 2.1.8).

Implements Theorem 1 of Elsaadany, Almassalkhi & Tindemans, equations
(16a)-(16f), with the Priority Stack Controller of their Algorithm 1 available
for verification.

What it does differently
------------------------
The relaxed LP drops complementarity and keeps ``uc + ud <= Pmax``.  Convex and
fast, but the solver can charge and discharge at once to burn energy at
negative prices, so the modelled state of energy is only a lower bound on the
true one and the plan may be unexecutable.

This model replaces that cutting plane with two conditions that make every
feasible composite schedule realizable by the underlying elements under the
PSC, with no binaries::

    power plane  (16e):  uc[k] + ud[k] <= sum_i P_max^i - max_i P_max^i
    SOE buffer   (16f):  eps~ * sum_i E_max^i <= e[k] <= (1 - eps~) * sum_i E_max^i

Two independent conservatism dials
----------------------------------
``n_elements`` tightens only the power plane.  For a homogeneous fleet the cap
is ``pmax * (1 - 1/n)``, so the power given up is ``1/n`` and vanishes as the
fleet grows.

``m_ctrl`` (control steps per scheduling step) tightens only the SOE buffer,
through eq. (14)::

    eps~ = dt_ctrl * (eta_c * alpha_c + alpha_d / eta_d),  dt_ctrl = battery.dt / m_ctrl

where alpha is the per-element power-to-energy ratio.  For a homogeneous fleet
alpha is the battery's own ratio regardless of fleet size, so eps~ does not
depend on ``n_elements`` -- it is set by how often the priority stack re-sorts.

eps~ is derived, not chosen.  It follows from ``dt_ctrl`` and alpha.  Passing
``eps_tilde`` directly is supported and the implied control step is reported
back, since (14) is a bijection for fixed alpha.

Assumptions 1-3, checked in :func:`composite_params`
----------------------------------------------------
1. Symmetric element power limits -- the battery must have ``pmin == -pmax``.
2. Uniform power-to-energy ratios across elements.  The paper calls this the
   most restrictive assumption in practice; a heterogeneous fleet must first be
   limited to a common alpha, which is not implemented here.
3. Homogeneous efficiencies.

Assumption 1 is enforced: an asymmetric battery (``pmin != -pmax``) raises
``ValueError`` here and in ``epSizing``.  The other models handle it.

Self-discharge (``battery.rho < 1``) is outside the paper.  Every element
loses the same fraction of its energy, which only shrinks the spread of their
normalized states; the priority stack below applies the decay once per
scheduling step so its aggregate tracks the LP's balance exactly, and
:func:`verify_realizability` is the check.

Two notes against the pre-package version
-----------------------------------------
``fix_t0`` is gone.  It existed to plug a free-revenue hole in the old
``socRule``, where ``soc[0] == Einit`` left interval 0's power in the objective
but in no balance.  ``dispatch.build_base`` indexes energy over ``h + 1``
states and power over ``h`` intervals, so the hole does not exist and pinning
interval 0 would now just throw away a real trading interval.

``discharge_convention`` is gone too.  Every model in the package now divides
by ``eta_d``, so there is no legacy convention left to compare against, and
Theorem 1 is stated for the physical one.

Marginal values
---------------
With ``duals=True`` the energy window, the ratings, (16e) and both halves of
(16f) are explicit constraints, so ``result.marginal_energy`` and
``result.marginal_power`` are reported like the other LP models'.  They follow
the sizing LP's reading of the dials: ``n_elements`` and ``m_ctrl`` are held
fixed, so the buffer is ``dt_ctrl * (eta_c + 1/eta_d) * Pmax`` and moves with
power, not capacity.  With ``eps_tilde`` chosen directly the buffer is
``eps_tilde * Emax`` instead.  A heterogeneous ``elements`` list has no single
way to scale, so its marginals are NaN.
"""

from __future__ import annotations

import time
from typing import Optional, Sequence

import numpy as np
import pyomo.environ as pyo

if __package__:
    from . import dispatch
    from ..battery import Battery
else:  # pragma: no cover - a flat folder of scripts
    import dispatch
    from battery import Battery

NAME = "composite"


# ----------------------------------------------------------------------------
# Theorem 1 quantities
# ----------------------------------------------------------------------------

def composite_params(battery: Battery, n_elements: int = 4, m_ctrl: int = 1,
                     eps_tilde: Optional[float] = None,
                     elements: Optional[Sequence] = None,
                     verbose: bool = False) -> dict:
    """Every quantity Theorem 1 needs, with its assumptions validated.

    Returns a dict so a run can log exactly which cutting plane and which band
    were in force -- both are derived, so both have to be reported alongside
    the profit.

    Raises ``ValueError`` if Assumption 1 or 2 fails, or if eps~ >= 1/2, which
    leaves the band in (16f) empty.
    """
    n = int(n_elements)
    dt = float(battery.dt)
    eta_c, eta_d = battery.eta_c, battery.eta_d
    m_ctrl = max(1, int(m_ctrl))

    if n < 2:
        raise ValueError(
            f"n_elements must be at least 2 (got {n}). At n = 1, (16e) gives "
            f"uc + ud <= P_max - P_max = 0, which forces both to zero."
        )
    if not battery.is_symmetric:
        raise ValueError(
            f"Assumption 1 (symmetric element power limits) needs "
            f"pmin == -pmax; {battery.name} has pmax = {battery.pmax:g} and "
            f"pmin = {battery.pmin:g}. Theorem 1 does not cover it."
        )

    if elements is None:
        # Homogeneous fleet: split the nameplate evenly.
        p_el = np.full(n, battery.p_charge_max / n)
        e_el = np.full(n, battery.emax / n)
        homogeneous = True
    else:
        arr = np.asarray(elements, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("elements must be a list of (P_max_i MW, E_max_i MWh)")
        p_el, e_el = arr[:, 0], arr[:, 1]
        n = len(p_el)
        homogeneous = bool(np.allclose(p_el, p_el[0]) and np.allclose(e_el, e_el[0]))

    # Assumption 2: uniform power-to-energy ratio, eq (7)
    alpha_i = p_el / e_el
    if not np.allclose(alpha_i, alpha_i[0], rtol=1e-6, atol=1e-9):
        raise ValueError(
            f"Assumption 2 (uniform power-to-energy ratio) violated: alpha "
            f"ranges [{alpha_i.min():.4f}, {alpha_i.max():.4f}] /h. Theorem 1 "
            f"does not apply. Limit the fleet to a common alpha first (the "
            f"paper's Fig. 4 / eq. 17), which is not implemented here."
        )
    alpha_c = alpha_d = float(alpha_i[0])   # Assumption 1 gives alpha_c = alpha_d

    # eq (14): the buffer and the control step determine each other
    rate = eta_c * alpha_c + alpha_d / eta_d          # per hour
    if eps_tilde is None:
        dt_ctrl = dt / m_ctrl
        eps = dt_ctrl * rate
        eps_source = "derived_from_m_ctrl"
    else:
        eps = float(eps_tilde)
        if eps <= 0:
            raise ValueError(f"eps_tilde must be > 0 (got {eps})")
        dt_ctrl = eps / rate                           # invert (14)
        m_ctrl = dt / dt_ctrl                          # implied, may be fractional
        eps_source = "chosen_directly"

    if eps >= 0.5:
        raise ValueError(
            f"eps~ = {eps:.4f} >= 1/2, so the band in (16f) is empty and "
            f"Theorem 1's side condition fails. eps~ scales as 1/m_ctrl, so "
            f"m_ctrl >= {int(np.ceil(eps / 0.49))} would suffice. A high "
            f"power-to-energy ratio (alpha = {alpha_c:.3f}/h) with a coarse "
            f"step (dt = {dt:.4f} h) is the usual cause."
        )

    e_total = float(np.sum(e_el))
    p_total = float(np.sum(p_el))                      # MW
    cut_cap = p_total - float(np.max(p_el))            # RHS of (16e), MW
    # (16f) on its own, then intersected with the battery's usable window
    band_lo = eps * e_total
    band_hi = (1.0 - eps) * e_total
    e_lo = max(band_lo, battery.emin)
    e_hi = min(band_hi, battery.emax)

    cp = {
        "n_elements": n, "m_ctrl": m_ctrl, "homogeneous": homogeneous,
        "eps_source": eps_source, "rate": rate,
        "p_el": p_el, "e_el": e_el,
        "alpha_c": alpha_c, "alpha_d": alpha_d,
        "dt": dt, "dt_ctrl": dt_ctrl, "eps_tilde": eps,
        "e_total": e_total, "p_total": p_total, "cut_cap": cut_cap,
        "band_lo": band_lo, "band_hi": band_hi,
        "e_lo": e_lo, "e_hi": e_hi,
        "max_init_spread_norm": eps,
    }

    if verbose:
        print(f"[composite] n={n} m_ctrl={m_ctrl} alpha={alpha_c:.4f}/h "
              f"dt_ctrl={dt_ctrl * 3600:.1f}s eps~={eps:.6f}")
        print(f"            (16e) uc+ud <= {cut_cap:.4f} MW "
              f"({100 * cut_cap / p_total:.1f}% of nameplate)")
        print(f"            (16f) band [{e_lo:.4f}, {e_hi:.4f}] MWh "
              f"({100 * (e_hi - e_lo) / e_total:.1f}% of capacity usable)")
    return cp


def admissible_initial_soe(cp: dict, einit: float, spread_frac: float = 1.0) -> np.ndarray:
    """Element initial energies satisfying (16b) and the spread proviso.

    (16b) needs ``sum_i E_0^i = e[0]``, and the theorem needs the normalized
    spread to be at most eps~.  ``spread_frac`` scales how much of that
    allowance is used: 1.0 is the worst admissible case, 0.0 identical
    elements.
    """
    e_el = cp["e_el"]
    n = len(e_el)
    base = float(einit) / cp["e_total"]
    half = 0.5 * cp["eps_tilde"] * float(spread_frac)
    norm = np.linspace(base - half, base + half, n) if n > 1 else np.array([base])
    e0 = norm * e_el
    return e0 + (float(einit) - e0.sum()) / n      # hit (16b) exactly


# ----------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------

def size_terms(battery: Battery, cp: dict, free_einit: bool = False,
               elements: Optional[Sequence] = None
               ) -> Optional[list[dispatch.SizeTerm]]:
    """How each size-dependent constraint moves with ``Emax`` and ``Pmax``.

    ``None`` for an explicit ``elements`` list, which has no single scaling.
    """
    if elements is not None or not cp["homogeneous"]:
        return None
    terms = dispatch.common_size_terms(battery, free_einit)
    n = cp["n_elements"]
    terms.append(dispatch.SizeTerm("C_plane", d_pmax=1.0 - 1.0 / n))
    if cp["eps_source"] == "derived_from_m_ctrl":
        # buffer = eps~ * Emax = dt_ctrl (eta_c + 1/eta_d) Pmax: power only
        per_mw = cp["dt_ctrl"] * (battery.eta_c + 1.0 / battery.eta_d)
        terms += [dispatch.SizeTerm("C_band_lo", d_pmax=per_mw),
                  dispatch.SizeTerm("C_band_hi", d_emax=1.0, d_pmax=-per_mw)]
    else:
        eps = cp["eps_tilde"]
        terms += [dispatch.SizeTerm("C_band_lo", d_emax=eps),
                  dispatch.SizeTerm("C_band_hi", d_emax=1.0 - eps)]
    return terms


def run(battery: Battery, market, rt=None, horizon: Optional[int] = None, *,
        start: int = 0, n_elements: int = 4, m_ctrl: int = 1,
        eps_tilde: Optional[float] = None, elements: Optional[Sequence] = None,
        cyclic: bool = True, free_einit: bool = False,
        einit_tiebreak: bool = True, fixed_schedule: Optional[Sequence] = None,
        duals: bool = True, solver: Optional[str] = None,
        executable: Optional[str] = None, verbose: bool = False,
        attach: bool = True, report: bool = True,
        keep_model: bool = True) -> dispatch.DispatchResult:
    """Solve the composite LP over ``battery.h`` steps.

    Parameters
    ----------
    market, rt, horizon, start
        An :class:`EnergyMarket` (or ``da`` and ``rt`` arrays), the number of
        steps to dispatch (default ``battery.h``) and the step to start from.
    n_elements, m_ctrl, eps_tilde, elements
        The Theorem 1 dials; see the module docstring.  ``eps_tilde`` overrides
        ``m_ctrl``.
    free_einit
        Let the optimiser choose the starting energy.  The (16f) band applies
        at every step including the first, so a free ``einit`` is confined to
        the band automatically -- a pinned one outside it is infeasible, and
        the error says so.
    einit_tiebreak
        With ``free_einit``, the value of a day is often flat over a range of
        starting energies, so the solver's choice is arbitrary and not
        reproducible between runs.  A second lexicographic solve takes the
        smallest starting energy among the optimal ones.  "Smallest" is
        arbitrary but fixed; what is not defensible is leaving it to the
        solver.  Duals and marginals are read before this second solve.
    fixed_schedule
        Pin the state of energy to this trajectory (length ``h + 1``) instead
        of optimising it, for evaluating one day's plan against another day's
        prices.
    """
    started = time.perf_counter()
    solver = dispatch.resolve_solver(solver)
    win = dispatch.prepare(battery, market, rt, horizon, start)
    h = win.h
    cp = composite_params(battery, n_elements, m_ctrl, eps_tilde, elements,
                          verbose=verbose)

    if not free_einit and not (cp["e_lo"] - 1e-9 <= battery.einit <= cp["e_hi"] + 1e-9):
        raise ValueError(
            f"einit = {battery.einit:.4f} MWh lies outside the (16f) band "
            f"[{cp['e_lo']:.4f}, {cp['e_hi']:.4f}] implied by n_elements = "
            f"{cp['n_elements']}, m_ctrl = {cp['m_ctrl']}, eps~ = "
            f"{cp['eps_tilde']:.6f}. The composite model structurally cannot "
            f"start at the rails: refine m_ctrl (eps~ scales as 1/m_ctrl) or "
            f"move the battery's einit inside the band.")

    use_duals = duals and fixed_schedule is None
    # The power plane (16e) replaces the usual cutting plane, so couple_power off.
    m = dispatch.build_base(battery, win.da, h, couple_power=False,
                            cyclic=cyclic, free_einit=free_einit,
                            duals=use_duals, explicit_bounds=use_duals)

    m.cut_cap = pyo.Param(initialize=cp["cut_cap"])
    m.band_lo = pyo.Param(initialize=cp["band_lo"])
    m.band_hi = pyo.Param(initialize=cp["band_hi"])

    if fixed_schedule is not None:
        sched = np.asarray(fixed_schedule, dtype=float)
        if len(sched) < h + 1:
            raise ValueError(f"fixed_schedule needs {h + 1} points, got {len(sched)}")
        for s in m.S:
            m.e[s].fix(float(sched[s]))
    else:
        # (16e): Proposition 1 makes element complementarity hold without binaries
        m.C_plane = pyo.Constraint(
            m.T, rule=lambda m, t: m.uc[t] + m.ud[t] <= m.cut_cap)
        # (16f): the buffer keeps the composite far enough from both rails that
        # no individual element can hit its own energy limit.  The battery's
        # own window (emin, emax) is enforced separately by build_base.
        m.C_band_lo = pyo.Constraint(m.S, rule=lambda m, s: m.e[s] >= m.band_lo)
        m.C_band_hi = pyo.Constraint(m.S, rule=lambda m, s: m.e[s] <= m.band_hi)

    opt = dispatch.get_solver(solver, executable)
    try:
        results = dispatch.solve(opt, m)
    except Exception as exc:
        return dispatch.failed(NAME, battery, win, started, str(exc),
                               solver, attach, report)

    solved_ok = dispatch.solution_ok(results, m)
    extras = {"composite_params": cp, "eps_tilde": cp["eps_tilde"],
              "cut_cap": cp["cut_cap"], "band": (cp["e_lo"], cp["e_hi"])}

    # Everything that reads duals happens before the tie-break re-solve, whose
    # duals belong to a different objective.
    marginals = None
    if use_duals and solved_ok:
        sign = dispatch.dual_sign(solver, executable)
        terms = size_terms(battery, cp, free_einit, elements)
        marginals = (dispatch.size_marginals(m, terms, sign) if terms
                     else (float("nan"), float("nan")))
        try:
            extras["dual_energy"] = sign * np.array(
                [m.dual[m.C_balance[t]] for t in m.T])
        except (KeyError, AttributeError):
            pass

    if free_einit and einit_tiebreak and fixed_schedule is None and solved_ok:
        try:
            best = pyo.value(m.objective)
            slack = 1e-7 * max(1.0, abs(best))
            m.einit_lock = pyo.Constraint(expr=m.objective.expr >= best - slack)
            m.objective.deactivate()
            m.einit_obj = pyo.Objective(expr=m.einit, sense=pyo.minimize)
            results = dispatch.solve(opt, m)
            m.einit_obj.deactivate()
            m.objective.activate()
        except Exception as exc:
            print(f"{NAME:<10} | tie-break failed ({str(exc)[:60]}); the "
                  f"reported einit is solver-dependent")

    if dispatch.solution_ok(results, m) and fixed_schedule is None:
        uc = np.array([pyo.value(m.uc[t]) for t in m.T])
        ud = np.array([pyo.value(m.ud[t]) for t in m.T])
        soc = np.array([pyo.value(m.e[s]) for s in m.S])
        slack = cp["cut_cap"] - (uc + ud)
        extras.update(
            binding_plane=int(np.sum(slack < 1e-7)),
            binding_band=int(np.sum((soc - cp["e_lo"] < 1e-7)
                                    | (cp["e_hi"] - soc < 1e-7))),
            band_margin_lo=float(np.min(soc - cp["e_lo"])),
            band_margin_hi=float(np.min(cp["e_hi"] - soc)),
            # Guaranteed realizable by Theorem 1 when the assumptions hold;
            # verify_realizability() checks it numerically.
            theorem1_applies=True,
        )

    return dispatch.extract(NAME, m, battery, win, results, solver, started,
                            extras=extras, marginals=marginals,
                            executable=executable, attach=attach,
                            report=report, keep_model=keep_model)


run_det = run


# ----------------------------------------------------------------------------
# Verification: Algorithm 1
# ----------------------------------------------------------------------------

def priority_stack_controller(battery: Battery, uc: Sequence[float],
                              ud: Sequence[float], cp: dict,
                              e0: Optional[np.ndarray] = None,
                              spread_frac: float = 1.0,
                              soc_reference: Optional[Sequence[float]] = None,
                              einit: Optional[float] = None) -> dict:
    """Algorithm 1, implemented as written rather than as one would like it.

    It deliberately does not clamp on element energy headroom and does not
    force the charging and discharging sets to be disjoint.  Algorithm 1 does
    neither: it caps only against each element's power limit and the remaining
    aggregate command.  Element energy limits and complementarity are exactly
    what (16f) and (16e) are supposed to guarantee, so clamping them here would
    hide a failure of the conditions instead of exposing it.

    ``soc_reference`` is the LP's own trajectory; passing it turns the sum of
    element energies into a check on the model, which is how the old
    interval-0 free-revenue bug was caught.  ``einit`` is the composite's
    starting energy, default ``battery.einit``; pass the solved one when it
    was free.
    """
    p_el, e_el = cp["p_el"], cp["e_el"]
    n = len(p_el)
    eta_c, eta_d = battery.eta_c, battery.eta_d
    rho = getattr(battery, "rho", 1.0)
    # The stack needs a whole number of control steps. When eps~ was chosen
    # directly the implied m_ctrl is generally fractional, so round up: a finer
    # control step than eps~ assumes is conservative, never optimistic.
    m_steps = int(np.ceil(cp["m_ctrl"] - 1e-9))
    dt_ctrl = cp["dt"] / m_steps    # the steps must tile the scheduling interval
    horizon = len(uc)

    start_energy = battery.einit if einit is None else float(einit)
    energy = (admissible_initial_soe(cp, start_energy, spread_frac)
              if e0 is None else np.asarray(e0, dtype=float))
    init_spread = float(np.max(energy / e_el) - np.min(energy / e_el))
    history = np.zeros((n, horizon * m_steps + 1))
    history[:, 0] = energy

    track_err = 0.0
    v_complementarity = v_energy = v_unallocated = 0
    worst_energy = worst_unalloc = 0.0
    max_spread = init_spread
    step = 0

    for t in range(horizon):
        c_cmd, d_cmd = float(uc[t]), float(ud[t])      # MW, held over the interval
        # Self-discharge once per scheduling step, as the LP's balance has it
        # (e[t+1] = rho e[t] + dt * flows), so the aggregate tracks exactly.
        energy = rho * energy
        for _ in range(m_steps):
            order = np.argsort(energy / e_el)          # lines 3-4
            pc = np.zeros(n)
            pd = np.zeros(n)

            for idx in order:                          # lines 6-9: fill the emptiest
                if pc.sum() >= c_cmd - 1e-12:
                    break
                pc[idx] = min(p_el[idx], c_cmd - pc.sum())
            for idx in order[::-1]:                    # lines 10-13: drain the fullest
                if pd.sum() >= d_cmd - 1e-12:
                    break
                pd[idx] = min(p_el[idx], d_cmd - pd.sum())

            v_complementarity += int(np.sum((pc > 1e-12) & (pd > 1e-12)))

            unallocated = max(c_cmd - pc.sum(), d_cmd - pd.sum(), 0.0)
            if unallocated > 1e-9:
                v_unallocated += 1
                worst_unalloc = max(worst_unalloc, unallocated)

            energy = energy + dt_ctrl * (eta_c * pc - pd / eta_d)

            lo = float(np.min(energy))
            hi = float(np.max(energy / e_el))
            if lo < -1e-9 or hi > 1.0 + 1e-9:
                v_energy += 1
                worst_energy = max(worst_energy,
                                   max(-lo, (hi - 1.0) * float(e_el.max())))
            max_spread = max(max_spread,
                             float(np.max(energy / e_el) - np.min(energy / e_el)))
            step += 1
            history[:, step] = energy

        if soc_reference is not None and t + 1 < len(soc_reference):
            track_err = max(track_err,
                            abs(float(energy.sum()) - float(soc_reference[t + 1])))

    prop2_bound = max(init_spread, cp["eps_tilde"])
    return {
        "feasible": (v_complementarity == 0 and v_energy == 0
                     and v_unallocated == 0 and track_err <= 1e-6),
        "aggregate_tracking_error": track_err,
        "m_steps": m_steps, "eps_tilde": cp["eps_tilde"],
        "init_spread_norm": init_spread,
        "init_spread_ok": init_spread <= cp["eps_tilde"] + 1e-9,
        "v_complementarity": v_complementarity,
        "v_energy": v_energy, "v_unallocated": v_unallocated,
        "worst_energy_viol": worst_energy, "worst_unallocated": worst_unalloc,
        "max_spread_norm": max_spread, "prop2_bound": prop2_bound,
        "prop2_holds": max_spread <= prop2_bound + 1e-9,
        "element_energy": history,
    }


def verify_realizability(battery: Battery, result: Optional[dispatch.DispatchResult] = None,
                         spread_frac: float = 1.0) -> dict:
    """Run the PSC on a solved composite schedule and summarise.

    Defaults to the composite result attached to the battery.  Starts the
    elements from the result's own ``einit``, which differs from the
    battery's when it was solved with ``free_einit``.
    """
    result = result or battery.get_model(NAME)
    if not getattr(result, "solved_ok", False):
        raise ValueError("that composite result did not solve; nothing to verify")
    if "composite_params" not in result.extras:
        raise ValueError("pass a single-horizon composite result, not a backtest")
    cp = result.extras["composite_params"]
    return priority_stack_controller(battery, result.uc, result.ud, cp,
                                     spread_frac=spread_frac,
                                     soc_reference=result.soc,
                                     einit=result.einit)


def sweep_dials(battery: Battery, market, rt=None,
                n_sweep: Sequence[int] = (2, 4, 8, 16, 32),
                m_sweep: Sequence[int] = (1, 2, 4, 12),
                check_realizability: bool = False, **kwargs) -> list[dict]:
    """Grid over the two conservatism dials.

    ``n_elements`` moves (16e) only and ``m_ctrl`` moves (16f) only, so a
    one-dimensional sweep understates how much conservatism is recoverable.
    Every point is an LP, so the grid is cheap.  Nothing is attached to the
    battery; the rows come back for a DataFrame and a heatmap.  ``market`` is
    an :class:`EnergyMarket` (or ``da`` with ``rt``), and ``kwargs`` such as
    ``start`` or ``horizon`` go to :func:`run`.
    """
    rows = []
    for n in n_sweep:
        for m_ctrl in m_sweep:
            try:
                res = run(battery, market, rt, n_elements=n, m_ctrl=m_ctrl,
                          attach=False, report=False, **kwargs)
            except (ValueError, RuntimeError) as exc:
                rows.append({"n_elements": n, "m_ctrl": m_ctrl,
                             "error": str(exc)[:80]})
                continue
            if not res.solved_ok:
                rows.append({"n_elements": n, "m_ctrl": m_ctrl,
                             "error": res.termination[:80]})
                continue
            cp = res.extras["composite_params"]
            row = {
                "n_elements": n, "m_ctrl": m_ctrl,
                "eps_tilde": cp["eps_tilde"], "cut_cap": cp["cut_cap"],
                "band_lo": cp["e_lo"], "band_hi": cp["e_hi"],
                "da_profit": res.da_profit, "rt_profit": res.rt_profit,
                "cycles": res.cycles, "simultaneous": res.simultaneous,
                "binding_plane": res.extras.get("binding_plane"),
                "binding_band": res.extras.get("binding_band"),
                "marginal_energy": res.marginal_energy,
                "marginal_power": res.marginal_power,
                "elapsed_s": res.elapsed_s,
            }
            if check_realizability:
                check = verify_realizability(battery, res)
                row["realizable"] = check["feasible"]
                row["v_energy"] = check["v_energy"]
                row["v_compl"] = check["v_complementarity"]
            rows.append(row)
    return rows
