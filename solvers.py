"""
Numerical ODE Solvers and Kinetics Model for an Isothermal Batch Chemical Reactor.

Implements from scratch:
  - Explicit Euler Method (1st-order accurate, O(h))
  - Heun's Method / Improved Euler (2nd-order accurate, O(h^2))
  - Classical 4th-Order Runge-Kutta Method / RK4 (4th-order accurate, O(h^4))

Also provides:
  - Arrhenius temperature-dependent rate constant k(T)
  - Exact analytical solutions for 1st-order and 2nd-order batch reactions
  - Conversion X(t) and reaction rate -r_A(t) profiles
  - Error metrics (Max Absolute Error, RMSE) and empirical convergence order analysis
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple
import numpy as np

# Universal gas constant in J / (mol * K)
R_GAS = 8.314462618


def arrhenius_rate_constant(
    k_ref: float,
    temperature_k: float,
    activation_energy_kj_mol: float,
    t_ref_k: float = 298.15,
) -> float:
    """
    Compute the temperature-adjusted reaction rate constant k(T) using the
    reference-temperature form of the Arrhenius equation:

        k(T) = k_ref * exp( -(Ea / R) * (1/T - 1/T_ref) )

    Parameters
    ----------
    k_ref : float
        Reaction rate constant at reference temperature T_ref
        (s^-1 for 1st-order; L/(mol*s) for 2nd-order).
    temperature_k : float
        Reactor temperature T in Kelvin (must be > 0).
    activation_energy_kj_mol : float
        Activation energy Ea in kJ/mol.
    t_ref_k : float, optional
        Reference temperature T_ref in Kelvin (default: 298.15 K).

    Returns
    -------
    float
        Effective reaction rate constant k(T).
    """
    if temperature_k <= 0 or t_ref_k <= 0:
        raise ValueError("Temperatures must be strictly positive (in Kelvin).")
    if k_ref < 0:
        raise ValueError("Reference rate constant k_ref must be non-negative.")

    ea_j_mol = activation_energy_kj_mol * 1000.0
    exponent = -(ea_j_mol / R_GAS) * (1.0 / temperature_k - 1.0 / t_ref_k)
    # Clamp exponent to avoid floating-point overflow for extreme slider inputs
    exponent = float(np.clip(exponent, -700.0, 700.0))
    return float(k_ref * np.exp(exponent))


def reaction_ode(t: float, c: float, k: float, order: int) -> float:
    """
    Governing ODE for an isothermal, constant-volume batch reactor:

        dC/dt = -k * C^n

    Parameters
    ----------
    t : float
        Time (s). Included for standard ODE signature f(t, y).
    c : float
        Reactant concentration C(t) in mol/L.
    k : float
        Effective rate constant k(T).
    order : int
        Reaction order n (1 or 2).

    Returns
    -------
    float
        Time derivative dC/dt.
    """
    _ = t  # Autonomous ODE (rate depends on C, not explicitly on t)
    if order == 1:
        return -k * c
    if order == 2:
        return -k * (c ** 2)
    raise ValueError(f"Unsupported reaction order: {order}. Choose 1 or 2.")


def analytical_solution(
    t: np.ndarray,
    c0: float,
    k: float,
    order: int,
) -> np.ndarray:
    """
    Exact closed-form analytical solution for C(t) in a batch reactor:

      - First-order (n = 1):  C(t) = C0 * exp(-k * t)
      - Second-order (n = 2): C(t) = C0 / (1 + k * C0 * t)
    """
    t = np.asarray(t, dtype=float)
    if order == 1:
        return c0 * np.exp(-k * t)
    if order == 2:
        return c0 / (1.0 + k * c0 * t)
    raise ValueError(f"Unsupported reaction order: {order}. Choose 1 or 2.")


def build_time_grid(t_final: float, dt: float) -> np.ndarray:
    """
    Build a uniform time grid from 0 to t_final with step size approximately dt.
    Adjusts the number of steps N so that the final grid point lands exactly on t_final.
    """
    if t_final <= 0 or dt <= 0:
        raise ValueError("t_final and dt must be strictly positive.")
    n_steps = max(1, int(round(t_final / dt)))
    return np.linspace(0.0, t_final, n_steps + 1)


def solve_euler(
    f: Callable[[float, float], float],
    c0: float,
    t_grid: np.ndarray,
) -> np.ndarray:
    """
    Explicit (Forward) Euler Method (1st-order accurate, local error O(h^2), global O(h)):

        C_{i+1} = C_i + h * f(t_i, C_i)
    """
    n = len(t_grid)
    c = np.zeros(n, dtype=float)
    c[0] = c0
    for i in range(n - 1):
        h = t_grid[i + 1] - t_grid[i]
        c[i + 1] = c[i] + h * f(t_grid[i], c[i])
    return c


def solve_heun(
    f: Callable[[float, float], float],
    c0: float,
    t_grid: np.ndarray,
) -> np.ndarray:
    """
    Heun's Method / Improved Euler (2nd-order predictor-corrector, global error O(h^2)):

        k1 = f(t_i, C_i)
        C_pred = C_i + h * k1
        k2 = f(t_{i+1}, C_pred)
        C_{i+1} = C_i + (h / 2) * (k1 + k2)
    """
    n = len(t_grid)
    c = np.zeros(n, dtype=float)
    c[0] = c0
    for i in range(n - 1):
        h = t_grid[i + 1] - t_grid[i]
        k1 = f(t_grid[i], c[i])
        c_pred = c[i] + h * k1
        k2 = f(t_grid[i + 1], c_pred)
        c[i + 1] = c[i] + 0.5 * h * (k1 + k2)
    return c


def solve_rk4(
    f: Callable[[float, float], float],
    c0: float,
    t_grid: np.ndarray,
) -> np.ndarray:
    """
    Classical 4th-Order Runge-Kutta Method (global error O(h^4)):

        k1 = f(t_i, C_i)
        k2 = f(t_i + h/2, C_i + h*k1/2)
        k3 = f(t_i + h/2, C_i + h*k2/2)
        k4 = f(t_i + h,   C_i + h*k3)
        C_{i+1} = C_i + (h / 6) * (k1 + 2*k2 + 2*k3 + k4)
    """
    n = len(t_grid)
    c = np.zeros(n, dtype=float)
    c[0] = c0
    for i in range(n - 1):
        h = t_grid[i + 1] - t_grid[i]
        ti = t_grid[i]
        ci = c[i]
        k1 = f(ti, ci)
        k2 = f(ti + 0.5 * h, ci + 0.5 * h * k1)
        k3 = f(ti + 0.5 * h, ci + 0.5 * h * k2)
        k4 = f(ti + h, ci + h * k3)
        c[i + 1] = ci + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return c


def compute_conversion(c: np.ndarray, c0: float) -> np.ndarray:
    """Fractional reactant conversion: X(t) = (C0 - C(t)) / C0."""
    if c0 <= 0:
        raise ValueError("Initial concentration C0 must be strictly positive.")
    return (c0 - np.asarray(c, dtype=float)) / c0


def compute_reaction_rate(c: np.ndarray, k: float, order: int) -> np.ndarray:
    """Instantaneous consumption rate: -r_A(t) = k * C(t)^n."""
    c_arr = np.asarray(c, dtype=float)
    return k * (c_arr ** order)


def compute_error_metrics(
    c_num: np.ndarray,
    c_exact: np.ndarray,
) -> Dict[str, float]:
    """
    Compute global verification metrics comparing a numerical solution
    against the exact analytical solution.
    """
    abs_err = np.abs(c_num - c_exact)
    max_abs_error = float(np.max(abs_err))
    rmse = float(np.sqrt(np.mean((c_num - c_exact) ** 2)))
    final_abs_error = float(abs_err[-1])
    rel_final_error_pct = (
        float(100.0 * final_abs_error / abs(c_exact[-1]))
        if abs(c_exact[-1]) > 1e-15
        else 0.0
    )
    return {
        "max_abs_error": max_abs_error,
        "rmse": rmse,
        "final_abs_error": final_abs_error,
        "rel_final_error_pct": rel_final_error_pct,
    }


def simulate_reactor(
    c0: float,
    k_ref: float,
    temperature_k: float,
    activation_energy_kj_mol: float,
    order: int,
    t_final: float,
    dt: float,
    t_ref_k: float = 298.15,
) -> Dict[str, object]:
    """
    Run all three custom numerical solvers (Euler, Heun, RK4) and the exact
    analytical solution on the same time grid, returning concentrations,
    conversions, reaction rates, pointwise errors, and summary metrics.
    """
    k_eff = arrhenius_rate_constant(
        k_ref=k_ref,
        temperature_k=temperature_k,
        activation_energy_kj_mol=activation_energy_kj_mol,
        t_ref_k=t_ref_k,
    )
    t_grid = build_time_grid(t_final=t_final, dt=dt)
    actual_dt = float(t_grid[1] - t_grid[0])

    rhs = lambda t, c: reaction_ode(t, c, k_eff, order)

    c_exact = analytical_solution(t_grid, c0, k_eff, order)
    solvers = {
        "Euler": solve_euler(rhs, c0, t_grid),
        "Heun": solve_heun(rhs, c0, t_grid),
        "RK4": solve_rk4(rhs, c0, t_grid),
    }

    results: Dict[str, Dict[str, object]] = {}
    for name, c_vals in solvers.items():
        results[name] = {
            "concentration": c_vals,
            "conversion": compute_conversion(c_vals, c0),
            "reaction_rate": compute_reaction_rate(c_vals, k_eff, order),
            "abs_error": np.abs(c_vals - c_exact),
            "metrics": compute_error_metrics(c_vals, c_exact),
        }

    # Stability indicator for Explicit Euler on 1st-order decay: |1 - k*h| < 1 => k*h < 2
    euler_stability_number = k_eff * actual_dt if order == 1 else k_eff * c0 * actual_dt

    return {
        "t": t_grid,
        "dt": actual_dt,
        "k_eff": k_eff,
        "euler_stability_number": euler_stability_number,
        "analytical": {
            "concentration": c_exact,
            "conversion": compute_conversion(c_exact, c0),
            "reaction_rate": compute_reaction_rate(c_exact, k_eff, order),
        },
        "methods": results,
    }


def convergence_study(
    c0: float,
    k_eff: float,
    order: int,
    t_final: float,
    step_counts: Tuple[int, ...] = (10, 20, 40, 80, 160, 320),
) -> Dict[str, object]:
    """
    Measure maximum absolute error across successively halved step sizes h
    to verify empirical orders of accuracy (expected: Euler ~1, Heun ~2, RK4 ~4).
    """
    rhs = lambda t, c: reaction_ode(t, c, k_eff, order)
    h_values = []
    errors = {"Euler": [], "Heun": [], "RK4": []}

    for n_steps in step_counts:
        t_grid = np.linspace(0.0, t_final, n_steps + 1)
        h = float(t_grid[1] - t_grid[0])
        h_values.append(h)
        c_exact = analytical_solution(t_grid, c0, k_eff, order)

        errors["Euler"].append(float(np.max(np.abs(solve_euler(rhs, c0, t_grid) - c_exact))))
        errors["Heun"].append(float(np.max(np.abs(solve_heun(rhs, c0, t_grid) - c_exact))))
        errors["RK4"].append(float(np.max(np.abs(solve_rk4(rhs, c0, t_grid) - c_exact))))

    h_arr = np.array(h_values, dtype=float)
    empirical_orders: Dict[str, float] = {}
    for name, err_list in errors.items():
        err_arr = np.array(err_list, dtype=float)
        # Filter out machine-precision floor values (< 1e-13) before log-log linear fit
        valid = err_arr > 1e-13
        if np.sum(valid) >= 2:
            slope, _ = np.polyfit(np.log(h_arr[valid]), np.log(err_arr[valid]), 1)
            empirical_orders[name] = float(slope)
        else:
            empirical_orders[name] = float("nan")

    return {
        "h": h_arr,
        "errors": {k: np.array(v, dtype=float) for k, v in errors.items()},
        "empirical_orders": empirical_orders,
    }
