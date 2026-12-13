"""
Simple Numerical ODE Solvers for an Isothermal Batch Chemical Reactor.

All numerical methods are written from scratch in plain Python following:
  Steven C. Chapra & Raymond P. Canale,
  "Numerical Methods for Engineers" (McGraw-Hill):

  - Euler's Method (Chapter 25, Section 25.1) — 1st-order accurate, O(h)
  - Heun's Method / Predictor-Corrector (Chapter 25, Section 25.2) — 2nd-order, O(h^2)
  - Classical 4th-Order Runge-Kutta / RK4 (Chapter 25, Section 25.3) — 4th-order, O(h^4)
  - True Error & Percent Relative Error (Chapter 3)
  - Linear Least-Squares Regression for convergence slope (Chapter 17, Section 17.1)
"""

import math
import numpy as np

# Universal gas constant in J / (mol * K)
R_GAS = 8.314462618


def arrhenius_rate_constant(
    k_ref,
    temperature_k,
    activation_energy_kj_mol,
    t_ref_k=298.15,
):
    """
    Calculate the reaction rate constant k(T) using the Arrhenius equation:

        k(T) = k_ref * exp( -(Ea / R) * (1/T - 1/T_ref) )
    """
    if temperature_k <= 0 or t_ref_k <= 0:
        raise ValueError("Temperatures must be positive (in Kelvin).")
    if k_ref < 0:
        raise ValueError("Reference rate constant k_ref cannot be negative.")

    # Convert activation energy from kJ/mol to J/mol
    ea_j_mol = activation_energy_kj_mol * 1000.0
    exponent = -(ea_j_mol / R_GAS) * (1.0 / temperature_k - 1.0 / t_ref_k)

    # Keep exponent inside safe floating-point range to avoid math.exp overflow
    if exponent > 700.0:
        exponent = 700.0
    elif exponent < -700.0:
        exponent = -700.0

    return k_ref * math.exp(exponent)


def reaction_ode(t, c, k, order):
    """
    Governing differential equation for a constant-volume batch reactor:

        dC/dt = -k * C      (1st-order, order = 1)
        dC/dt = -k * C^2    (2nd-order, order = 2)
    """
    if not math.isfinite(c):
        return float("nan")

    if order == 1:
        return -k * c
    elif order == 2:
        # Guard against Python float overflow if an unstable step size diverges
        if abs(c) > 1e150:
            return float("-inf")
        return -k * c * c
    else:
        raise ValueError("Reaction order must be 1 or 2.")


def analytical_solution(t, c0, k, order):
    """
    Exact analytical solution C(t) for a batch reactor:
      - 1st-order (n = 1):  C(t) = C0 * exp(-k * t)
      - 2nd-order (n = 2):  C(t) = C0 / (1 + k * C0 * t)
    """
    if order != 1 and order != 2:
        raise ValueError("Reaction order must be 1 or 2.")

    c_exact = []
    for ti in t:
        if order == 1:
            val = c0 * math.exp(-k * ti)
        else:
            val = c0 / (1.0 + k * c0 * ti)
        c_exact.append(val)

    return np.array(c_exact)


def build_time_grid(t_final, dt):
    """
    Create evenly spaced time points from t = 0 to t = t_final
    with step size h approximately equal to dt.
    """
    if t_final <= 0 or dt <= 0:
        raise ValueError("t_final and dt must be positive.")

    n_steps = round(t_final / dt)
    if n_steps < 1:
        n_steps = 1

    h = t_final / n_steps
    t_list = []
    for i in range(n_steps + 1):
        t_list.append(i * h)

    return np.array(t_list)


def solve_euler(c0, k, order, t_grid):
    """
    Euler's Method (Chapra & Canale, Section 25.1):

        C_{i+1} = C_i + f(t_i, C_i) * h

    Global truncation error is O(h) (first-order accurate).
    """
    c_list = [float(c0)]

    for i in range(len(t_grid) - 1):
        t_i = t_grid[i]
        h = t_grid[i + 1] - t_grid[i]
        c_i = c_list[i]

        slope = reaction_ode(t_i, c_i, k, order)
        c_next = c_i + slope * h
        c_list.append(c_next)

    return np.array(c_list)


def solve_heun(c0, k, order, t_grid):
    """
    Heun's Method / Improved Euler (Chapra & Canale, Section 25.2):

        Predictor:  C_pred = C_i + f(t_i, C_i) * h
        Corrector:  C_{i+1} = C_i + ( (k1 + k2) / 2 ) * h

    where k1 = f(t_i, C_i) and k2 = f(t_{i+1}, C_pred).
    Global truncation error is O(h^2) (second-order accurate).
    """
    c_list = [float(c0)]

    for i in range(len(t_grid) - 1):
        t_i = t_grid[i]
        t_next = t_grid[i + 1]
        h = t_next - t_i
        c_i = c_list[i]

        # Predictor step (slope at start of interval)
        k1 = reaction_ode(t_i, c_i, k, order)
        c_pred = c_i + k1 * h

        # Corrector step (average of start and end slopes)
        k2 = reaction_ode(t_next, c_pred, k, order)
        avg_slope = (k1 + k2) / 2.0
        c_next = c_i + avg_slope * h
        c_list.append(c_next)

    return np.array(c_list)


def solve_rk4(c0, k, order, t_grid):
    """
    Classical 4th-Order Runge-Kutta Method / RK4 (Chapra & Canale, Section 25.3):

        k1 = f(t_i,         C_i)
        k2 = f(t_i + h/2,   C_i + k1 * h/2)
        k3 = f(t_i + h/2,   C_i + k2 * h/2)
        k4 = f(t_i + h,     C_i + k3 * h)
        C_{i+1} = C_i + (1/6) * (k1 + 2*k2 + 2*k3 + k4) * h

    Global truncation error is O(h^4) (fourth-order accurate).
    """
    c_list = [float(c0)]

    for i in range(len(t_grid) - 1):
        t_i = t_grid[i]
        h = t_grid[i + 1] - t_grid[i]
        c_i = c_list[i]

        k1 = reaction_ode(t_i, c_i, k, order)
        k2 = reaction_ode(t_i + 0.5 * h, c_i + 0.5 * k1 * h, k, order)
        k3 = reaction_ode(t_i + 0.5 * h, c_i + 0.5 * k2 * h, k, order)
        k4 = reaction_ode(t_i + h, c_i + k3 * h, k, order)

        weighted_slope = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        c_next = c_i + weighted_slope * h
        c_list.append(c_next)

    return np.array(c_list)


def compute_conversion(c, c0):
    """
    Fractional conversion of reactant A:
        X(t) = (C0 - C(t)) / C0
    """
    if c0 <= 0:
        raise ValueError("Initial concentration C0 must be positive.")

    x_list = []
    for ci in c:
        x_list.append((c0 - ci) / c0)

    return np.array(x_list)


def compute_reaction_rate(c, k, order):
    """
    Instantaneous consumption rate of reactant A:
        -r_A(t) = k * C(t)^n
    """
    rate_list = []
    for ci in c:
        if not math.isfinite(ci):
            rate_list.append(float("nan"))
        elif order == 1:
            rate_list.append(k * ci)
        elif order == 2:
            if abs(ci) > 1e150:
                rate_list.append(float("inf"))
            else:
                rate_list.append(k * ci * ci)
        else:
            raise ValueError("Reaction order must be 1 or 2.")

    return np.array(rate_list)


def compute_error_metrics(c_num, c_exact):
    """
    Compare a numerical solution against the exact analytical solution
    using True Error and True Percent Relative Error (Chapra & Canale, Chapter 3).
    """
    n = len(c_num)
    max_abs_error = 0.0
    sum_sq_error = 0.0
    has_non_finite = False

    for i in range(n):
        if not math.isfinite(c_num[i]) or not math.isfinite(c_exact[i]):
            has_non_finite = True
            break

        # True absolute error: |E_t| = |C_exact - C_num|
        err = abs(c_num[i] - c_exact[i])
        if err > max_abs_error:
            max_abs_error = err

        if err > 1e150:
            has_non_finite = True
            break
        sum_sq_error = sum_sq_error + err * err

    if has_non_finite:
        max_abs_error = float("inf")
        rmse = float("inf")
    else:
        rmse = math.sqrt(sum_sq_error / n)

    final_abs_error = abs(c_num[-1] - c_exact[-1])
    if abs(c_exact[-1]) > 1e-15 and math.isfinite(final_abs_error):
        # True percent relative error: epsilon_t = |E_t / true| * 100%
        rel_final_error_pct = 100.0 * final_abs_error / abs(c_exact[-1])
    elif not math.isfinite(final_abs_error):
        rel_final_error_pct = float("inf")
    else:
        rel_final_error_pct = 0.0

    return {
        "max_abs_error": float(max_abs_error),
        "rmse": float(rmse),
        "final_abs_error": float(final_abs_error),
        "rel_final_error_pct": float(rel_final_error_pct),
    }


def linear_regression_slope(x_vals, y_vals):
    """
    Calculate the slope a1 of a best-fit straight line y = a0 + a1 * x
    using Linear Least-Squares Regression (Chapra & Canale, Section 17.1):

        a1 = (n * sum(x*y) - sum(x) * sum(y)) / (n * sum(x^2) - (sum(x))^2)
    """
    n = len(x_vals)
    if n < 2:
        return float("nan")

    sum_x = 0.0
    sum_y = 0.0
    sum_xy = 0.0
    sum_x2 = 0.0

    for i in range(n):
        xi = x_vals[i]
        yi = y_vals[i]
        sum_x = sum_x + xi
        sum_y = sum_y + yi
        sum_xy = sum_xy + xi * yi
        sum_x2 = sum_x2 + xi * xi

    denominator = n * sum_x2 - sum_x * sum_x
    if abs(denominator) < 1e-15:
        return float("nan")

    slope = (n * sum_xy - sum_x * sum_y) / denominator
    return float(slope)


def simulate_reactor(
    c0,
    k_ref,
    temperature_k,
    activation_energy_kj_mol,
    order,
    t_final,
    dt,
    t_ref_k=298.15,
):
    """
    Run Euler, Heun, RK4, and the exact analytical solution on the same time grid.
    Returns all profiles, pointwise errors, and error metrics for the web app.
    """
    k_eff = arrhenius_rate_constant(
        k_ref=k_ref,
        temperature_k=temperature_k,
        activation_energy_kj_mol=activation_energy_kj_mol,
        t_ref_k=t_ref_k,
    )
    t_grid = build_time_grid(t_final=t_final, dt=dt)
    actual_dt = float(t_grid[1] - t_grid[0])

    c_exact = analytical_solution(t_grid, c0, k_eff, order)

    solver_outputs = {
        "Euler": solve_euler(c0, k_eff, order, t_grid),
        "Heun": solve_heun(c0, k_eff, order, t_grid),
        "RK4": solve_rk4(c0, k_eff, order, t_grid),
    }

    results = {}
    for name in ["Euler", "Heun", "RK4"]:
        c_vals = solver_outputs[name]

        # Pointwise absolute error |C_num - C_exact|
        abs_err_list = []
        for i in range(len(t_grid)):
            abs_err_list.append(abs(c_vals[i] - c_exact[i]))

        results[name] = {
            "concentration": c_vals,
            "conversion": compute_conversion(c_vals, c0),
            "reaction_rate": compute_reaction_rate(c_vals, k_eff, order),
            "abs_error": np.array(abs_err_list),
            "metrics": compute_error_metrics(c_vals, c_exact),
        }

    # Explicit Euler stability indicator (Chapra & Canale, Section 26.1):
    # For dC/dt = -k*C, Euler is stable when k*h < 2
    if order == 1:
        euler_stability_number = k_eff * actual_dt
    else:
        euler_stability_number = k_eff * c0 * actual_dt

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
    c0,
    k_eff,
    order,
    t_final,
    step_counts=(10, 20, 40, 80, 160, 320),
):
    """
    Test each solver with smaller and smaller step sizes h to measure its
    empirical order of accuracy p in Error ~ C * h^p.

    Taking the natural log gives a straight line:
        ln(Error) = ln(C) + p * ln(h)
    We find the slope p using Chapra & Canale's linear regression formula.
    Expected slopes: Euler ~ 1, Heun ~ 2, RK4 ~ 4.
    """
    h_values = []
    errors = {"Euler": [], "Heun": [], "RK4": []}

    for n_steps in step_counts:
        h = t_final / n_steps
        h_values.append(h)

        t_grid = build_time_grid(t_final, h)
        c_exact = analytical_solution(t_grid, c0, k_eff, order)

        c_euler = solve_euler(c0, k_eff, order, t_grid)
        c_heun = solve_heun(c0, k_eff, order, t_grid)
        c_rk4 = solve_rk4(c0, k_eff, order, t_grid)

        errors["Euler"].append(compute_error_metrics(c_euler, c_exact)["max_abs_error"])
        errors["Heun"].append(compute_error_metrics(c_heun, c_exact)["max_abs_error"])
        errors["RK4"].append(compute_error_metrics(c_rk4, c_exact)["max_abs_error"])

    empirical_orders = {}
    for name in ["Euler", "Heun", "RK4"]:
        log_h = []
        log_err = []
        for i in range(len(h_values)):
            err = errors[name][i]
            # Ignore round-off floor (< 1e-13) and diverged (non-finite) runs
            if math.isfinite(err) and err > 1e-13:
                log_h.append(math.log(h_values[i]))
                log_err.append(math.log(err))

        empirical_orders[name] = linear_regression_slope(log_h, log_err)

    return {
        "h": np.array(h_values),
        "errors": {
            "Euler": np.array(errors["Euler"]),
            "Heun": np.array(errors["Heun"]),
            "RK4": np.array(errors["RK4"]),
        },
        "empirical_orders": empirical_orders,
    }
