"""
Automated verification tests for solvers.py.
Checks:
  1. Arrhenius rate constant behavior at T = T_ref and elevated T.
  2. Accuracy of Euler, Heun, and RK4 against exact analytical solutions
     for both 1st-order and 2nd-order batch reactions.
  3. Cross-verification against SciPy's solve_ivp (RK45).
  4. Empirical orders of convergence: Euler ~ 1, Heun ~ 2, RK4 ~ 4.
"""

import unittest
import numpy as np
from scipy.integrate import solve_ivp

from solvers import (
    analytical_solution,
    arrhenius_rate_constant,
    convergence_study,
    reaction_ode,
    simulate_reactor,
)


class TestBatchReactorSolvers(unittest.TestCase):
    def test_arrhenius_reference_temperature(self):
        k = arrhenius_rate_constant(k_ref=0.15, temperature_k=298.15, activation_energy_kj_mol=50.0)
        self.assertAlmostEqual(k, 0.15, places=12)

    def test_arrhenius_increases_with_temperature(self):
        k_low = arrhenius_rate_constant(0.1, 300.0, 45.0)
        k_high = arrhenius_rate_constant(0.1, 330.0, 45.0)
        self.assertGreater(k_high, k_low)

    def test_first_order_accuracy_and_hierarchy(self):
        sim = simulate_reactor(
            c0=2.0,
            k_ref=0.1,
            temperature_k=298.15,
            activation_energy_kj_mol=40.0,
            order=1,
            t_final=20.0,
            dt=0.5,
        )
        e_euler = sim["methods"]["Euler"]["metrics"]["max_abs_error"]
        e_heun = sim["methods"]["Heun"]["metrics"]["max_abs_error"]
        e_rk4 = sim["methods"]["RK4"]["metrics"]["max_abs_error"]

        self.assertLess(e_rk4, e_heun)
        self.assertLess(e_heun, e_euler)
        self.assertLess(e_rk4, 1e-6)

    def test_second_order_accuracy_and_scipy_benchmark(self):
        sim = simulate_reactor(
            c0=1.5,
            k_ref=0.08,
            temperature_k=310.0,
            activation_energy_kj_mol=35.0,
            order=2,
            t_final=25.0,
            dt=0.25,
        )
        t_grid = sim["t"]
        k_eff = sim["k_eff"]
        c_rk4 = sim["methods"]["RK4"]["concentration"]
        c_exact = sim["analytical"]["concentration"]

        # Cross-check against SciPy solve_ivp
        sol = solve_ivp(
            fun=lambda t, y: [reaction_ode(t, y[0], k_eff, order=2)],
            t_span=(0.0, 25.0),
            y0=[1.5],
            t_eval=t_grid,
            rtol=1e-10,
            atol=1e-12,
        )
        self.assertLess(np.max(np.abs(c_rk4 - c_exact)), 1e-6)
        self.assertLess(np.max(np.abs(c_rk4 - sol.y[0])), 1e-6)

    def test_empirical_convergence_orders_first_order(self):
        conv = convergence_study(c0=2.0, k_eff=0.1, order=1, t_final=20.0)
        orders = conv["empirical_orders"]
        self.assertAlmostEqual(orders["Euler"], 1.0, delta=0.1)
        self.assertAlmostEqual(orders["Heun"], 2.0, delta=0.1)
        self.assertAlmostEqual(orders["RK4"], 4.0, delta=0.15)

    def test_empirical_convergence_orders_second_order(self):
        conv = convergence_study(c0=2.0, k_eff=0.1, order=2, t_final=20.0)
        orders = conv["empirical_orders"]
        self.assertAlmostEqual(orders["Euler"], 1.0, delta=0.15)
        self.assertAlmostEqual(orders["Heun"], 2.0, delta=0.15)
        self.assertAlmostEqual(orders["RK4"], 4.0, delta=0.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
