"""
Simple Verification Tests for solvers.py.

Run with:
    python3 test_solvers.py

Checks (based on Chapra & Canale, "Numerical Methods for Engineers"):
  1. Arrhenius rate constant at T = T_ref and at higher temperature.
  2. Accuracy of Euler, Heun, and RK4 against the exact analytical solution
     for a 1st-order batch reaction (dC/dt = -k*C).
  3. Accuracy of Euler, Heun, and RK4 against the exact analytical solution
     for a 2nd-order batch reaction (dC/dt = -k*C^2).
  4. Empirical orders of convergence (Chapra & Canale, Ch. 17 & Ch. 25):
     Euler ~ 1, Heun ~ 2, RK4 ~ 4.
  5. Explicit Euler stability condition k*h < 2 (Chapra & Canale, Sec. 26.1).
"""

from solvers import (
    arrhenius_rate_constant,
    convergence_study,
    simulate_reactor,
)


def test_arrhenius():
    print("Test 1: Arrhenius rate constant k(T)")

    # At T = T_ref, k(T) must equal k_ref
    k_same = arrhenius_rate_constant(
        k_ref=0.15,
        temperature_k=298.15,
        activation_energy_kj_mol=50.0,
    )
    assert abs(k_same - 0.15) < 1e-12, "k(T_ref) should equal k_ref"

    # Raising temperature with Ea > 0 must increase k(T)
    k_low = arrhenius_rate_constant(0.10, 300.0, 45.0)
    k_high = arrhenius_rate_constant(0.10, 330.0, 45.0)
    assert k_high > k_low, "k(T) should increase when T increases"

    print(f"  k(298.15 K) = {k_same:.4f}, k(300 K) = {k_low:.4f}, k(330 K) = {k_high:.4f} -> PASS")


def test_first_order_accuracy():
    print("Test 2: 1st-order reaction accuracy (Euler vs Heun vs RK4)")

    sim = simulate_reactor(
        c0=2.0,
        k_ref=0.10,
        temperature_k=298.15,
        activation_energy_kj_mol=40.0,
        order=1,
        t_final=20.0,
        dt=0.5,
    )

    err_euler = sim["methods"]["Euler"]["metrics"]["max_abs_error"]
    err_heun = sim["methods"]["Heun"]["metrics"]["max_abs_error"]
    err_rk4 = sim["methods"]["RK4"]["metrics"]["max_abs_error"]

    # Higher-order methods should have smaller error
    assert err_rk4 < err_heun < err_euler, "Expected RK4 < Heun < Euler error"
    assert err_rk4 < 1e-6, "RK4 error should be very small"

    print(f"  Max errors -> Euler: {err_euler:.3e}, Heun: {err_heun:.3e}, RK4: {err_rk4:.3e} -> PASS")


def test_second_order_accuracy():
    print("Test 3: 2nd-order reaction accuracy (Euler vs Heun vs RK4)")

    sim = simulate_reactor(
        c0=1.5,
        k_ref=0.08,
        temperature_k=310.0,
        activation_energy_kj_mol=35.0,
        order=2,
        t_final=25.0,
        dt=0.25,
    )

    err_euler = sim["methods"]["Euler"]["metrics"]["max_abs_error"]
    err_heun = sim["methods"]["Heun"]["metrics"]["max_abs_error"]
    err_rk4 = sim["methods"]["RK4"]["metrics"]["max_abs_error"]

    assert err_rk4 < err_heun < err_euler, "Expected RK4 < Heun < Euler error"
    assert err_rk4 < 1e-6, "RK4 error should be very small"

    print(f"  Max errors -> Euler: {err_euler:.3e}, Heun: {err_heun:.3e}, RK4: {err_rk4:.3e} -> PASS")


def test_convergence_orders():
    print("Test 4: Empirical convergence orders (Euler ~ 1, Heun ~ 2, RK4 ~ 4)")

    for order in [1, 2]:
        conv = convergence_study(c0=2.0, k_eff=0.10, order=order, t_final=20.0)
        slopes = conv["empirical_orders"]

        assert abs(slopes["Euler"] - 1.0) < 0.15, "Euler order should be near 1"
        assert abs(slopes["Heun"] - 2.0) < 0.15, "Heun order should be near 2"
        assert abs(slopes["RK4"] - 4.0) < 0.20, "RK4 order should be near 4"

        print(
            f"  Order {order} slopes -> "
            f"Euler: {slopes['Euler']:.2f}, "
            f"Heun: {slopes['Heun']:.2f}, "
            f"RK4: {slopes['RK4']:.2f} -> PASS"
        )


def test_euler_stability():
    print("Test 5: Explicit Euler stability condition (k*h < 2)")

    # Case A: k*h = 0.8 * 1.0 = 0.8 < 2 (stable)
    sim_stable = simulate_reactor(
        c0=2.0,
        k_ref=0.80,
        temperature_k=298.15,
        activation_energy_kj_mol=0.0,
        order=1,
        t_final=10.0,
        dt=1.0,
    )
    c_stable = sim_stable["methods"]["Euler"]["concentration"]
    assert c_stable[-1] >= 0.0 and c_stable[-1] < 2.0, "Euler should decay smoothly when k*h < 2"

    # Case B: k*h = 0.8 * 3.0 = 2.4 > 2 (unstable oscillations)
    sim_unstable = simulate_reactor(
        c0=2.0,
        k_ref=0.80,
        temperature_k=298.15,
        activation_energy_kj_mol=0.0,
        order=1,
        t_final=30.0,
        dt=3.0,
    )
    c_unstable = sim_unstable["methods"]["Euler"]["concentration"]
    assert abs(c_unstable[-1]) > 2.0, "Euler should blow up when k*h > 2"

    print(
        f"  k*h = 0.8 -> C_end = {c_stable[-1]:.4f} (stable); "
        f"k*h = 2.4 -> C_end = {c_unstable[-1]:.2e} (unstable) -> PASS"
    )


if __name__ == "__main__":
    test_arrhenius()
    test_first_order_accuracy()
    test_second_order_accuracy()
    test_convergence_orders()
    test_euler_stability()
    print("\nAll tests passed!")
