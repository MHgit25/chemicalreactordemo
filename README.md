# Batch Reactor Lab: Interactive Chemical Reactor Simulator (Project 1)

A web-based numerical simulator for an isothermal, constant-volume **batch chemical reactor** supporting **first-order** and **second-order** reactions with Arrhenius temperature dependence.

All core numerical ODE methods (**Explicit Euler**, **Heun's Method**, and **Classical 4th-Order Runge-Kutta / RK4**) are implemented from scratch in `solvers.py` without relying on black-box ODE solvers.

## Project Structure

- `solvers.py` — From-scratch numerical solvers (`solve_euler`, `solve_heun`, `solve_rk4`), Arrhenius kinetics, exact analytical solutions, error metrics, and empirical convergence study.
- `app.py` — Interactive Streamlit + Plotly web interface with concentration, conversion, reaction-rate, error, and convergence plots; a step-by-step Euler/Heun/RK4 explorer; a temperature-sensitivity lab; and CSV exports.
- `ui_components.py` — Presentation only: theme CSS, KPI cards, the stability strip, and the animated reactor widget. It contains no numerical integration.
- `.streamlit/config.toml` — Dark theme settings.
- `test_solvers.py` — Automated verification tests checking analytical accuracy, SciPy `solve_ivp` agreement, and empirical convergence slopes.
- `requirements.txt` — Python dependencies for local execution and cloud deployment.

## 1. Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

## Interactive features

- **Live reactor vessel.** An animated reactor shows reactant A (violet) converting to product B (teal), driven by the solver output. Pick Exact, Euler, Heun or RK4, scrub or drag across the plot, and change playback speed. Molecule motion and bubbling follow the reactor temperature.
- **Scenario presets** in the sidebar: a textbook first-order run, a stability stress test (Euler and Heun blow up, RK4 survives), a hot second-order run, and a fine-step run.
- **Stability strip** showing kΔt against the Euler/Heun limit (2.0) and the RK4 limit (about 2.79).
- **Replay animation** on the concentration chart, a log-scale toggle, an accuracy-versus-cost chart, convergence plots with theoretical slope guides, and a temperature-conversion map.
- Divergent values (beyond 1000 times C₀) are hidden from plots only; stored solver output is never altered.

- Change reaction order, initial concentration, rate constant, temperature, activation energy, simulation duration, and time-step size.
- Select which numerical methods are displayed and compare their profiles with the analytical solution.
- Inspect an individual time step and see the actual slope/predictor/corrector calculations for Euler, Heun, or RK4.
- Sweep reactor temperature while holding the other parameters fixed and export the sensitivity table.
- Inspect error metrics and the log-log convergence study.
- Download the complete simulation data or temperature-sweep data as CSV.

## Notes on this version

- `solvers.py` and `test_solvers.py` are unchanged. All numerical methods are exactly as before.
- Fixed a crash where the step-index slider had equal minimum and maximum when the run was a single step (for example Δt = 5 s with t_final = 5 s).
- Fixed the Heun step-by-step LaTeX, which rendered a stray double backslash.
- Added guards so extreme settings (very large k(T), diverging Euler) cannot crash the convergence fit, the SciPy cross-check, or the plots.
- Works with older and newer Streamlit releases (full-width handling adapts to the installed version).

## 2. Run Verification Tests

```bash
python3 test_solvers.py
```

## 3. Deploy to a Public URL (Free via Streamlit Community Cloud)

1. Push the contents of this folder to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository and branch, and set **Main file path** to `app.py`.
4. Click **Deploy!** — Streamlit installs `requirements.txt` automatically and provides a public URL.

## 4. Quick Viva Study Notes

- **Why three methods?** Euler is 1st-order ($O(h)$), Heun is a 2nd-order predictor-corrector ($O(h^2)$), and RK4 evaluates four slopes per step for 4th-order accuracy ($O(h^4)$).
- **Why reference-temperature Arrhenius?** Writing $k(T) = k_{\text{ref}}\exp\left[-\frac{E_a}{R}\left(\frac{1}{T}-\frac{1}{T_{\text{ref}}}\right)\right]$ lets you input a physically meaningful $k_{\text{ref}}$ directly instead of guessing a pre-exponential factor $A \sim 10^{10}$.
- **Stability condition:** For first-order decay $dC/dt = -kC$, Explicit Euler is stable only when $|1 - k\Delta t| < 1$, i.e., $k\Delta t < 2$. If $k\Delta t > 2$, numerical oscillations grow without bound.
- **How is convergence order verified?** Halving $\Delta t$ reduces global error by $\approx 2^1$ (Euler), $\approx 2^2 = 4$ (Heun), and $\approx 2^4 = 16$ (RK4), which appears as slopes of $1, 2, 4$ on a log-log plot of Max Error vs. $\Delta t$.
