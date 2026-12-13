"""
Batch Reactor Lab: Interactive Chemical Reactor Simulator
Numerical Analysis for Chemical Engineers, Project 1

Run locally with:
    streamlit run app.py

All numerical work (Euler, Heun, RK4, Arrhenius kinetics, analytical solutions,
error metrics and the convergence study) is done by solvers.py, unchanged.
This file and ui_components.py only handle presentation and interaction.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from scipy.integrate import solve_ivp

from solvers import (
    analytical_solution,
    arrhenius_rate_constant,
    compute_conversion,
    compute_reaction_rate,
    convergence_study,
    reaction_ode,
    simulate_reactor,
)
from ui_components import (
    APP_CSS,
    COL,
    METHOD_COLORS,
    callout,
    hero_header,
    hero_html,
    hero_payload,
    kpi,
    kpi_grid,
    stability_strip,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Batch Reactor Lab",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(APP_CSS, unsafe_allow_html=True)

METHODS = ["Euler", "Heun", "RK4"]
ORDER_OF_METHOD = {"Euler": "O(h)", "Heun": "O(h²)", "RK4": "O(h⁴)"}
STAGES_PER_STEP = {"Euler": 1, "Heun": 2, "RK4": 4}  # f-evaluations per step
EULER_LIMIT = 2.0    # |1 - kh| < 1 for Euler (and Heun) on dC/dt = -kC
RK4_LIMIT = 2.785    # real-axis stability limit of classical RK4
DIVERGENCE_FACTOR = 1e3  # plotting only: values beyond 1e3 x max(C0, 1) are hidden

# ---------------------------------------------------------------------------
# Compatibility helper: Streamlit changed how "full width" is requested
# ---------------------------------------------------------------------------
_ST_VERSION = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:3])
_NEW_WIDTH_API = _ST_VERSION >= (1, 50, 0)


def stretch(fn, *args, **kwargs):
    """Call a Streamlit element so that it fills the available width on any version."""
    attempts = (
        ({"width": "stretch"}, {"use_container_width": True}, {})
        if _NEW_WIDTH_API
        else ({"use_container_width": True}, {"width": "stretch"}, {})
    )
    last_error = None
    for extra in attempts:
        try:
            return fn(*args, **kwargs, **extra)
        except Exception as exc:  # noqa: BLE001 - try the next calling convention
            last_error = exc
    raise last_error


# ---------------------------------------------------------------------------
# Cached numerics (thin wrappers around solvers.py; no logic changed)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_simulation(c0, k_ref, temperature_k, activation_energy, order, t_final, dt, t_ref_k):
    with np.errstate(all="ignore"):
        return simulate_reactor(
            c0=c0,
            k_ref=k_ref,
            temperature_k=temperature_k,
            activation_energy_kj_mol=activation_energy,
            order=order,
            t_final=t_final,
            dt=dt,
            t_ref_k=t_ref_k,
        )


@st.cache_data(show_spinner=False)
def run_convergence(c0, k_eff, order, t_final):
    """Returns the convergence study, or None if the fit cannot be computed (e.g. overflow)."""
    try:
        with np.errstate(all="ignore"):
            return convergence_study(c0=c0, k_eff=k_eff, order=order, t_final=t_final)
    except Exception:  # noqa: BLE001 - numerical blow-up must never crash the UI
        return None


def guard(values, c0):
    """Plot-only masking: hide non-finite or runaway values (stored data is untouched)."""
    arr = np.array(values, dtype=float, copy=True)
    bad = ~np.isfinite(arr) | (np.abs(arr) > DIVERGENCE_FACTOR * max(c0, 1.0))
    arr[bad] = np.nan
    return arr, bad


def masked_method(res, c0):
    """Return plot-safe arrays for one method result, plus a 'diverged' flag."""
    conc, bad = guard(res["concentration"], c0)
    out = {
        "conc": conc,
        "conv": np.where(bad, np.nan, 100.0 * np.asarray(res["conversion"], dtype=float)),
        "rate": np.where(bad, np.nan, np.asarray(res["reaction_rate"], dtype=float)),
        "err": np.where(bad, np.nan, np.asarray(res["abs_error"], dtype=float)),
    }
    return out, bool(bad.any())


def fmt_num(v, spec=".3e"):
    try:
        return format(float(v), spec) if np.isfinite(v) else "diverged"
    except (TypeError, ValueError):
        return "n/a"


# ---------------------------------------------------------------------------
# Plotly styling
# ---------------------------------------------------------------------------
def style_fig(fig, x_title="", y_title="", height=380, hover="x unified"):
    grid = "rgba(138,150,188,.14)"
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, system-ui, sans-serif", color=COL["text"], size=13),
        margin=dict(l=8, r=8, t=52, b=8),
        height=height,
        hovermode=hover,
        hoverlabel=dict(bgcolor=COL["panel"], bordercolor=COL["line"], font=dict(color=COL["text"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title=x_title, gridcolor=grid, zeroline=False, linecolor=COL["line"]),
        yaxis=dict(title=y_title, gridcolor=grid, zeroline=False, linecolor=COL["line"]),
    )
    return fig


def chart_title(text, note=""):
    st.markdown(f'<div class="chart-title">{text}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<p class="chart-note">{note}</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session defaults and scenario presets
# ---------------------------------------------------------------------------
DEFAULTS = dict(
    order_sel=1,
    c0=2.0,
    k_ref=0.10,
    temp_k=298.15,
    t_ref=298.15,
    ea=45.0,
    t_final=25.0,
    dt=1.0,
    methods=list(METHODS),
    show_exact=True,
    show_scipy=False,
)
PRESETS = {
    "Textbook first-order": dict(DEFAULTS),
    "Stability stress test": {**DEFAULTS, "k_ref": 0.80, "t_final": 30.0, "dt": 3.0},
    "Hot second-order": {
        **DEFAULTS, "order_sel": 2, "c0": 3.0, "k_ref": 0.30, "temp_k": 340.0, "ea": 60.0,
        "t_final": 10.0, "dt": 0.05,
    },
    "Fine steps, tiny error": {**DEFAULTS, "k_ref": 0.30, "t_final": 20.0, "dt": 0.25},
}

for _key, _val in DEFAULTS.items():
    st.session_state.setdefault(_key, list(_val) if isinstance(_val, list) else _val)
st.session_state.setdefault("sweep_low", 270.0)
st.session_state.setdefault("sweep_high", 330.0)


def apply_preset(name):
    for key, val in PRESETS[name].items():
        st.session_state[key] = list(val) if isinstance(val, list) else val


def center_sweep():
    t_now = float(st.session_state["temp_k"])
    st.session_state["sweep_low"] = max(200.0, t_now - 30.0)
    st.session_state["sweep_high"] = min(600.0, t_now + 30.0)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">Reactor settings</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-sub">Pick a scenario or tune every parameter.</div>', unsafe_allow_html=True)

    preset_cols = st.columns(2)
    for idx, preset_name in enumerate(PRESETS):
        with preset_cols[idx % 2]:
            stretch(
                st.button,
                preset_name,
                key=f"preset_{idx}",
                on_click=apply_preset,
                args=(preset_name,),
            )

    st.markdown('<div class="side-group">Kinetics and operating conditions</div>', unsafe_allow_html=True)
    order = st.radio(
        "Reaction order (n)",
        options=[1, 2],
        format_func=lambda n: "First-order (dC/dt = −kC)" if n == 1 else "Second-order (dC/dt = −kC²)",
        key="order_sel",
    )
    c0 = st.slider("Initial concentration, C₀ (mol/L)", min_value=0.1, max_value=5.0, step=0.1, key="c0")
    k_unit = "s⁻¹" if order == 1 else "L/(mol·s)"
    k_ref = st.number_input(
        f"Reference rate constant, k_ref ({k_unit})",
        min_value=0.001, max_value=2.0, step=0.01, format="%.4f", key="k_ref",
    )
    temperature_k = st.slider("Reactor temperature, T (K)", min_value=250.0, max_value=450.0, step=1.0, key="temp_k")
    t_ref_k = st.number_input(
        "Reference temperature, T_ref (K)", min_value=200.0, max_value=500.0, step=1.0, key="t_ref"
    )
    activation_energy = st.slider("Activation energy, Eₐ (kJ/mol)", min_value=0.0, max_value=120.0, step=1.0, key="ea")

    st.markdown('<div class="side-group">Numerical integration</div>', unsafe_allow_html=True)
    t_final = st.slider("Simulation time, t_final (s)", min_value=5.0, max_value=100.0, step=5.0, key="t_final")
    dt = st.slider(
        "Time step size, Δt (s)",
        min_value=0.05, max_value=5.0, step=0.05, key="dt",
        help="Increase Δt (for example 2.0 to 4.0 s) to see Euler drift away from Heun and RK4.",
    )
    selected_methods = st.multiselect("Numerical methods to display", options=METHODS, key="methods")
    show_analytical = st.checkbox("Overlay exact analytical solution", key="show_exact")
    show_scipy = st.checkbox("Cross-check with SciPy solve_ivp (RK45)", key="show_scipy")

# ---------------------------------------------------------------------------
# Run the custom numerical solvers
# ---------------------------------------------------------------------------
sim = run_simulation(
    float(c0), float(k_ref), float(temperature_k), float(activation_energy),
    int(order), float(t_final), float(dt), float(t_ref_k),
)
t = np.asarray(sim["t"], dtype=float)
actual_dt = sim["dt"]
k_eff = sim["k_eff"]
stab_num = sim["euler_stability_number"]
n_steps = len(t) - 1

plot_data = {}
diverged = []
for _m in METHODS:
    plot_data[_m], _flag = masked_method(sim["methods"][_m], c0)
    if _flag:
        diverged.append(_m)

scipy_c = None
scipy_note = None
if show_scipy:
    if k_eff * t_final > 2e4:
        scipy_note = "SciPy cross-check skipped: the system is too stiff for RK45 at this temperature."
    else:
        try:
            sol = solve_ivp(
                fun=lambda ti, y: [reaction_ode(ti, y[0], k_eff, order)],
                t_span=(0.0, t_final),
                y0=[c0],
                t_eval=t,
                rtol=1e-10,
                atol=1e-12,
            )
            if sol.success and sol.y.shape[1] == len(t):
                scipy_c = sol.y[0]
            else:
                scipy_note = "SciPy cross-check did not converge for these settings."
        except Exception:  # noqa: BLE001
            scipy_note = "SciPy cross-check could not be computed for these settings."

# ---------------------------------------------------------------------------
# Header, alerts, reactor widget, KPIs
# ---------------------------------------------------------------------------
st.markdown(hero_header(), unsafe_allow_html=True)

if stab_num >= EULER_LIMIT and ("Euler" in selected_methods or "Heun" in selected_methods):
    names = " and ".join(m for m in ("Euler", "Heun") if m in selected_methods)
    st.markdown(
        callout(
            "warn",
            f"<b>Stability warning.</b> The step parameter is about {stab_num:.2f}, above the limit of 2.0. "
            f"{names} will oscillate or diverge. Reduce Δt or lower the temperature.",
        ),
        unsafe_allow_html=True,
    )
if diverged:
    st.markdown(
        callout(
            "info",
            f"<b>{', '.join(diverged)} diverged.</b> Values beyond {DIVERGENCE_FACTOR:.0e} times C₀ are hidden in the "
            "plots so the rest of the curves stay readable. The stored solver output is not changed.",
        ),
        unsafe_allow_html=True,
    )
if scipy_note:
    st.markdown(callout("info", scipy_note), unsafe_allow_html=True)

hero_series = {
    "Exact": sim["analytical"]["concentration"],
    "Euler": sim["methods"]["Euler"]["concentration"],
    "Heun": sim["methods"]["Heun"]["concentration"],
    "RK4": sim["methods"]["RK4"]["concentration"],
}
payload = hero_payload(
    t=t, dt=actual_dt, c0=c0, k_eff=k_eff, order=order,
    temperature_k=temperature_k, series=hero_series, start="RK4",
)
components.html(hero_html(payload), height=452, scrolling=False)

st.markdown(
    kpi_grid([
        kpi("Effective rate constant k(T)", f"{k_eff:.4g}", k_unit, accent=COL["reactant"]),
        kpi("Actual step size Δt", f"{actual_dt:.3f} s", f"{n_steps} steps", accent="#5AA9FF"),
        kpi("Final exact concentration", f"{sim['analytical']['concentration'][-1]:.4f}", "mol/L", accent="#FFB84D"),
        kpi("Final exact conversion", f"{100.0 * sim['analytical']['conversion'][-1]:.2f}%", f"at t = {t_final:g} s", accent=COL["product"]),
    ]),
    unsafe_allow_html=True,
)
st.markdown(stability_strip(stab_num, order, EULER_LIMIT, RK4_LIMIT), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------
tab_profiles, tab_verify, tab_convergence, tab_step, tab_sensitivity, tab_math = st.tabs(
    [
        "Reactor profiles",
        "Method comparison",
        "Convergence study",
        "Step explorer",
        "Temperature lab",
        "Equations and export",
    ]
)

dash_styles = {"Euler": "dash", "Heun": "dot", "RK4": "solid"}
markers = {"Euler": "circle", "Heun": "square", "RK4": "diamond"}

# --- Tab 1: concentration, conversion, reaction rate ------------------------
with tab_profiles:
    if not selected_methods and not show_analytical:
        st.markdown(
            callout("info", "Select at least one numerical method, or turn on the exact solution, to draw curves."),
            unsafe_allow_html=True,
        )

    c_fig, x_fig, r_fig = go.Figure(), go.Figure(), go.Figure()

    if show_analytical:
        t_dense = np.linspace(0.0, t_final, 400)
        c_dense = analytical_solution(t_dense, c0, k_eff, order)
        x_dense = 100.0 * compute_conversion(c_dense, c0)
        r_dense = compute_reaction_rate(c_dense, k_eff, order)
        for fig_, y_ in ((c_fig, c_dense), (x_fig, x_dense), (r_fig, r_dense)):
            fig_.add_trace(go.Scatter(
                x=t_dense, y=y_, mode="lines", name="Analytical (exact)",
                line=dict(color=METHOD_COLORS["Analytical"], width=2.5),
            ))

    mode = "lines+markers" if len(t) <= 60 else "lines"
    animated_ids = []
    for method in selected_methods:
        pdm = plot_data[method]
        for fig_, key_ in ((c_fig, "conc"), (x_fig, "conv"), (r_fig, "rate")):
            fig_.add_trace(go.Scatter(
                x=t, y=pdm[key_], mode=mode, name=method,
                line=dict(color=METHOD_COLORS[method], dash=dash_styles[method], width=2),
                marker=dict(symbol=markers[method], size=6),
            ))
        animated_ids.append(len(c_fig.data) - 1)

    if show_scipy and scipy_c is not None:
        c_fig.add_trace(go.Scatter(
            x=t, y=scipy_c, mode="markers", name="SciPy RK45",
            marker=dict(color=METHOD_COLORS["SciPy (RK45)"], symbol="x", size=7),
        ))

    style_fig(c_fig, "Time t (s)", "Concentration C (mol/L)", height=420)
    style_fig(x_fig, "Time t (s)", "Conversion X (%)", height=340)
    style_fig(r_fig, "Time t (s)", "Reaction rate −r_A (mol/(L·s))", height=340)

    ctl_a, ctl_b = st.columns([1, 3])
    with ctl_a:
        log_c = st.toggle("Log scale", value=False, key="log_conc", help="Plot concentration on a logarithmic axis.")
    if log_c:
        c_fig.update_yaxes(type="log")

    # Replay animation: frames reveal each numerical curve step by step
    if animated_ids:
        frame_idx = np.unique(np.linspace(0, len(t) - 1, min(60, len(t))).astype(int))
        frames = []
        for i in frame_idx:
            frames.append(go.Frame(
                name=str(int(i)),
                traces=animated_ids,
                data=[go.Scatter(x=t[: i + 1], y=plot_data[m]["conc"][: i + 1]) for m in selected_methods],
            ))
        c_fig.frames = frames
        c_fig.update_layout(updatemenus=[dict(
            type="buttons", direction="left", showactive=False,
            x=0.0, xanchor="left", y=1.16, yanchor="top", pad=dict(r=6, t=0),
            bgcolor=COL["panel"], bordercolor=COL["line"], font=dict(color=COL["text"]),
            buttons=[
                dict(label="Replay", method="animate", args=[None, dict(
                    frame=dict(duration=70, redraw=False), transition=dict(duration=0),
                    fromcurrent=False, mode="immediate")]),
                dict(label="Pause", method="animate", args=[[None], dict(
                    frame=dict(duration=0, redraw=False), transition=dict(duration=0), mode="immediate")]),
            ],
        )])

    chart_title("Concentration profile C(t)", "Press Replay to watch each method build its curve step by step.")
    stretch(st.plotly_chart, c_fig)

    left_col, right_col = st.columns(2)
    with left_col:
        chart_title("Reactant conversion X(t)")
        stretch(st.plotly_chart, x_fig)
    with right_col:
        chart_title("Reaction rate −r_A(t)")
        stretch(st.plotly_chart, r_fig)

# --- Tab 2: verification against the analytical solution --------------------
with tab_verify:
    err_fig = go.Figure()
    rows = []
    for method in METHODS:
        res = sim["methods"][method]
        m = res["metrics"]
        rows.append({
            "Method": method,
            "Theoretical order": ORDER_OF_METHOD[method],
            "f-evaluations": n_steps * STAGES_PER_STEP[method],
            "Max abs error (mol/L)": fmt_num(m["max_abs_error"]),
            "RMSE (mol/L)": fmt_num(m["rmse"]),
            "Final error |C(t_f) − C_exact|": fmt_num(m["final_abs_error"]),
            "Final relative error (%)": fmt_num(m["rel_final_error_pct"], ".4f"),
        })
        if method in selected_methods:
            err_vals = np.where(plot_data[method]["err"] > 0, plot_data[method]["err"], np.nan)
            err_fig.add_trace(go.Scatter(
                x=t, y=err_vals, mode="lines+markers" if len(t) <= 60 else "lines", name=method,
                line=dict(color=METHOD_COLORS[method], width=2.2),
                marker=dict(size=5),
            ))
    style_fig(err_fig, "Time t (s)", "Absolute error |C_num − C_exact| (mol/L)", height=400)
    err_fig.update_yaxes(type="log", exponentformat="power")

    # Headline comparison: RK4 vs Euler
    e_err = sim["methods"]["Euler"]["metrics"]["max_abs_error"]
    r_err = sim["methods"]["RK4"]["metrics"]["max_abs_error"]
    if np.isfinite(e_err) and np.isfinite(r_err) and r_err > 0 and e_err > 0:
        st.markdown(
            callout(
                "good",
                f"At Δt = {actual_dt:.3g} s, RK4's worst-case error is <b>{e_err / r_err:,.0f}×</b> smaller than "
                f"Euler's, using {STAGES_PER_STEP['RK4']}× the f-evaluations per step.",
            ),
            unsafe_allow_html=True,
        )
    elif not np.isfinite(e_err):
        st.markdown(
            callout("warn", "Euler diverged at this step size, so its error is not finite. Reduce Δt to compare."),
            unsafe_allow_html=True,
        )

    chart_title("Pointwise absolute error", "Log scale. Each method's curve sits at a different height, set by its order of accuracy.")
    stretch(st.plotly_chart, err_fig)

    chart_title("Accuracy versus cost", "Each point is one method at the current Δt. Lower and further left is better.")
    cost_fig = go.Figure()
    for method in METHODS:
        mx = sim["methods"][method]["metrics"]["max_abs_error"]
        if np.isfinite(mx) and mx > 0:
            cost_fig.add_trace(go.Scatter(
                x=[n_steps * STAGES_PER_STEP[method]], y=[mx], mode="markers+text", name=method,
                text=[method], textposition="top center",
                marker=dict(size=18, color=METHOD_COLORS[method], line=dict(color=COL["ink"], width=2)),
            ))
    style_fig(cost_fig, "f-evaluations (steps × stages)", "Max absolute error (mol/L)", height=340, hover="closest")
    cost_fig.update_xaxes(type="log")
    cost_fig.update_yaxes(type="log", exponentformat="power")
    cost_fig.update_layout(showlegend=False)
    stretch(st.plotly_chart, cost_fig)

    chart_title("Quantitative error summary")
    stretch(st.dataframe, pd.DataFrame(rows), hide_index=True)

# --- Tab 3: convergence order study ----------------------------------------
with tab_convergence:
    chart_title(
        "Empirical convergence (log-log error versus step size h)",
        "Halving h across N ∈ {10, 20, 40, 80, 160, 320} steps should give slopes near 1 for Euler, 2 for Heun and 4 for RK4.",
    )
    conv = run_convergence(float(c0), float(k_eff), int(order), float(t_final))
    if conv is None:
        st.markdown(
            callout("warn", "The convergence fit could not be computed at these settings (the problem is too stiff). Lower the temperature or the rate constant."),
            unsafe_allow_html=True,
        )
    else:
        h_vals = np.asarray(conv["h"], dtype=float)
        emp_orders = conv["empirical_orders"]
        theory = {"Euler": 1.0, "Heun": 2.0, "RK4": 4.0}

        conv_fig = go.Figure()
        for method in METHODS:
            errs = np.asarray(conv["errors"][method], dtype=float)
            ok = np.isfinite(errs) & (errs > 0)
            if not ok.any():
                continue
            slope = emp_orders[method]
            slope_str = f"{slope:.2f}" if np.isfinite(slope) else "n/a"
            # dotted reference line with the theoretical slope, anchored at the first valid point
            h0, e0 = h_vals[ok][0], errs[ok][0]
            conv_fig.add_trace(go.Scatter(
                x=h_vals, y=e0 * (h_vals / h0) ** theory[method], mode="lines", showlegend=False,
                line=dict(color=METHOD_COLORS[method], width=1, dash="dot"), opacity=0.45, hoverinfo="skip",
            ))
            conv_fig.add_trace(go.Scatter(
                x=h_vals[ok], y=errs[ok], mode="lines+markers",
                name=f"{method} (measured slope {slope_str})",
                line=dict(color=METHOD_COLORS[method], width=2.5), marker=dict(size=9),
            ))
        style_fig(conv_fig, "Step size h = Δt (s)", "Max absolute error (mol/L)", height=450)
        conv_fig.update_xaxes(type="log")
        conv_fig.update_yaxes(type="log", exponentformat="power")
        stretch(st.plotly_chart, conv_fig)
        st.caption("Dotted lines show the theoretical slopes 1, 2 and 4, anchored to each method's largest valid step.")

        def _order_text(name):
            v = emp_orders[name]
            return f"{v:.2f}" if np.isfinite(v) else "n/a"

        o1, o2, o3 = st.columns(3)
        o1.metric("Euler empirical order (theory 1.0)", _order_text("Euler"))
        o2.metric("Heun empirical order (theory 2.0)", _order_text("Heun"))
        o3.metric("RK4 empirical order (theory 4.0)", _order_text("RK4"))

# --- Tab 4: step-by-step explorer ------------------------------------------
with tab_step:
    chart_title(
        "Inspect one numerical time step",
        "Choose a method and an interval to see the slope calculations. The values come from the same solver used for the plots.",
    )
    sel_a, sel_b = st.columns([1, 2])
    with sel_a:
        method_name = st.radio("Numerical method", METHODS, horizontal=True, key="step_method")
    with sel_b:
        if n_steps <= 1:
            step_index = 0
            st.info("With these settings the run is a single step. Reduce Δt to explore several steps.")
        else:
            step_index = st.slider(
                "Time-step index i", min_value=0, max_value=n_steps - 1, value=0,
                help="Select the interval from t[i] to t[i+1].",
            )

    h = float(t[step_index + 1] - t[step_index])
    ti = float(t[step_index])
    ci = float(sim["methods"][method_name]["concentration"][step_index])
    f = lambda tt, cc: reaction_ode(tt, cc, k_eff, order)  # noqa: E731
    k1 = f(ti, ci)

    detail_col, plot_col = st.columns([1, 1])
    with detail_col:
        st.write(f"Current interval: **tᵢ = {ti:.5g} s** to **tᵢ₊₁ = {t[step_index + 1]:.5g} s**")
        st.write(f"Current numerical concentration: **Cᵢ = {ci:.8g} mol/L**, step size **h = {h:.6g} s**")

        if method_name == "Euler":
            st.latex(r"C_{i+1}=C_i+h f(t_i,C_i)")
            next_c = ci + h * k1
            st.latex(rf"C_{{i+1}}={ci:.7g}+({h:.7g})({k1:.7g})={next_c:.8g}")
            st.write(f"Slope used: **f(tᵢ,Cᵢ) = {k1:.8g}**")
        elif method_name == "Heun":
            c_pred = ci + h * k1
            k2 = f(ti + h, c_pred)
            next_c = ci + 0.5 * h * (k1 + k2)
            st.latex(r"k_1=f(t_i,C_i),\quad C_{pred}=C_i+h k_1")
            st.latex(r"k_2=f(t_{i+1},C_{pred}),\quad C_{i+1}=C_i+\frac{h}{2}(k_1+k_2)")
            st.write(f"Predictor concentration: **C_pred = {c_pred:.8g} mol/L**")
            st.write(f"Initial slope k₁ = **{k1:.8g}**, corrected slope k₂ = **{k2:.8g}**")
            st.latex(rf"C_{{i+1}}={ci:.7g}+\frac{{{h:.7g}}}{{2}}({k1:.7g}+{k2:.7g})={next_c:.8g}")
        else:
            k2 = f(ti + h / 2, ci + h * k1 / 2)
            k3 = f(ti + h / 2, ci + h * k2 / 2)
            k4 = f(ti + h, ci + h * k3)
            next_c = ci + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
            st.latex(r"k_1=f(t_i,C_i),\ k_2=f(t_i+h/2,C_i+hk_1/2)")
            st.latex(r"k_3=f(t_i+h/2,C_i+hk_2/2),\ k_4=f(t_i+h,C_i+hk_3)")
            st.latex(r"C_{i+1}=C_i+\frac{h}{6}(k_1+2k_2+2k_3+k_4)")
            st.write(f"k₁ = **{k1:.8g}** · k₂ = **{k2:.8g}** · k₃ = **{k3:.8g}** · k₄ = **{k4:.8g}**")
            st.latex(
                rf"C_{{i+1}}={ci:.7g}+\frac{{{h:.7g}}}{{6}}({k1:.5g}+2({k2:.5g})+2({k3:.5g})+{k4:.5g})={next_c:.8g}"
            )

    solver_value = float(sim["methods"][method_name]["concentration"][step_index + 1])
    exact_next = float(sim["analytical"]["concentration"][step_index + 1])

    with plot_col:
        step_fig = go.Figure()
        t_w = np.linspace(max(0.0, ti - 3 * h), min(t_final, ti + 5 * h), 120)
        step_fig.add_trace(go.Scatter(
            x=t_w, y=analytical_solution(t_w, c0, k_eff, order), mode="lines", name="Exact C(t)",
            line=dict(color=METHOD_COLORS["Analytical"], width=2),
        ))
        win = slice(max(0, step_index - 3), min(len(t), step_index + 6))
        step_c, _ = guard(sim["methods"][method_name]["concentration"][win], c0)
        step_fig.add_trace(go.Scatter(
            x=t[win], y=step_c, mode="lines+markers", name=f"{method_name} solution",
            line=dict(color=METHOD_COLORS[method_name], width=1.5, dash="dot"), marker=dict(size=6),
        ))
        def _plot_safe(v):
            return float(v) if np.isfinite(v) and abs(v) <= DIVERGENCE_FACTOR * max(c0, 1.0) else float("nan")

        ci_p, slope_start = _plot_safe(ci), _plot_safe(ci + h * k1)
        step_fig.add_trace(go.Scatter(
            x=[ti, ti + h], y=[ci_p, slope_start], mode="lines", name="Initial slope k₁",
            line=dict(color="#8A96BC", width=2, dash="dash"),
        ))
        used_end = _plot_safe(next_c)
        step_fig.add_trace(go.Scatter(
            x=[ti, ti + h], y=[ci_p, used_end], mode="lines+markers", name="Slope actually used",
            line=dict(color=METHOD_COLORS[method_name], width=3.5), marker=dict(size=8),
        ))
        step_fig.add_trace(go.Scatter(
            x=[ti, t[step_index + 1]], y=[ci_p, _plot_safe(solver_value)], mode="markers", name="Selected step",
            marker=dict(size=14, color="rgba(0,0,0,0)", line=dict(color=COL["reactant"], width=3)),
        ))
        style_fig(step_fig, "Time (s)", "Concentration (mol/L)", height=380, hover="closest")
        stretch(st.plotly_chart, step_fig)
        st.caption("Dashed grey is the slope at the start of the step. The bold line is the effective slope the method actually follows.")

    a, b, c = st.columns(3)
    a.metric("Calculated next concentration", f"{next_c:.7g} mol/L")
    b.metric("Stored solver value", f"{solver_value:.7g} mol/L")
    c.metric("Analytical value at next step", f"{exact_next:.7g} mol/L")
    st.caption(
        "Small differences in the last displayed digits can come from rounding in the explanation; "
        "the solver keeps full floating-point precision."
    )

# --- Tab 5: temperature sensitivity ----------------------------------------
with tab_sensitivity:
    chart_title(
        "How does temperature change reactor performance?",
        "The effective rate constant is recomputed with the Arrhenius relation at each temperature while every other input stays fixed.",
    )
    low_col, high_col, count_col, btn_col = st.columns([1, 1, 1.2, 1])
    with low_col:
        temp_low = st.number_input("Minimum temperature (K)", min_value=200.0, max_value=600.0, step=5.0, key="sweep_low")
    with high_col:
        temp_high = st.number_input("Maximum temperature (K)", min_value=200.0, max_value=600.0, step=5.0, key="sweep_high")
    with count_col:
        temp_count = st.slider("Number of temperature cases", min_value=5, max_value=31, value=13, step=2)
    with btn_col:
        st.write("")
        stretch(st.button, "Center on current T", key="center_sweep", on_click=center_sweep)
    sweep_method = st.radio("Method used for the sweep", ["Analytical", "Euler", "Heun", "RK4"], index=3, horizontal=True, key="sweep_method")

    if temp_high <= temp_low:
        st.markdown(callout("warn", "Maximum temperature must be greater than minimum temperature."), unsafe_allow_html=True)
    else:
        temperatures = np.linspace(temp_low, temp_high, temp_count)
        sweep_rows = []
        for temp in temperatures:
            sweep_sim = run_simulation(
                float(c0), float(k_ref), float(temp), float(activation_energy),
                int(order), float(t_final), float(dt), float(t_ref_k),
            )
            if sweep_method == "Analytical":
                c_end = float(sweep_sim["analytical"]["concentration"][-1])
            else:
                c_end = float(sweep_sim["methods"][sweep_method]["concentration"][-1])
            if not np.isfinite(c_end) or abs(c_end) > DIVERGENCE_FACTOR * max(c0, 1.0):
                c_end = float("nan")
            sweep_rows.append({
                "Temperature (K)": float(temp),
                "Effective k(T)": sweep_sim["k_eff"],
                "Final concentration (mol/L)": c_end,
                "Final conversion (%)": 100.0 * (c0 - c_end) / c0,
            })
        sweep_df = pd.DataFrame(sweep_rows)

        s_left, s_right = st.columns(2)
        with s_left:
            chart_title("Final conversion versus temperature")
            sweep_fig = go.Figure()
            sweep_fig.add_trace(go.Scatter(
                x=sweep_df["Temperature (K)"], y=sweep_df["Final conversion (%)"], mode="lines+markers",
                name=f"{sweep_method} conversion",
                line=dict(color=COL["product"], width=3), marker=dict(size=8),
                fill="tozeroy", fillcolor="rgba(47,224,200,.10)",
            ))
            sweep_fig.add_vline(x=float(temperature_k), line_dash="dash", line_color=COL["reactant"], annotation_text="Current T")
            style_fig(sweep_fig, "Temperature (K)", "Final conversion (%)", height=380)
            sweep_fig.update_layout(showlegend=False)
            stretch(st.plotly_chart, sweep_fig)
        with s_right:
            chart_title("Arrhenius rate constant k(T)")
            k_fig = go.Figure()
            k_fig.add_trace(go.Scatter(
                x=sweep_df["Temperature (K)"], y=sweep_df["Effective k(T)"], mode="lines+markers", name="k(T)",
                line=dict(color=COL["reactant"], width=3), marker=dict(size=8),
            ))
            k_fig.add_vline(x=float(temperature_k), line_dash="dash", line_color=COL["text"], annotation_text="Current T")
            style_fig(k_fig, "Temperature (K)", f"k(T) ({k_unit})", height=380)
            k_fig.update_yaxes(type="log", exponentformat="power")
            k_fig.update_layout(showlegend=False)
            stretch(st.plotly_chart, k_fig)

        # Conversion map from the exact solution (cheap and vectorised)
        chart_title(
            "Conversion map: temperature and time (exact solution)",
            "Brighter means more reactant converted. The dashed line marks the current reactor temperature.",
        )
        map_T = np.linspace(temp_low, temp_high, 60)
        map_t = np.linspace(0.0, t_final, 60)
        z = np.zeros((len(map_T), len(map_t)))
        for row_i, temp in enumerate(map_T):
            k_row = arrhenius_rate_constant(float(k_ref), float(temp), float(activation_energy), float(t_ref_k))
            c_row = analytical_solution(map_t, c0, k_row, order)
            z[row_i, :] = 100.0 * compute_conversion(c_row, c0)
        heat = go.Figure(go.Heatmap(
            z=z, x=map_t, y=map_T, zmin=0, zmax=100,
            colorscale=[[0.0, "#0F1636"], [0.35, "#5A2FA8"], [0.7, "#D96BFF"], [1.0, "#2FE0C8"]],
            colorbar=dict(title="X (%)", outlinewidth=0),
            hovertemplate="t = %{x:.1f} s<br>T = %{y:.1f} K<br>X = %{z:.1f}%<extra></extra>",
        ))
        heat.add_hline(y=float(temperature_k), line_dash="dash", line_color="#E6EBF7")
        style_fig(heat, "Time t (s)", "Temperature (K)", height=400, hover="closest")
        heat.update_layout(showlegend=False)
        stretch(st.plotly_chart, heat)

        stretch(st.dataframe, sweep_df, hide_index=True)
        st.download_button(
            "Download temperature sweep (CSV)",
            sweep_df.to_csv(index=False).encode("utf-8"),
            file_name="reactor_temperature_sweep.csv",
            mime="text/csv",
        )
        st.markdown(
            callout(
                "info",
                "With a positive activation energy, raising the temperature raises k(T), so the reactant is consumed "
                "faster over the same batch time. The method and time step can also change the computed conversion.",
            ),
            unsafe_allow_html=True,
        )

# --- Tab 6: governing equations and CSV export ------------------------------
with tab_math:
    chart_title("Governing mathematical model")
    st.latex(r"\frac{dC}{dt} = -k(T)\, C^n, \qquad C(0) = C_0")
    st.latex(
        r"k(T) = k_{\mathrm{ref}} \exp\!\left[-\frac{E_a}{R}\left(\frac{1}{T} - \frac{1}{T_{\mathrm{ref}}}\right)\right], "
        r"\qquad R = 8.3145\ \mathrm{J/(mol\cdot K)}"
    )
    st.markdown("**Exact analytical solutions**")
    st.latex(
        r"\text{1st order } (n=1):\quad C(t) = C_0 e^{-kt} "
        r"\qquad\qquad "
        r"\text{2nd order } (n=2):\quad C(t) = \frac{C_0}{1 + k C_0 t}"
    )
    st.markdown("**Derived profiles**")
    st.latex(r"X(t) = \frac{C_0 - C(t)}{C_0}, \qquad -r_A(t) = k(T)\, C(t)^n")

    chart_title("Export simulation data")
    df_export = pd.DataFrame({
        "time_s": t,
        "C_exact_mol_L": sim["analytical"]["concentration"],
        "C_euler_mol_L": sim["methods"]["Euler"]["concentration"],
        "C_heun_mol_L": sim["methods"]["Heun"]["concentration"],
        "C_rk4_mol_L": sim["methods"]["RK4"]["concentration"],
        "X_exact": sim["analytical"]["conversion"],
        "rate_exact_mol_L_s": sim["analytical"]["reaction_rate"],
        "err_euler": sim["methods"]["Euler"]["abs_error"],
        "err_heun": sim["methods"]["Heun"]["abs_error"],
        "err_rk4": sim["methods"]["RK4"]["abs_error"],
    })
    stretch(st.dataframe, df_export.head(15), hide_index=True)
    st.download_button(
        label="Download full simulation results (CSV)",
        data=df_export.to_csv(index=False).encode("utf-8"),
        file_name=f"batch_reactor_order{order}_dt{actual_dt:.2f}.csv",
        mime="text/csv",
    )
