"""Streamlit dashboard: Monte Carlo valuation of an investment project.

Run it with:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from montecarlo import convergence, distributions, landscape, model, stats
from montecarlo.reading import reading
from montecarlo.simulation import DEFAULT_SEED, INPUT_NAMES, npv_from_inputs, run_simulation
from scenarios import lesson2, lesson3, lesson4

LESSONS = {
    "Lesson 2 — independent normals": lesson2,
    "Lesson 3 — justified distributions": lesson3,
    "Lesson 4 — price–demand correlation": lesson4,
}
DISTRIBUTIONS = {
    "constant": "Constant",
    "normal": "Normal",
    "pert": "PERT",
    "triangular": "Triangular",
    "lognormal": "Lognormal",
}
# For each uncertain input: label, unit, base case key and number format.
INPUTS = {
    "price": ("Price", "€ / unit", "base_price", "%.2f"),
    "demand": ("Demand", "units / year", "base_volume", "%.0f"),
    "variable_cost": ("Variable cost", "€ / unit", "base_variable_cost", "%.4f"),
    "fixed_costs": ("Fixed costs", "€ / year", "base_fixed_costs", "%.0f"),
}


# ---------------------------------------------------------------- sidebar


def load_scenario(scenario):
    """Fill the sidebar with the base case and the assumptions of a lesson."""
    state = st.session_state
    base = model.BASE_CASE
    state["investment"] = float(base["investment"])
    state["years"] = int(base["years"])
    state["discount_rate_pct"] = base["discount_rate"] * 100
    state["base_volume"] = float(base["volume"])
    state["base_price"] = float(base["price"])
    state["base_variable_cost"] = float(base["variable_cost"])
    state["base_fixed_costs"] = float(base["fixed_costs"])

    for name in INPUT_NAMES:
        for parameter, value in scenario["inputs"][name].items():
            if parameter != "value":  # a Constant uses the base case value
                state[f"{name}_{parameter}"] = value if parameter == "dist" else float(value)

    capacity = scenario.get("capacity")
    state["use_capacity"] = capacity is not None
    if capacity is not None:
        state["capacity"] = float(capacity)
    state["rho"] = float(scenario.get("correlations", {}).get(("price", "demand"), 0.0))


def number(container, label, key, default, **options):
    """Number field that remembers its value under `key`."""
    st.session_state.setdefault(key, default)
    return container.number_input(label, key=key, **options)


def distribution_inputs(name, base_value):
    """Widgets of one uncertain input; returns its distribution spec."""
    label, unit, _, number_format = INPUTS[name]
    st.session_state.setdefault(f"{name}_dist", "constant")
    kind = st.selectbox(
        f"{label} ({unit})",
        list(DISTRIBUTIONS),
        format_func=DISTRIBUTIONS.get,
        key=f"{name}_dist",
    )

    if kind == "constant":
        st.caption(f"Stays at its base case value ({base_value:,.2f}).")
        return {"dist": "constant", "value": base_value}

    if kind in ("normal", "lognormal"):
        left, right = st.columns(2)
        spec = {
            "dist": kind,
            "mean": number(left, "Mean", f"{name}_mean", base_value, format=number_format),
            "sd": number(right, "SD", f"{name}_sd", 0.05 * base_value, format=number_format),
        }
        if kind == "lognormal":
            st.caption(
                "Lognormal: Mean and SD are those of the input itself, in its own "
                "unit, not those of its logarithm."
            )
        return spec

    left, middle, right = st.columns(3)
    return {
        "dist": kind,
        "min": number(left, "Min", f"{name}_min", 0.9 * base_value, format=number_format),
        "mode": number(middle, "Mode", f"{name}_mode", base_value, format=number_format),
        "max": number(right, "Max", f"{name}_max", 1.1 * base_value, format=number_format),
    }


def sidebar():
    """Draw the sidebar; return the scenario, the base case inputs and the run settings."""
    with st.sidebar:
        st.header("Scenarios")
        for label, lesson in LESSONS.items():
            st.button(label, on_click=load_scenario, args=(lesson.SCENARIO,), width="stretch")

        st.header("Base case")
        investment = number(st, "Initial investment (€)", "investment", 0.0, format="%.0f")
        years = number(st, "Project life (years)", "years", 5, min_value=1, max_value=50)
        discount_rate = number(st, "Discount rate (%)", "discount_rate_pct", 10.0, min_value=0.0) / 100
        base_inputs = {
            "demand": number(st, "Volume (units / year)", "base_volume", 0.0, format="%.0f"),
            "price": number(st, "Price (€ / unit)", "base_price", 0.0),
            "variable_cost": number(st, "Variable cost (€ / unit)", "base_variable_cost", 0.0),
            "fixed_costs": number(st, "Fixed costs (€ / year)", "base_fixed_costs", 0.0, format="%.0f"),
        }

        st.header("Uncertain inputs")
        specs = {name: distribution_inputs(name, base_inputs[name]) for name in INPUT_NAMES}

        st.header("Capacity")
        st.session_state.setdefault("use_capacity", False)
        capacity = None
        if st.checkbox("Volume sold = min(demand, capacity)", key="use_capacity"):
            capacity = number(st, "Capacity (units / year)", "capacity", 17_000.0, format="%.0f")

        st.header("Price–demand correlation")
        rho = number(st, "Correlation ρ", "rho", 0.0, step=0.05, format="%.2f")
        st.caption(
            "Describes how price and demand move together (Gaussian copula). "
            "It is not a sensitivity: see the tornado chart for that."
        )

        st.header("Simulation")
        n_iterations = number(
            st, "Iterations", "n_iterations", 100_000, min_value=1_000, max_value=1_000_000, step=5_000
        )
        seed = number(st, "Seed", "seed", DEFAULT_SEED, min_value=0)

    scenario = {
        "name": "Dashboard scenario",
        "inputs": specs,
        "capacity": capacity,
        "correlations": {("price", "demand"): rho},
        "investment": investment,
        "discount_rate": discount_rate,
        "years": years,
    }
    return scenario, base_inputs, n_iterations, seed


def input_errors(scenario):
    """Clear messages for every invalid input (empty list if all is valid)."""
    errors = []
    for name in INPUT_NAMES:
        try:
            distributions.from_spec(scenario["inputs"][name])
        except ValueError as error:
            errors.append(f"{INPUTS[name][0]} — {error}")
    rho = scenario["correlations"][("price", "demand")]
    if abs(rho) >= 1:
        errors.append(f"Correlation — ρ must be strictly between −1 and 1 (got {rho:g}).")
    if scenario["capacity"] is not None and scenario["capacity"] <= 0:
        errors.append("Capacity — it must be > 0.")
    return errors


# ----------------------------------------------------------------- charts


def chart_colors():
    """Chart colours for the light or dark theme (colour-blind safe palette)."""
    if getattr(st.context.theme, "type", "light") == "dark":
        return {
            "blue": "#3987e5", "orange": "#d95926", "aqua": "#199e70", "ink": "#c3c2b7",
            "neutral": "#7a7974", "surface": "#6b6a64", "band": "rgba(57, 135, 229, 0.28)",
        }
    return {
        "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "ink": "#52514e",
        "neutral": "#9c9b95", "surface": "#b9b8b0", "band": "rgba(42, 120, 214, 0.22)",
    }


def histogram_figure(npvs, base_npv, mean_npv, colors):
    counts, edges = np.histogram(npvs, bins=60)
    shares = counts / len(npvs)
    figure = go.Figure(
        go.Bar(
            x=(edges[:-1] + edges[1:]) / 2,
            y=shares,
            width=np.diff(edges) * 0.9,
            marker_color=colors["blue"],
            customdata=np.column_stack([edges[:-1], edges[1:]]),
            hovertemplate="NPV from %{customdata[0]:,.0f} € to %{customdata[1]:,.0f} €"
            "<br>%{y:.1%} of scenarios<extra></extra>",
            showlegend=False,
        )
    )
    top = shares.max() * 1.05
    reference_lines = [
        ("NPV = 0", 0.0, colors["ink"], "solid"),
        (f"Base case: {base_npv:,.0f} €", base_npv, colors["orange"], "dash"),
        (f"Mean: {mean_npv:,.0f} €", mean_npv, colors["aqua"], "dot"),
    ]
    for label, x, color, dash in reference_lines:
        figure.add_trace(
            go.Scatter(
                x=[x, x], y=[0, top], mode="lines", name=label,
                line=dict(color=color, width=2, dash=dash), hoverinfo="name",
            )
        )
    figure.update_layout(
        xaxis=dict(title="NPV (€)", tickformat=",.0f"),
        yaxis=dict(title="Share of scenarios", tickformat=".0%"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=10, r=10, t=40, b=10),
        height=380,
    )
    return figure


def cdf_figure(npvs, prob_negative, colors):
    probabilities = np.linspace(0, 1, 501)
    figure = go.Figure(
        go.Scatter(
            x=np.quantile(npvs, probabilities),
            y=probabilities,
            mode="lines",
            line=dict(color=colors["blue"], width=2),
            hovertemplate="%{y:.1%} of scenarios have an NPV below %{x:,.0f} €<extra></extra>",
            showlegend=False,
        )
    )
    figure.add_vline(x=0, line=dict(color=colors["ink"], width=1))
    figure.add_trace(
        go.Scatter(
            x=[0], y=[prob_negative], mode="markers+text",
            marker=dict(color=colors["blue"], size=10),
            text=[f"P(NPV < 0) = {prob_negative:.1%}  "], textposition="top left",
            hoverinfo="skip", showlegend=False,
        )
    )
    figure.update_layout(
        xaxis=dict(title="NPV (€)", tickformat=",.0f"),
        yaxis=dict(title="Cumulative probability", tickformat=".0%", range=[0, 1.02]),
        margin=dict(l=10, r=10, t=40, b=10),
        height=380,
    )
    return figure


def tornado_figure(table, base_npv, colors):
    table = table.iloc[::-1]  # Plotly draws the first row at the bottom
    labels = [INPUTS[name][0] for name in table["input"]]
    figure = go.Figure()
    for column, percentile, color in (
        ("npv_at_p10", "p10", colors["blue"]),
        ("npv_at_p90", "p90", colors["orange"]),
    ):
        figure.add_trace(
            go.Bar(
                y=labels,
                x=table[column] - base_npv,
                base=base_npv,
                orientation="h",
                width=0.4,
                name=f"Input at its {percentile.upper()}",
                marker_color=color,
                text=[f"{value:,.0f} €" for value in table[column]],
                textposition="outside",
                cliponaxis=False,
                customdata=table[percentile],
                hovertemplate="%{y} = %{customdata:,.2f}<br>NPV = %{text}<extra></extra>",
            )
        )
    figure.add_vline(
        x=base_npv,
        line=dict(color=colors["ink"], width=1),
        annotation_text=f"Base case: {base_npv:,.0f} €",
        annotation_position="top",
    )
    lowest = min(table["npv_at_p10"].min(), table["npv_at_p90"].min())
    highest = max(table["npv_at_p10"].max(), table["npv_at_p90"].max())
    padding = 0.2 * (highest - lowest)  # room for the value labels
    figure.update_layout(
        barmode="overlay",
        xaxis=dict(title="NPV (€)", tickformat=",.0f", range=[lowest - padding, highest + padding]),
        legend=dict(orientation="h", yanchor="bottom", y=1.1, x=0),
        margin=dict(l=10, r=10, t=60, b=10),
        height=140 + 60 * len(table),
    )
    return figure


def convergence_traces(n, line_n, mean, margin, edges, densities, exact_mean, colors):
    """Traces of one animation frame: the first n scenarios.

    Left: running mean and 95 % band up to n. Right: density of the first n
    NPVs (counts per bin only, never the points). Every frame has the same
    traces in the same order.
    """
    shown = line_n[line_n <= n]
    rows = shown - 1  # position of "first n scenarios" in the running arrays
    left, right = dict(xaxis="x", yaxis="y"), dict(xaxis="x2", yaxis="y2")
    traces = [
        go.Scatter(x=shown, y=mean[rows] - margin[rows], mode="lines", line=dict(width=0),
                   showlegend=False, hoverinfo="skip", **left),
        go.Scatter(x=shown, y=mean[rows] + margin[rows], mode="lines", line=dict(width=0),
                   fill="tonexty", fillcolor=colors["band"], hoverinfo="skip",
                   name="95 % band: mean ± 1.96 × SD / √n", **left),
        go.Scatter(x=shown, y=mean[rows], mode="lines", line=dict(color=colors["blue"], width=2),
                   name="Running mean NPV", customdata=margin[rows],
                   hovertemplate="n = %{x:,}<br>Mean NPV %{y:,.0f} € ± %{customdata:,.0f} €"
                   "<extra></extra>", **left),
    ]
    if exact_mean is not None:
        traces.append(
            go.Scatter(x=[line_n[0], line_n[-1]], y=[exact_mean, exact_mean], mode="lines",
                       line=dict(color=colors["orange"], width=2, dash="dash"),
                       name=f"Analytical mean NPV: {exact_mean:,.0f} €",
                       hoverinfo="skip", **left)
        )
    widths = np.diff(edges)
    traces.append(
        go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=densities[n], width=0.92 * widths,
               marker_color=colors["blue"], showlegend=False, name="Density",
               customdata=densities[n] * widths,
               hovertemplate="NPV %{x:,.0f} €<br>%{customdata:.1%} of the first n scenarios"
               "<extra></extra>", **right)
    )
    traces.append(
        go.Scatter(x=[edges[-1]], y=[max(max(d) for d in densities.values()) * 1.08],
                   mode="text", text=[f"n = {n:,}"], textposition="bottom left",
                   textfont=dict(color=colors["ink"], size=13), showlegend=False,
                   hoverinfo="skip", **right)
    )
    return traces


def convergence_figure(npvs, exact_mean, colors):
    """Animated convergence of the mean NPV, with the histogram of the first n scenarios."""
    n_total = len(npvs)
    mean, margin = convergence.running_mean_and_margin(npvs)
    frame_n = convergence.log_grid(n_total, convergence.FRAMES)
    line_n = np.union1d(convergence.log_grid(n_total, convergence.LINE_POINTS), frame_n)
    edges = convergence.histogram_edges(npvs)
    densities = {n: convergence.density(npvs[:n], edges) for n in frame_n}

    def traces(n):
        return convergence_traces(n, line_n, mean, margin, edges, densities, exact_mean, colors)

    figure = make_subplots(
        rows=1, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.09,
        subplot_titles=("Running mean NPV of the first n scenarios",
                        "NPV density of the first n scenarios"),
    )
    figure.add_traces(traces(n_total))  # the page opens on the last frame
    figure.frames = [go.Frame(data=traces(n), name=str(n)) for n in frame_n]

    rows = line_n - 1
    lows = [(mean[rows] - margin[rows]).min()] + ([exact_mean] if exact_mean is not None else [])
    highs = [(mean[rows] + margin[rows]).max()] + ([exact_mean] if exact_mean is not None else [])
    padding = 0.05 * (max(highs) - min(lows))
    powers = [10**k for k in range(2, 7) if line_n[0] <= 10**k <= n_total]
    top_density = max(max(d) for d in densities.values()) * 1.12
    figure.update_layout(
        xaxis=dict(type="log", range=[np.log10(line_n[0]), np.log10(n_total)],
                   tickvals=powers, ticktext=[f"{p:,}" for p in powers],
                   title="Number of scenarios n (log scale)"),
        yaxis=dict(title="Mean NPV (€)", tickformat=",.0f",
                   range=[min(lows) - padding, max(highs) + padding]),
        xaxis2=dict(title="NPV (€)", tickformat="~s", range=[edges[0], edges[-1]]),
        yaxis2=dict(title="Density (area = 1)", showticklabels=False, range=[0, top_density]),
        updatemenus=[
            dict(
                type="buttons", showactive=False, x=0, xanchor="left", y=1.14, yanchor="bottom",
                buttons=[
                    dict(
                        label="▶ Play", method="animate",
                        args=[[str(n) for n in frame_n],
                              dict(frame=dict(duration=120, redraw=True),
                                   transition=dict(duration=0), mode="immediate")],
                    )
                ],
            )
        ],
        legend=dict(orientation="h", yanchor="top", y=-0.2, x=0),
        margin=dict(l=10, r=10, t=80, b=10),
        height=500,
    )
    return figure


def flat_surface(x, y, z, color, name, opacity):
    """Single-colour surface (used for the NPV = 0 plane and the capacity wall)."""
    return go.Surface(
        x=x, y=y, z=z, colorscale=[[0, color], [1, color]], showscale=False,
        opacity=opacity, name=name, showlegend=True, hoverinfo="skip",
    )


def landscape_figure(points, scenario, base_inputs, colors):
    """3D view: NPV surface, NPV = 0 plane, capacity wall and simulated scenarios."""
    capacity = scenario.get("capacity")
    prices = landscape.axis_values(points["price"].min(), points["price"].max())
    volumes = landscape.axis_values(
        points["volume"].min(), max(points["demand"].max(), capacity or 0)
    )
    surface = landscape.npv_surface(scenario, base_inputs, prices, volumes)
    low = min(surface.min(), points["npv"].min())
    high = max(surface.max(), points["npv"].max())
    corners = ([prices[0], prices[-1]], [prices[0], prices[-1]])

    figure = go.Figure()
    figure.add_trace(
        go.Surface(
            x=prices, y=volumes, z=surface,
            colorscale=[[0, colors["surface"]], [1, colors["surface"]]], showscale=False,
            opacity=0.5, name="NPV, costs at base case", showlegend=True,
            hovertemplate="Price %{x:.2f} €<br>Volume %{y:,.0f}<br>NPV %{z:,.0f} €"
            "<extra>Costs at base case</extra>",
        )
    )
    figure.add_trace(
        flat_surface(
            x=corners, y=([volumes[0]] * 2, [volumes[-1]] * 2), z=np.zeros((2, 2)),
            color=colors["ink"], name="NPV = 0", opacity=0.25,
        )
    )
    break_even_prices, break_even_volumes = landscape.break_even_curve(
        scenario, base_inputs, prices, volumes
    )
    # Drawn 0.5 % of the axis height above the NPV = 0 plane, for display only:
    # exactly on the plane, the two surfaces hide it in places.
    lift = 0.005 * (high - low)
    figure.add_trace(
        go.Scatter3d(
            x=break_even_prices, y=break_even_volumes, z=np.full(len(break_even_prices), lift),
            mode="lines", line=dict(color=colors["ink"], width=12), name="Break-even (NPV = 0)",
            hovertemplate="Break-even price %{x:.2f} € at volume %{y:,.0f}<extra></extra>",
        )
    )
    if capacity is not None:
        figure.add_trace(
            flat_surface(
                x=corners, y=([capacity] * 2, [capacity] * 2), z=([low] * 2, [high] * 2),
                color=colors["aqua"], name=f"Capacity cap: volume sold ≤ {capacity:,.0f} units", opacity=0.3,
            )
        )
    figure.add_trace(
        go.Scatter3d(
            x=points["price"], y=points["volume"], z=points["npv"],
            mode="markers", name="Simulated scenarios",
            marker=dict(
                size=3, opacity=0.55, color=points["variable_cost"],
                cmid=base_inputs["variable_cost"],
                colorscale=[[0, colors["blue"]], [0.5, colors["neutral"]], [1, colors["orange"]]],
                colorbar=dict(
                    title=dict(text="Variable cost (€ / unit)", side="top"), orientation="h",
                    thickness=12, len=0.6, y=-0.02, yanchor="top",
                ),
            ),
            customdata=points["variable_cost"],
            hovertemplate="Price %{x:.2f} €<br>Volume %{y:,.0f}<br>Variable cost "
            "%{customdata:.2f} €<br>NPV %{z:,.0f} €<extra>Scenario</extra>",
        )
    )
    figure.update_layout(
        scene=dict(
            xaxis=dict(title="Price (€ / unit)"),
            yaxis=dict(title="Volume sold (units / year)", tickformat=",.0f"),
            # Short tick labels (−200k, 400k) so they are never cut at the edge.
            zaxis=dict(title=dict(text="NPV (€)", font=dict(size=14)), tickformat="~s"),
            # Camera far enough and a flatter box so every axis label stays in the frame.
            aspectmode="manual",
            aspectratio=dict(x=1, y=1, z=0.75),
            # The whole camera moves by (−0.07, −0.07, 0): the box shifts right in the
            # frame, leaving room on the left for the vertical axis title.
            camera=dict(
                eye=dict(x=1.83, y=-1.97, z=0.8), center=dict(x=-0.07, y=-0.07, z=0)
            ),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        margin=dict(l=0, r=0, t=30, b=70),
        height=560,
    )
    return figure


# ------------------------------------------------------- tables and text


def statistics_table(summary, npvs, base_npv):
    def euros(value):
        return f"{value:,.0f} €"

    mean_margin = stats.margin_95(summary["se_mean"])
    prob_margin = stats.margin_95(summary["se_prob_negative"])
    rows = [
        ("Base case NPV (deterministic)", euros(base_npv), ""),
        ("Mean NPV", euros(summary["mean"]), f"± {euros(mean_margin)}"),
        ("Standard deviation", euros(summary["sd"]), ""),
        ("P5", euros(summary["p5"]), ""),
        ("P50 (median)", euros(summary["p50"]), ""),
        ("P95", euros(summary["p95"]), ""),
        ("Minimum", euros(npvs.min()), ""),
        ("Maximum", euros(npvs.max()), ""),
        ("P(NPV < 0)", f"{summary['prob_negative']:.1%}", f"± {prob_margin * 100:.1f} pt"),
        ("Iterations", f"{summary['n']:,}", ""),
    ]
    return pd.DataFrame(rows, columns=["Statistic", "Value", "95 % margin of error"])


def landscape_table(summary, n_plotted):
    """Statistics of the landscape simulation (all scenarios, not only the plotted ones)."""
    mean_margin = stats.margin_95(summary["se_mean"])
    prob_margin = stats.margin_95(summary["se_prob_negative"])
    space = " "  # non-breaking space: "119,262 €" never wraps before the €
    rows = [
        ("Mean NPV", f"{summary['mean']:,.0f}{space}€", f"±{space}{mean_margin:,.0f}{space}€"),
        ("Standard deviation", f"{summary['sd']:,.0f}{space}€", ""),
        ("P(NPV < 0)", f"{summary['prob_negative']:.1%}", f"±{space}{prob_margin * 100:.1f}{space}pt"),
        ("Iterations", f"{summary['n']:,}", ""),
        ("Points plotted", f"{n_plotted:,}", ""),
    ]
    table = pd.DataFrame(rows, columns=["Statistic", "Value", "95 % Monte Carlo margin"])
    return table.set_index("Statistic")


@st.cache_data(show_spinner=False)
def landscape_draws(scenario, rho, n_iterations, seed):
    """Cached simulation of the landscape: one cache entry per value of rho."""
    return landscape.simulate(scenario, rho, n_iterations, seed)


def convergence_section(draws, scenario, colors):
    """Convergence of the page's own simulation (sidebar scenario, rho included)."""
    st.subheader("Monte Carlo convergence")
    npvs = draws["npv"].to_numpy()  # in the order of the draws
    exact_mean = convergence.documented_exact_mean(scenario, LESSONS.values())
    st.plotly_chart(convergence_figure(npvs, exact_mean, colors), width="stretch")

    _, margin = convergence.running_mean_and_margin(npvs)
    n_total = len(npvs)
    margin_1000, margin_final = margin[999], margin[-1]
    sd_1000, sd_final = margin_1000 * np.sqrt(1_000) / stats.Z_95, margin_final * np.sqrt(n_total) / stats.Z_95
    if margin_final == 0:  # every input constant
        st.markdown("Every scenario gives the same NPV: the 95 % Monte Carlo margin is 0 for any n.")
    else:
        st.markdown(
            f"With 1,000 scenarios, the 95 % Monte Carlo margin on the mean NPV is "
            f"**± {margin_1000:,.0f} €**; with all {n_total:,} scenarios it is "
            f"**± {margin_final:,.0f} €**, {margin_1000 / margin_final:.2f} times narrower. "
            f"Compare with √({n_total:,} / 1,000) = {np.sqrt(n_total / 1_000):.2f}: the margin "
            f"shrinks like 1/√n. The gap between the two ratios comes from the SD, estimated at "
            f"{sd_1000:,.0f} € on the first 1,000 scenarios and {sd_final:,.0f} € on all of them."
        )
    reference = (
        "Dashed line: the analytical (exact) mean NPV of this configuration, which the "
        "running mean should approach."
        if exact_mean is not None
        else "No analytical mean is available for this configuration, so no reference line "
        "is drawn."
    )
    st.caption(
        "Scenarios are taken in the order they were drawn. Band: running mean ± 1.96 × SD / √n, "
        "SD with ddof = 1. Right: density of the NPV of the first n scenarios, with fixed bins "
        f"and a fixed scale. {reference} Press Play to grow n from 100."
    )


def landscape_section(scenario, base_inputs, n_iterations, seed, colors):
    st.subheader("NPV landscape (3D)")
    sidebar_rho = scenario["correlations"][("price", "demand")]
    rho = 0.0
    if sidebar_rho == 0:
        st.caption(
            "The sidebar ρ is 0: price and demand are independent, so there is no "
            "correlation to compare with ρ = 0. Set ρ in the sidebar to compare."
        )
    else:
        sidebar_label = f"ρ = {sidebar_rho:.2f} (sidebar)".replace("-", "−")
        choice = st.radio(
            "Price–demand correlation in this view",
            ["sidebar", "independent"],
            format_func={"sidebar": sidebar_label, "independent": "ρ = 0 (independent)"}.get,
            key="landscape_rho",
            horizontal=True,
        )
        if choice == "sidebar":
            rho = sidebar_rho
    draws = landscape_draws(scenario, rho, n_iterations, seed)
    points = landscape.subsample(draws, seed=seed)
    summary = stats.summarize(draws["npv"])  # full simulation, not the plotted points

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(landscape_figure(points, scenario, base_inputs, colors), width="stretch")
    with right:
        st.table(landscape_table(summary, len(points)))  # static table: headers wrap
        st.caption(
            "Computed on all simulated scenarios. The correlation describes how price and "
            "demand move together; it is not a sensitivity."
        )
    st.caption(
        f"Grey surface: deterministic NPV with variable cost ({base_inputs['variable_cost']:,.2f} €) "
        f"and fixed costs ({base_inputs['fixed_costs']:,.0f} €) at their base case value. "
        "Each point is one simulated scenario at its actual NPV: blue points have a variable "
        "cost below the base case, which lifts them above the surface (when fixed costs are "
        "constant); orange points the opposite. Thick line: break-even, where the surface "
        "crosses NPV = 0. This view uses the sidebar scenario; the switch above can only "
        "replace its ρ by 0."
    )


# ------------------------------------------------------------------- page


def main():
    st.set_page_config(page_title="Monte Carlo valuation", page_icon="🎲", layout="wide")
    if "investment" not in st.session_state:
        load_scenario(lesson4.SCENARIO)  # first opening: start from lesson 4

    scenario, base_inputs, n_iterations, seed = sidebar()

    st.title("Monte Carlo valuation of an investment project")
    st.caption(
        "NPV = −Investment + annual cash flow × annuity factor, simulated under uncertainty "
        "on price, demand and costs."
    )

    errors = input_errors(scenario)
    if errors:
        for error in errors:
            st.error(error)
        st.stop()

    draws = run_simulation(scenario, n_iterations, seed)
    npvs = draws["npv"].to_numpy()
    summary = stats.summarize(npvs)
    base_npv = float(npv_from_inputs(scenario, **base_inputs))
    tornado_table = stats.tornado(scenario, base_inputs)
    colors = chart_colors()

    # KPI cards
    mean_margin = stats.margin_95(summary["se_mean"])
    prob_margin = stats.margin_95(summary["se_prob_negative"])
    cards = st.columns(4)
    cards[0].metric("Mean NPV", f"{summary['mean']:,.0f} €", border=True)
    cards[0].caption(f"± {mean_margin:,.0f} € (95 % margin of error)")
    cards[1].metric("P(NPV < 0)", f"{summary['prob_negative']:.1%}", border=True)
    cards[1].caption(f"± {prob_margin * 100:.1f} pt (95 % margin of error)")
    cards[2].metric("P5", f"{summary['p5']:,.0f} €", border=True)
    cards[2].caption("5 % of scenarios are below")
    cards[3].metric("P95", f"{summary['p95']:,.0f} €", border=True)
    cards[3].caption("5 % of scenarios are above")

    left, right = st.columns(2)
    with left:
        st.subheader("NPV distribution")
        st.plotly_chart(histogram_figure(npvs, base_npv, summary["mean"], colors), width="stretch")
    with right:
        st.subheader("Cumulative distribution (CDF)")
        st.plotly_chart(cdf_figure(npvs, summary["prob_negative"], colors), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Statistics")
        st.dataframe(statistics_table(summary, npvs, base_npv), hide_index=True, width="stretch")
    with right:
        st.subheader("Tornado chart (sensitivity)")
        if len(tornado_table) == 0:
            st.info("Every input is constant: there is no sensitivity to show.")
        else:
            st.plotly_chart(tornado_figure(tornado_table, base_npv, colors), width="stretch")
            st.caption(
                "NPV when one input moves from its P10 to its P90, the others staying at "
                "their base case value. This is a sensitivity, not a correlation."
            )

    landscape_section(scenario, base_inputs, n_iterations, seed, colors)
    convergence_section(draws, scenario, colors)

    st.session_state.setdefault("reading_language", "EN")
    language = st.radio("Language of the reading", ["EN", "FR"], key="reading_language", horizontal=True)
    st.subheader("Reading of the results" if language == "EN" else "Lecture des résultats")
    st.markdown(reading(summary, base_npv, tornado_table, scenario, language.lower()))

    st.download_button(
        "Download the simulated draws (CSV)",
        data=lambda: draws.to_csv(index=False).encode("utf-8"),
        file_name="monte_carlo_draws.csv",
        mime="text/csv",
    )


main()
