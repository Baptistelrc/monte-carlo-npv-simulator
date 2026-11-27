"""Data of the NPV landscape: a 3D view of the NPV against price and volume.

The surface is the deterministic NPV (model.npv) on a price x volume grid,
with variable cost and fixed costs at their base case value. The simulated
scenarios are plotted on top with their actual NPV: the vertical gap between
a point and the surface comes from its variable cost (and its fixed costs,
when they are uncertain).

Only a random subsample of the scenarios is plotted, to keep the chart fast.
Every statistic is computed on the full simulation.
"""

import numpy as np

from montecarlo import model
from montecarlo.simulation import run_simulation

PLOTTED_POINTS = 3_000
GRID_SIZE = 40  # grid points per axis of the surface


def with_correlation(scenario, rho):
    """Copy of the scenario with the price-demand correlation set to `rho`."""
    correlations = {**scenario.get("correlations", {}), ("price", "demand"): rho}
    return {**scenario, "correlations": correlations}


def simulate(scenario, rho, n_iterations, seed):
    """Full simulation behind the landscape, for a given price-demand `rho`."""
    return run_simulation(with_correlation(scenario, rho), n_iterations, seed)


def subsample(draws, size=PLOTTED_POINTS, seed=0):
    """Random rows of the draws, for display only (same seed, same rows)."""
    rng = np.random.default_rng(seed)  # its own generator: the draws are untouched
    rows = rng.choice(len(draws), size=min(size, len(draws)), replace=False)
    return draws.iloc[np.sort(rows)]


def axis_values(low, high, size=GRID_SIZE):
    """Evenly spaced grid values; a band of +/- 10 % around a constant input."""
    if low == high:
        low, high = 0.9 * low, 1.1 * high
    return np.linspace(low, high, size)


def npv_surface(scenario, base_inputs, prices, volumes):
    """Deterministic NPV on the price x volume grid, other inputs at base case.

    One row per volume, one column per price (the layout Plotly expects).
    """
    price_grid, volume_grid = np.meshgrid(prices, volumes)
    return model.npv(
        volume=volume_grid,
        price=price_grid,
        variable_cost=base_inputs["variable_cost"],
        fixed_costs=base_inputs["fixed_costs"],
        investment=scenario["investment"],
        discount_rate=scenario["discount_rate"],
        years=scenario["years"],
    )


def break_even_curve(scenario, base_inputs, prices, volumes):
    """Where the NPV surface crosses the NPV = 0 plane.

    For each volume, the break-even price (model.break_even_price), other
    inputs at base case. Only the part inside the price grid is returned.
    """
    volumes = np.linspace(volumes.min(), volumes.max(), 200)
    break_even = model.break_even_price(
        volume=volumes,
        variable_cost=base_inputs["variable_cost"],
        fixed_costs=base_inputs["fixed_costs"],
        investment=scenario["investment"],
        discount_rate=scenario["discount_rate"],
        years=scenario["years"],
    )
    inside = (break_even >= prices.min()) & (break_even <= prices.max())
    return break_even[inside], volumes[inside]
