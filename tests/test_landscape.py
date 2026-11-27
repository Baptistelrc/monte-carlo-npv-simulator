"""Tests of the NPV landscape data (3D view of the dashboard)."""

import numpy as np
import pytest

from montecarlo import landscape, model
from montecarlo.simulation import run_simulation
from scenarios import lesson3, lesson4

BASE_INPUTS = {"variable_cost": 30.0, "fixed_costs": 80_000.0}


def test_surface_is_the_model_npv():
    prices = np.array([44.0, 50.0, 52.0])
    volumes = np.array([12_000.0, 15_000.0])
    surface = landscape.npv_surface(lesson4.SCENARIO, BASE_INPUTS, prices, volumes)
    assert surface.shape == (2, 3)  # one row per volume, one column per price
    assert surface[1, 1] == pytest.approx(33_973.09, abs=0.01)  # base case
    for row, volume in enumerate(volumes):
        for column, price in enumerate(prices):
            expected = model.npv(volume, price, 30.0, 80_000.0, 800_000, 0.10, 5)
            assert surface[row, column] == pytest.approx(expected)


def test_correlation_override_leaves_the_scenario_unchanged():
    scenario = landscape.with_correlation(lesson4.SCENARIO, 0.0)
    assert scenario["correlations"][("price", "demand")] == 0.0
    assert lesson4.SCENARIO["correlations"][("price", "demand")] == -0.5


def test_rho_minus_half_is_lesson_4_and_rho_zero_is_lesson_3():
    lesson_4 = run_simulation(lesson4.SCENARIO, 5_000, 42)
    lesson_3 = run_simulation(lesson3.SCENARIO, 5_000, 42)
    assert landscape.simulate(lesson4.SCENARIO, -0.5, 5_000, 42).equals(lesson_4)
    assert landscape.simulate(lesson4.SCENARIO, 0.0, 5_000, 42).equals(lesson_3)


def test_subsample_is_reproducible_and_taken_from_the_draws():
    draws = run_simulation(lesson4.SCENARIO, 10_000, 42)
    points = landscape.subsample(draws, seed=42)
    assert len(points) == landscape.PLOTTED_POINTS == 3_000
    assert points.index.is_unique
    assert points.equals(draws.loc[points.index])
    assert points.equals(landscape.subsample(draws, seed=42))
    assert len(landscape.subsample(draws.head(1_000), seed=42)) == 1_000


def test_break_even_curve_is_where_the_surface_crosses_zero():
    prices = np.linspace(44.0, 52.0, 40)
    volumes = np.linspace(10_000.0, 20_000.0, 40)
    curve_prices, curve_volumes = landscape.break_even_curve(
        lesson4.SCENARIO, BASE_INPUTS, prices, volumes
    )
    assert len(curve_prices) > 0
    assert ((curve_prices >= 44.0) & (curve_prices <= 52.0)).all()
    npvs = model.npv(curve_volumes, curve_prices, 30.0, 80_000.0, 800_000, 0.10, 5)
    assert np.abs(npvs).max() < 1e-6
    # At the base case volume, break-even price is about 49.40 EUR (phase 1).
    at_15_000 = np.interp(15_000, curve_volumes, curve_prices)
    assert at_15_000 == pytest.approx(49.40, abs=0.01)
