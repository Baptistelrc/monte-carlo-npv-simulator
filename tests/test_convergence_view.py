"""Tests of the Monte Carlo convergence view (running mean, margin, histograms)."""

import numpy as np
import pytest

from montecarlo import convergence, landscape
from montecarlo.simulation import run_simulation
from scenarios import lesson2, lesson3, lesson4

LESSONS = [lesson2, lesson3, lesson4]


@pytest.fixture(scope="module", params=LESSONS, ids=["lesson2", "lesson3", "lesson4"])
def npvs(request):
    return run_simulation(request.param.SCENARIO, 100_000, 42)["npv"].to_numpy()


def test_running_mean_and_margin_equal_numpy_on_the_first_n_draws(npvs):
    mean, margin = convergence.running_mean_and_margin(npvs)
    for n in (2, 100, 1_000, 12_345, 100_000):
        first = npvs[:n]
        assert mean[n - 1] == pytest.approx(np.mean(first), rel=1e-9, abs=1e-6)
        expected_margin = 1.96 * np.std(first, ddof=1) / np.sqrt(n)
        assert margin[n - 1] == pytest.approx(expected_margin, rel=1e-9)


def test_margin_shrinks_like_one_over_square_root_of_n(npvs):
    _, margin = convergence.running_mean_and_margin(npvs)
    n = convergence.log_grid(len(npvs), convergence.FRAMES)
    slope = np.polyfit(np.log(n), np.log(margin[n - 1]), 1)[0]
    assert slope == pytest.approx(-0.5, abs=0.03)


def test_frames_follow_a_log_grid_up_to_the_page_iterations():
    for n_total in (1_000, 100_000, 1_000_000):
        sizes = convergence.log_grid(n_total, convergence.FRAMES)
        assert sizes[0] == 100 and sizes[-1] == n_total
        assert 35 <= len(sizes) <= 40
        assert (np.diff(np.log(sizes)) > 0).all()


def test_every_histogram_has_an_area_of_one(npvs):
    edges = convergence.histogram_edges(npvs)
    for n in convergence.log_grid(len(npvs), convergence.FRAMES):
        assert np.sum(convergence.density(npvs[:n], edges) * np.diff(edges)) == pytest.approx(1.0)


def test_exact_mean_is_documented_only_for_lessons_2_and_3():
    assert convergence.documented_exact_mean(lesson2.SCENARIO, LESSONS) == pytest.approx(
        33_973.09, abs=0.01
    )
    assert convergence.documented_exact_mean(lesson3.SCENARIO, LESSONS) == pytest.approx(
        -12_134.19, abs=0.01
    )
    assert convergence.documented_exact_mean(lesson4.SCENARIO, LESSONS) is None
    # Lesson 3 with a wider price range is no longer a documented configuration.
    wider_price = {**lesson3.SCENARIO["inputs"], "price": {"dist": "pert", "min": 44.0, "mode": 50.0, "max": 53.0}}
    assert convergence.documented_exact_mean({**lesson3.SCENARIO, "inputs": wider_price}, LESSONS) is None
    # Lesson 2 with one parameter changed is no longer a documented configuration.
    wider_demand = {**lesson2.SCENARIO["inputs"], "demand": {"dist": "normal", "mean": 15_000, "sd": 2_000}}
    assert convergence.documented_exact_mean({**lesson2.SCENARIO, "inputs": wider_demand}, LESSONS) is None
    correlated = landscape.with_correlation(lesson2.SCENARIO, -0.5)
    assert convergence.documented_exact_mean(correlated, LESSONS) is None
