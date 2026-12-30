"""Moment fitting and temperature schedules."""

import numpy as np
import pytest
from mealpy import AEMNA, CoranaSA, DCEM, DSCEM, EMNA, ESA, MRAS, NSA, REMNA, RPEDA, UMDA


@pytest.mark.parametrize("module", [DCEM, DSCEM, EMNA, REMNA, UMDA, MRAS, RPEDA, AEMNA])
def test_constant_samples_are_well_defined(module, sphere_problem):
    sphere_problem.update(obj_func=lambda x: 1.)
    cls = getattr(module, "Original" + module.__name__.split(".")[-1])
    model = cls(epoch=3, pop_size=9)
    model.solve(sphere_problem, seed=18, starting_solutions=np.zeros((9, 5)))
    assert np.isfinite(model.mean).all()
    if module is DCEM:
        np.testing.assert_allclose(model.weights, np.ones(9) / 9)


def test_aemna_matches_empirical_moments(sphere_problem):
    model = AEMNA.OriginalAEMNA(epoch=20, pop_size=30)
    model.solve(sphere_problem, seed=4)
    elite = model._positions(model.pop[:15])
    np.testing.assert_allclose(model.cov, np.cov(elite.T))
    np.testing.assert_allclose(model.mean, elite.mean(axis=0))


def test_annealing_on_flat_surface(sphere_problem):
    sphere_problem.update(obj_func=lambda x: 0.)
    corana = CoranaSA.OriginalCoranaSA(epoch=4, window=2, period=2)
    corana.solve(sphere_problem, seed=6)
    np.testing.assert_allclose(corana.width, 4.5)
    assert corana.temperature == pytest.approx(0.85)
    enhanced = ESA.OriginalESA(epoch=12)
    enhanced.solve(sphere_problem, seed=6)
    assert enhanced.temperature < enhanced.temp
    noisy = NSA.OriginalNSA(epoch=3, samples=5)
    noisy.solve(sphere_problem, seed=6)
    assert noisy.nfe_counter == 31
