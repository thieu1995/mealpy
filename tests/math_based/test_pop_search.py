"""Directional polling and finite-difference search."""

import numpy as np
import pytest
from mealpy import BernoulliSmoothing, CoordinateSearch, FloatVar, GeneralizedPS, HookeJeeves, Powell


@pytest.mark.parametrize("cls", [CoordinateSearch.OriginalCoordinateSearch, GeneralizedPS.OriginalGeneralizedPS, HookeJeeves.OriginalHookeJeeves])
def test_failed_poll_halves_step(cls):
    problem = dict(bounds=FloatVar(lb=[-1.] * 2, ub=[1.] * 2), obj_func=lambda x: x @ x, log_to=None)
    model = cls(epoch=3, sigma=1.)
    model.solve(problem, starting_solutions=[[0., 0.]], seed=7)
    assert model.step == 0.125


def test_powell_box_minimum():
    problem = dict(bounds=FloatVar(lb=[-2.] * 3, ub=[2.] * 3), obj_func=lambda x: (x - 0.3) @ (x - 0.3), log_to=None)
    best = Powell.OriginalPowell(epoch=2).solve(problem, seed=7)
    np.testing.assert_allclose(best.solution, 0.3, atol=1e-6)


def test_bernoulli_linear_derivative():
    model = BernoulliSmoothing.OriginalBernoulliSmoothing(epoch=1, samples=7, rate=0.1)
    problem = dict(bounds=FloatVar(lb=[-2.], ub=[2.]), obj_func=lambda x: 2 * x[0], log_to=None)
    model.solve(problem, starting_solutions=[[0.]], seed=7)
    assert model.pop[0].solution[0] == pytest.approx(-0.2)
