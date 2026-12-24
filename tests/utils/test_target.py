#!/usr/bin/env python
# --------------------------------------------------%

import numpy as np
import pytest

from mealpy import FloatVar, Problem, PSO
from mealpy.utils.target import Target


def test_target_weights_length_mismatch_raises():
    # A weights list shorter or longer than the objectives must not be
    # silently replaced by equal weights: that changes the fitness the
    # user asked for without any signal (Problem already raises
    # ValueError for a mismatched `obj_weights` length).
    with pytest.raises(ValueError):
        Target([1.0, 2.0], [10.0])
    with pytest.raises(ValueError):
        Target([1.0, 2.0], [1.0, 2.0, 100.0])


def test_target_default_weights_are_equal_weights():
    target = Target([1.0, 2.0])
    np.testing.assert_array_equal(target.weights, [1.0, 1.0])
    assert target.fitness == 3.0
    # copy() round-trips through the stored weights
    copied = target.copy()
    np.testing.assert_array_equal(copied.weights, [1.0, 1.0])
    assert copied.fitness == target.fitness


def test_target_matching_and_scalar_weights_unchanged():
    target = Target([1.0, 2.0], [0.5, 0.5])
    np.testing.assert_array_equal(target.weights, [0.5, 0.5])
    assert target.fitness == 1.5

    scalar = Target([1.0, 2.0], 2.0)
    np.testing.assert_array_equal(scalar.weights, [2.0, 2.0])
    assert scalar.fitness == 6.0


@pytest.mark.parametrize("weights, size", [([10.0], 1), ((1.0, 2.0, 3.0), 3), (np.eye(2), 4)])
def test_calculate_fitness_mismatched_weights_raises(weights, size):
    target = Target([1.0, 2.0], [0.5, 0.5])
    with pytest.raises(ValueError, match=rf"length {size} does not match number of objectives 2"):
        target.calculate_fitness(weights)
    np.testing.assert_array_equal(target.weights, [0.5, 0.5])
    assert target.fitness == 1.5


@pytest.mark.parametrize("weights, expected", [
    (None, [1.0, 1.0]),
    (2.0, [2.0, 2.0]),
    (np.array(2.0), [2.0, 2.0]),
    (np.array([[2.0, 3.0]]), [2.0, 3.0]),
    (np.array([[2.0], [3.0]]), [2.0, 3.0]),
])
def test_calculate_fitness_normalizes_like_constructor(weights, expected):
    target = Target([1.0, 2.0], [0.5, 0.5])
    target.calculate_fitness(weights)
    constructed = Target([1.0, 2.0], weights)
    np.testing.assert_array_equal(target.weights, expected)
    np.testing.assert_array_equal(constructed.weights, expected)
    assert np.ndim(target.fitness) == 0
    assert target.fitness == constructed.fitness == np.dot(expected, [1.0, 2.0])
    assert target.copy().fitness == target.fitness


@pytest.mark.parametrize("weights", [None, 2.0, [0.25, 0.75], np.array([[0.25], [0.75]])])
def test_multi_objective_solve_keeps_weighted_fitness(weights):
    def objective(x):
        return [x[0] ** 2, (x[1] - 1) ** 2]

    problem = Problem(bounds=FloatVar(lb=(-2., -2.), ub=(2., 2.)), obj_func=objective, obj_weights=weights, log_to=None)
    model = PSO.OriginalPSO(epoch=3, pop_size=10)
    best = model.solve(problem, seed=43)
    expected = [1., 1.] if weights is None else np.broadcast_to(np.asarray(weights).reshape(-1), (2,))
    np.testing.assert_array_equal(best.target.weights, expected)
    assert best.target.fitness == pytest.approx(np.dot(expected, objective(best.solution)))


def test_multi_objective_solve_rejects_mismatched_weights():
    problem = dict(bounds=FloatVar(lb=(-2., -2.), ub=(2., 2.)), obj_func=lambda x: x ** 2, obj_weights=[1.], log_to=None)
    with pytest.raises(ValueError, match="length 1 does not match number of objectives 2"):
        PSO.OriginalPSO(epoch=3, pop_size=10).solve(problem, seed=43)
