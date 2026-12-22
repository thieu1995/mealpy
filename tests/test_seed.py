"""Seed isolation for problem variables and optimizer sampling."""

import random

import numpy as np
import pytest

from mealpy import DE, FloatVar, IntegerVar, LSHADEcnEpSin, Problem, SHADE


def sphere(x):
    return float(np.sum(x ** 2))


def make_bounds():
    return [FloatVar(lb=-5.0, ub=5.0, name=name) for name in ("x", "y", "z")]


def draw(problem):
    return np.array([problem.generate_solution() for _ in range(16)])


@pytest.mark.parametrize("seed", [0, 43, 2 ** 65])
def test_problem_spawns_reproducible_variable_streams(seed):
    problem = Problem(bounds=make_bounds(), seed=seed)
    initial = draw(problem)
    assert np.unique(initial, axis=1).shape[1] == 3
    assert not np.array_equal(draw(problem), initial)

    problem.set_seed(seed)
    np.testing.assert_array_equal(draw(problem), initial)
    problem.set_bounds(make_bounds())
    np.testing.assert_array_equal(draw(problem), initial)
    problem.set_seed(seed + 1)
    assert not np.array_equal(draw(problem), initial)


def test_variable_streams_advance_independently():
    problem = Problem(bounds=make_bounds(), seed=42)
    expected = draw(problem)
    problem.set_seed(42)
    problem.bounds[1].generate()
    actual = draw(problem)
    np.testing.assert_array_equal(actual[:, [0, 2]], expected[:, [0, 2]])
    np.testing.assert_array_equal(actual[:-1, 1], expected[1:, 1])


def test_repeated_variable_object_gets_separate_streams():
    var = IntegerVar(lb=0, ub=100)
    problem = Problem(bounds=[var, var], seed=43)
    assert problem.bounds[0].generator is not problem.bounds[1].generator
    expected = draw(problem)
    problem.set_seed(43)
    np.testing.assert_array_equal(draw(problem), expected)


def test_problems_do_not_reseed_each_others_variables():
    bounds = make_bounds()
    first = Problem(bounds=bounds, seed=43)
    expected = draw(first)
    first.set_seed(43)
    second = Problem(bounds=bounds, seed=44)
    draw(second)
    np.testing.assert_array_equal(draw(first), expected)
    assert all(bound.seed is None for bound in bounds)


@pytest.mark.parametrize("n_bounds", [1, 3])
def test_optimizer_and_bounds_use_distinct_streams(n_bounds):
    spec = dict(bounds=make_bounds()[:n_bounds], obj_func=sphere, log_to=None)
    model = DE.OriginalDE(epoch=1, pop_size=10)

    def sample(problem):
        model.check_problem(problem, seed=43)
        return np.column_stack([draw(model.problem), model.generator.uniform(-5., 5., 16)])

    samples = sample(spec)
    assert np.unique(samples, axis=1).shape[1] == n_bounds + 1
    np.testing.assert_array_equal(samples, sample(Problem(**spec)))
    np.testing.assert_array_equal(samples[:, 0], np.random.default_rng(43).uniform(-5., 5., 16))


def test_unseeded_problem_can_be_reset():
    problem = Problem(bounds=make_bounds(), seed=42)
    problem.set_seed(None)
    initial = draw(problem)
    problem.set_seed(None)
    assert problem.seed is None
    assert all(bound.seed is None for bound in problem.bounds)
    assert not np.array_equal(initial, draw(problem))


@pytest.mark.parametrize("cls", [DE.JADE, SHADE.DevSHADE, SHADE.DevL_SHADE, LSHADEcnEpSin.OriginalLSHADEcnEpSin])
def test_scipy_sampling_uses_only_the_optimizer_rng(cls):
    spec = dict(bounds=make_bounds(), obj_func=sphere, log_to=None)

    def solve(model, seed):
        best = model.solve(spec, seed=seed)
        return best.solution, model.history.list_global_best_fit, np.array([a.solution for a in model.pop])

    np_state, py_state = np.random.get_state(), random.getstate()
    try:
        model = cls(epoch=4, pop_size=30)
        np.random.seed(123)
        random.seed(123)
        expected = solve(model, seed=43)
        if cls is LSHADEcnEpSin.OriginalLSHADEcnEpSin:
            # Also exercise the fallback that samples CR instead of receiving it from evolve().
            model.binomial_crossover(model.pop[0].solution, model.pop[1].solution)
        assert np.random.random() == np.random.RandomState(123).random_sample()
        assert random.random() == random.Random(123).random()

        np.random.seed(456)
        random.seed(456)
        for instance in (model, cls(epoch=4, pop_size=30)):
            for actual, reference in zip(solve(instance, seed=43), expected):
                np.testing.assert_array_equal(actual, reference)
        assert not np.array_equal(solve(model, seed=44)[2], expected[2])
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)
