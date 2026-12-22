#!/usr/bin/env python
# Created by "Ahmet Emin Karkinli" on 21/11/2026
# Github: https://github.com/Aekarkinli
# ------------------------------------------%

from mealpy import FloatVar, MDE, Optimizer, Tuner, get_optimizer_by_name
import numpy as np
import pytest


@pytest.fixture(scope="module")  # scope: Call only 1 time at the beginning
def problem():
    def objective_function(solution):
        return np.sum(solution ** 2)

    problem = {
        "obj_func": objective_function,
        "bounds": FloatVar(lb=[-10, -15, -4, -2, -8], ub=[10, 15, 12, 8, 20]),
        "minmax": "min",
        "log_to": None,
    }
    return problem


MODELS = [MDE.OriginalMDE, MDE.DevMDE]


class ScriptedGenerator:
    """Return queued values instead of random draws, and record every request as (method, args)."""

    def __init__(self, *values):
        self.values, self.requests = list(values), []

    def _next(self, *request):
        self.requests.append(request)
        return self.values.pop(0)

    def random(self, size=None):
        return self._next("random", size)

    def integers(self, low, high, size=None):
        return self._next("integers", low, high, size)

    def standard_normal(self):
        return self._next("standard_normal")

    def choice(self, a, size=None, replace=True):
        return np.array(self._next("choice", a, size))


def make_model(cls, *values):
    model = cls(epoch=1, pop_size=9)
    model.generator = ScriptedGenerator(*values)
    return model


@pytest.mark.parametrize("cls", MODELS)
def test_MDE_results(problem, cls):
    for pop_size in (9, 30):
        model = cls(epoch=20, pop_size=pop_size)
        g_best = model.solve(problem)
        assert isinstance(model, Optimizer)
        assert isinstance(g_best.solution, np.ndarray)
        assert len(g_best.solution) == len(model.problem.lb)
        assert len(model.pop) == model.pop_size
        assert np.all(g_best.solution >= model.problem.lb) and np.all(g_best.solution <= model.problem.ub)


# B[i] = (1, 1) with i = 0, B[r1] = (4, 4) and B[r2] = (10, 10)
POS_SUB = np.array([[1., 1.], [4., 4.], [10., 10.]])
TAKE_FIRST, FIRST_THEN_SECOND = np.array([0., 0.]), np.array([0., 0.9])


def test_OriginalMDE_mutation_uses_r1():
    # The donor is used for both coordinates of dx, and dy is B[i] and then B[r1]
    model = make_model(MDE.OriginalMDE, *([[0], TAKE_FIRST, FIRST_THEN_SECOND] * 3))
    model.get_scale__ = lambda: 0.5
    temp = model.generate_mutant__(POS_SUB, np.array([0., 0.]))
    np.testing.assert_allclose(temp[0], [5.5, 4.0])
    assert ("choice", 2, 1) in model.generator.requests


def test_DevMDE_mutation_uses_r2():
    model = make_model(MDE.DevMDE, *([[0, 1], TAKE_FIRST, FIRST_THEN_SECOND] * 3))
    model.get_scale__ = lambda: 0.5
    temp = model.generate_mutant__(POS_SUB, np.array([0., 0.]))
    np.testing.assert_allclose(temp[0], [11.5, 7.0])


@pytest.mark.parametrize("kappa, a, b, c, d, expected", [
    (0.3, 0, 0, 2.0, 1, 1.4),   # 0^0 = 1: |0.3 - 1| * 2
    (0.3, 0, 4, 2.0, 1, 0.6),   # 0^4 = 0: |0.3 - 0| * 2
    (0.3, 1, 4, 2.0, 3, 5.6),   # |0.3 - 1| * 2^3
    (0.3, 1, 0, -2.0, 0, 0.7),  # c^0 = 1
    (0.3, 1, 10, -2.0, 5, -22.4),
])
def test_OriginalMDE_scale(kappa, a, b, c, d, expected):
    model = make_model(MDE.OriginalMDE, kappa, np.int64(a), np.int64(b), c, np.int64(d))
    assert model.get_scale__() == pytest.approx(expected)
    assert model.generator.requests == [("random", None), ("integers", 0, 2, None), ("integers", 0, 11, None),
                                        ("standard_normal",), ("integers", 0, 6, None)]


BETA = np.array([[0.6, 0.9, 0.2], [0.6, 0.9, 0.2]])
ALPHA = np.array([[0], [1]])


@pytest.mark.parametrize("kappa, omega, cc", [
    (0.4, 1, 1),    # 0.4^1 < 0.5
    (0.4, 0, 3),    # 0.4^0 = 1, so a zero exponent always selects c = D
    (0.9, 1, 3),
])
def test_OriginalMDE_crossover_shapes(kappa, omega, cc):
    delta = np.full((2, cc), 1)
    model = make_model(MDE.OriginalMDE, kappa, omega, ALPHA, BETA, delta)
    cmap = model.generate_crossover_map__(2, 3)
    np.testing.assert_array_equal(cmap, [[False, False, True], [True, True, False]])
    # alpha has one value per row for both values of c. All exponents include zero.
    assert model.generator.requests == [("random", None), ("integers", 0, 6, None), ("integers", 0, 2, (2, 1)),
                                        ("random", (2, 3)), ("integers", 0, 6, (2, cc))]


def test_OriginalMDE_crossover_zero_and_mixed_exponents():
    delta = np.array([[0, 5, 1], [0, 5, 1]])
    model = make_model(MDE.OriginalMDE, 0.9, 1, ALPHA, BETA, delta)
    # beta^delta = (1, 0.59, 0.2) in both rows
    np.testing.assert_array_equal(model.generate_crossover_map__(2, 3), [[False, False, True], [True, True, False]])
    delta = np.zeros((2, 1), dtype=int)     # beta^0 = 1, so the map depends on alpha only
    model = make_model(MDE.OriginalMDE, 0.4, 1, ALPHA, BETA, delta)
    np.testing.assert_array_equal(model.generate_crossover_map__(2, 3), [[False] * 3, [True] * 3])


@pytest.mark.parametrize("cc", [1, 3])
def test_DevMDE_crossover_shapes(cc):
    model = make_model(MDE.DevMDE, 0.4 if cc == 1 else 0.9, 1, np.zeros((2, cc)), BETA, np.ones((2, cc)))
    model.generate_crossover_map__(2, 3)
    assert model.generator.requests == [("random", None), ("integers", 1, 6, None), ("integers", 0, 2, (2, cc)),
                                        ("random", (2, 3)), ("integers", 1, 6, (2, cc))]


def test_MDE_noise():
    phi = np.array([[-12, -9], [-10, -11]])
    model = make_model(MDE.OriginalMDE, phi, np.array([[0.75], [0.25]]))
    noise = model.generate_noise__(np.array([[2., 4.], [8., 1.]]))
    np.testing.assert_allclose(noise, [[0.5e-12, 1e-9], [-2e-10, -0.25e-11]])
    assert model.generator.requests == [("integers", -12, -8, (2, 2)), ("random", (2, 1))]


@pytest.mark.parametrize("cls, calls_per_epoch", [(MDE.OriginalMDE, 20), (MDE.DevMDE, 10)])
@pytest.mark.parametrize("mode", ["single", "swarm"])
def test_MDE_function_evaluations(cls, calls_per_epoch, mode):
    calls = []

    def counting_objective(solution):
        calls.append(1)
        return np.sum(solution ** 2)

    problem = {"obj_func": counting_objective, "bounds": FloatVar(lb=[-5.] * 3, ub=[5.] * 3), "minmax": "min", "log_to": None}
    model = cls(epoch=10, pop_size=30)
    model.solve(problem, mode=mode, seed=1)
    solve_calls = len(calls)
    # N = 10. The paper evaluates B and T in every iteration, the MATLAB code evaluates T only.
    assert model.nfe_counter == 30 + 10 * calls_per_epoch
    assert solve_calls == model.nfe_counter


@pytest.mark.parametrize("cls", MODELS)
def test_MDE_integer_starting_solutions(cls):
    start = np.arange(-9, 9).reshape(9, 2)
    results = []
    for solutions in (start, start.astype(float)):
        evaluated = []

        def objective_function(solution):
            evaluated.append(np.array(solution, dtype=float))
            return np.sum(solution ** 2)

        problem = {"obj_func": objective_function, "bounds": FloatVar(lb=[-20.] * 2, ub=[20.] * 2), "minmax": "min", "log_to": None}
        cls(epoch=5, pop_size=9).solve(problem, seed=1, starting_solutions=solutions)
        results.append(np.array(evaluated))
    np.testing.assert_array_equal(results[0], results[1])
    assert np.any(results[0] % 1 != 0)


@pytest.mark.parametrize("cls", MODELS)
def test_MDE_modes(problem, cls):
    results = []
    for mode in ("single", "swarm", "thread"):
        model = cls(epoch=10, pop_size=30)
        model.solve(problem, mode=mode, n_workers=2, seed=5)
        results.append((np.array([agent.solution for agent in model.pop]), model.nfe_counter))
    for population, nfe in results[1:]:
        np.testing.assert_array_equal(population, results[0][0])
        assert nfe == results[0][1]


@pytest.mark.parametrize("cls", MODELS)
def test_MDE_seed_reproducibility(problem, cls):
    g1 = cls(epoch=30, pop_size=30).solve(problem, seed=42)
    g2 = cls(epoch=30, pop_size=30).solve(problem, seed=42)
    assert np.array_equal(g1.solution, g2.solution)
    assert g1.target.fitness == g2.target.fitness


@pytest.mark.parametrize("cls", MODELS)
def test_MDE_maximization(cls):
    problem = {
        "obj_func": lambda x: -np.sum((x - 1.0) ** 2),
        "bounds": FloatVar(lb=[-5.] * 5, ub=[5.] * 5),
        "minmax": "max",
        "log_to": None,
    }
    g_best = cls(epoch=200, pop_size=30).solve(problem, seed=1)
    assert g_best.target.fitness > -1e-3


def test_MDE_registered():
    assert {"OriginalMDE", "DevMDE"} <= set(get_optimizer_by_name("MDE"))


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("pop_size", [5, 6, 8, 9.5, 10, 31, 10002])
def test_MDE_invalid_pop_size(cls, pop_size):
    with pytest.raises(ValueError, match="pop_size"):
        cls(epoch=10, pop_size=pop_size)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("pop_size", [6, 9.5, 10, 10002])
def test_MDE_rejects_invalid_parameter_update(cls, pop_size):
    model = cls(epoch=1, pop_size=9)
    with pytest.raises(ValueError, match="pop_size"):
        model.set_parameters({"epoch": 2, "pop_size": pop_size})
    assert (model.epoch, model.pop_size) == (1, 9)
    assert model.get_parameters() == {"epoch": 1, "pop_size": 9}


@pytest.mark.parametrize("cls", MODELS)
def test_MDE_tuner_rejects_invalid_size_before_evaluation(problem, cls):
    def unexpected_evaluation(solution):
        pytest.fail("Invalid population size reached the objective function")

    tuner = Tuner(cls(epoch=1, pop_size=9), {"pop_size": [10]})
    with pytest.raises(ValueError, match="pop_size"):
        tuner.execute(dict(problem, obj_func=unexpected_evaluation), verbose=False)


@pytest.mark.parametrize("cls", MODELS)
def test_MDE_tuner_updates_population_size(problem, cls):
    model = cls(epoch=1, pop_size=9)
    tuner = Tuner(model, {"pop_size": [12, 30]})
    tuner.execute(problem.copy(), verbose=False)
    assert model.pop_size == 9 and model.pop is None
    assert len(tuner.algorithm.pop) == tuner.algorithm.pop_size == 30
    assert tuner.algorithm.n_sub == 10
    assert tuner.best_algorithm.pop_size in (12, 30)
