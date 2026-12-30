"""Expensive objectives must never receive surrogate-only fitness values."""

import numpy as np
import pytest

from mealpy import EfficientGO, FloatVar, IntegerVar, L2SMEA, SACCEAMII, SACOSO, SADESammon, SAMSO
from mealpy.evolutionary_based.L2SMEA import _Line, _dominance
from mealpy.evolutionary_based.SADESammon import sammon
from mealpy.math_based.EfficientGO import expected_improvement
from mealpy.utils.surrogate import Kriging, MultiquadricRBF, latin_hypercube


METHODS = [
    (EfficientGO.OriginalEfficientGO, {"inner_evals": 55}),
    (L2SMEA.OriginalL2SMEA, {"n_lines": 3, "inner_epoch": 2}),
    (SACCEAMII.OriginalSACCEAMII, {"group_size": 2, "inner_epoch": 3}),
    (SACOSO.OriginalSACOSO, {"n_fes": 4}),
    (SADESammon.OriginalSADESammon, {"reduced_dim": 2, "n_trials": 5}),
    (SAMSO.OriginalSAMSO, {"pr": 0.}),
]


@pytest.mark.parametrize("method,settings", METHODS)
@pytest.mark.parametrize("direction", ["min", "max"])
def test_true_evaluations_and_repeated_solves(method, settings, direction):
    calls = []

    def value(x):
        return np.sum((x - 0.2) ** 2) - 1.

    def objective(x):
        assert np.all((x >= -2.) & (x <= 3.))
        calls.append(x.copy())
        return value(x)

    model = method(epoch=4, pop_size=10, **settings)
    problem = dict(bounds=FloatVar(lb=[-2.] * 4, ub=[3.] * 4), obj_func=objective, minmax=direction, log_to=None)
    best = model.solve(problem, seed=33)
    assert model.nfe_counter == len(model.archive) == len(calls) > 10
    if method in (EfficientGO.OriginalEfficientGO, SADESammon.OriginalSADESammon):
        assert model.nfe_counter == 14
    assert best.target.fitness == pytest.approx((min if direction == "min" else max)(map(value, calls)))
    for agent in model.archive + model.pop + model.history.list_global_best:
        assert agent.target.fitness == pytest.approx(value(agent.solution))

    first = np.array(calls)
    calls.clear()
    model.solve(problem, seed=33)
    np.testing.assert_allclose(calls, first)


@pytest.mark.parametrize("method,settings", METHODS)
def test_budget_during_round_and_constant_data(method, settings):
    model = method(epoch=5, pop_size=10, **settings)
    starts = np.zeros((10, 1))
    problem = dict(bounds=FloatVar(), obj_func=lambda x: 4., log_to=None)
    result = model.solve(problem, starting_solutions=starts, termination={"max_fe": 12}, seed=7)
    assert result.target.fitness == 4.
    assert len(model.archive) == model.nfe_counter == 12
    assert np.all(np.isfinite([a.solution for a in model.archive]))


@pytest.mark.parametrize("method,settings", METHODS)
def test_mixed_numeric_bounds_and_supplied_lists(method, settings):
    def objective(x):
        assert isinstance(x, np.ndarray)
        assert x[0] in [-1, 0, 1]
        assert 0 <= x[1] <= 1
        return x @ x

    starts = [[-1, 0.1], [0, 0.5], [1, 0.7], [0, 0.3]]
    problem = dict(bounds=[IntegerVar(-1, 1), FloatVar(0., 1.)], obj_func=objective, log_to=None)
    model = method(epoch=2, pop_size=6, **settings)
    starts.extend([[1, 0.9], [-1, 0.4]])
    model.solve(problem, starting_solutions=starts, seed=19)
    np.testing.assert_array_equal([a.solution for a in model.archive[:6]], starts)


def test_latin_hypercube_and_expected_improvement():
    design = latin_hypercube(np.random.default_rng(0), 20, 3)
    for column in design.T:
        np.testing.assert_array_equal(np.sort((column * 20).astype(int)), np.arange(20))
    ei = expected_improvement(2., np.array([0., 2., 3.]), np.array([0., 1., 0.]))
    np.testing.assert_allclose(ei, [2., 1 / np.sqrt(2 * np.pi), 0.])


def test_kriging_and_rbf_at_measured_points():
    x = np.linspace(0., 1., 8)[:, None]
    y = np.sin(4 * x[:, 0])
    mean, error = Kriging(x, y, optimize=False).predict(x, return_std=True)
    np.testing.assert_allclose(mean, y, atol=1e-6)
    assert np.all((error >= 0) & (error < 1e-3))
    np.testing.assert_allclose(MultiquadricRBF(x, y).predict(x), y, atol=1e-6)


def test_samso_multiquadric_predictions_between_samples():
    """Check two predictions away from the training points."""
    points = np.array([[0., 0.], [1., 1.], [0., 1.], [1., 0.], [0.5, 0.7]])
    model = MultiquadricRBF(points, np.sum(points ** 2, axis=1))
    values = model.predict([[0.2, 0.3], [0.6, 0.9]])
    np.testing.assert_allclose(values, [0.1975744698417, 1.165733296609], atol=1e-12, rtol=1e-11)


def test_sammon_duplicate_sites_share_coordinates():
    x = np.random.default_rng(0).normal(size=(8, 6))
    x[3] = x[0]
    z = sammon(x, 2)
    assert z.shape == (8, 2)
    assert np.isfinite(z).all()
    np.testing.assert_array_equal(z[0], z[3])


def test_grouping_detects_transitive_interaction_and_independent_axis():
    problem = dict(bounds=FloatVar(lb=[0.] * 4, ub=[1.] * 4), log_to=None,
                   obj_func=lambda x: x[0] * x[1] + x[1] * x[3] + x[2] ** 2)
    model = SACCEAMII.OriginalSACCEAMII(epoch=2, inner_epoch=2)
    model.solve(problem, seed=2)
    assert {frozenset(group) for group in model.groups} == {frozenset([0, 1, 3]), frozenset([2])}
    assert len(model.databases) == 2


def test_samso_reallocates_learners():
    model = SAMSO.OriginalSAMSO(epoch=5, pop_size=12)
    model.solve(dict(bounds=FloatVar(), obj_func=np.sum, log_to=None), seed=11)
    assert 2 <= model.n_learners < model.swarm_size


def test_linear_subspace_endpoints_and_nondominance():
    points = np.random.default_rng(11).random((12, 3))
    line = _Line(np.array([0.2, 0.7, 0.1]), np.array([0.4, 0.5, 0.1]), points, points.sum(axis=1))
    np.testing.assert_allclose(line.point(0), [0., 0.9, 0.1], atol=1e-12)
    np.testing.assert_allclose(line.point(1), [0.9, 0., 0.1], atol=1e-12)
    assert len(line.samples) == 10
    values = np.array([[1, 0], [0, 1], [2, 2], [1, 0]])
    np.testing.assert_array_equal(_dominance(values).any(axis=0), [False, False, True, False])


def test_default_sample_size_follows_dimension_on_reuse():
    model = EfficientGO.OriginalEfficientGO(epoch=1, inner_evals=5)
    for d in [1, 3]:
        problem = dict(bounds=FloatVar(lb=[-1.] * d, ub=[1.] * d), obj_func=np.sum, log_to=None)
        model.solve(problem, seed=3)
        assert model.nfe_counter == 10 * d + 1
        assert model.get_parameters()["pop_size"] is None
