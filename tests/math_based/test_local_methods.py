"""Numerical behavior and evaluation accounting for local searches and GPSO."""

import numpy as np
import pytest
from mealpy import Adam, BFGS, FRCG, FloatVar, GPSO, NelderMead, RMSProp, SD, SQP


@pytest.mark.parametrize("method,settings,expected", [
    (SD.OriginalSD, {}, [[1., 0.75], [0.5, 0.5625]]),
    (BFGS.OriginalBFGS, {}, [[1., 0.75], [-0.04499540863177, 0.3599632690542]]),
    (FRCG.OriginalFRCG, {}, [[1., 0.75], [0.2316176470588, 0.4954044117647]]),
    (NelderMead.OriginalNelderMead, {}, [[1.8, 1.075]]),
    (Adam.OriginalAdam, {"alpha": 1.}, [[1.00000001, 3.999999842463e-8]]),
    (RMSProp.OriginalRMSProp, {"alpha": 1.}, [[-1.162261848899, -2.162024708309]]),
])
def test_quadratic_search_iterates(method, settings, expected):
    """Check the first iterates on an anisotropic quadratic with known derivatives."""
    problem = dict(bounds=FloatVar(lb=[-10.] * 2, ub=[10.] * 2), save_population=True, log_to=None,
                   obj_func=lambda x: 0.25 * x[0] ** 2 + 0.125 * x[1] ** 2, gradient=lambda x: x * [0.5, 0.25])
    starts = [[2., 1.]]
    if method == NelderMead.OriginalNelderMead:
        starts.extend([[2.1, 1.], [2., 1.05]])
    model = method(epoch=len(expected), **settings)
    model.solve(problem, starting_solutions=starts, seed=42)
    positions = [population[0].solution for population in model.history.list_population]
    np.testing.assert_allclose(positions, expected, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("method", [Adam.OriginalAdam, RMSProp.OriginalRMSProp])
def test_two_steps_keep_moving_averages(method):
    problem = dict(bounds=FloatVar(), obj_func=np.sum, gradient=lambda x: np.ones(1), log_to=None)
    model = method(epoch=2, alpha=0.1)
    for _ in range(2):
        answer = model.solve(problem, starting_solutions=np.array([[2.]]))
        if method == Adam.OriginalAdam:
            assert model.m[0] == pytest.approx(1 - 0.9 ** 2)
            assert model.v[0] == pytest.approx(1 - 0.999 ** 2)
            expected = 2 - 0.2 / (1 + 1e-8)
        else:
            assert model.v[0] == pytest.approx(0.19)
            expected = 2 - 0.1 / np.sqrt(0.100001) - 0.1 / np.sqrt(0.190001)
        assert model.nfe_counter == 3
        assert answer.solution[0] == pytest.approx(expected)


@pytest.mark.parametrize("method", [SD.OriginalSD, BFGS.OriginalBFGS, FRCG.OriginalFRCG, SQP.OriginalSQP,
                                    NelderMead.OriginalNelderMead, GPSO.OriginalGPSO])
@pytest.mark.parametrize("sign", [1., -1.])
def test_finite_difference_and_maximization(method, sign):
    evaluations = []

    def objective(x):
        assert np.all(np.abs(x) <= 5)
        evaluations.append(x.copy())
        return sign * np.sum((x - 1.) ** 2)

    problem = dict(bounds=FloatVar(lb=(-5., -5.), ub=(5., 5.)), obj_func=objective,
                   minmax="min" if sign == 1 else "max", log_to=None)
    model = method(epoch=90 if method == NelderMead.OriginalNelderMead else 12)
    best = model.solve(problem, seed=38)
    assert len(evaluations) == model.nfe_counter
    assert best.target.fitness == pytest.approx(sign * np.sum((best.solution - 1.) ** 2))
    assert abs(best.target.fitness) < 1e-6


@pytest.mark.parametrize("analytic", [False, True])
def test_sqp_active_constraint(analytic):
    problem = dict(bounds=FloatVar(lb=[-5, -5], ub=[5, 5]), obj_func=lambda x: x @ x,
                   constraints=lambda x: [1 - x[0]], log_to=None)
    if analytic:
        problem.update(gradient=lambda x: 2 * x, jacobian=lambda x: [[-1., 0.]])
    model = SQP.OriginalSQP(epoch=8)
    best = model.solve(problem, starting_solutions=np.array([[4., -3.]]))
    assert best.violation <= 1e-8
    np.testing.assert_allclose(best.solution, [1., 0.], atol=1e-5)


def test_nelder_mead_rebuilds_simplex(sphere_problem):
    model = NelderMead.OriginalNelderMead(epoch=1)
    model.solve(sphere_problem, seed=2)
    assert len(model.pop) == 6
    model.solve(dict(bounds=FloatVar(), obj_func=np.sum, log_to=None), seed=2)
    assert len(model.pop) == 2


def test_fixed_gradient_does_not_divide_by_zero():
    problem = dict(bounds=FloatVar(), obj_func=np.sum, gradient=lambda x: np.ones(1), log_to=None)
    model = GPSO.OriginalGPSO(epoch=3, pop_size=8)
    model.solve(problem, seed=12)
    assert np.all(np.isfinite(model.velocity))
    assert model.nfe_counter <= 8 * 4 + 4


def test_validation_and_bound_probes():
    with pytest.raises(ValueError, match="beta1"):
        Adam.OriginalAdam(beta1=1.)
    model = SD.OriginalSD(epoch=1)
    with pytest.raises(ValueError, match="sigma"):
        model.set_parameters({"sigma": 0.5})
    problem = dict(bounds=FloatVar(), obj_func=np.sum, log_to=None)
    best = model.solve(problem, starting_solutions=np.array([[-10.]]))
    assert best.solution[0] == -10.
