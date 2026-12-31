"""Constraint repair, step adaptation and restarts in esCMAgES."""

import numpy as np
import pytest

from mealpy import EsCMAgES, FloatVar


def test_relaxed_ranking_uses_excess_over_tolerance():
    starts = np.array([[1., 0.01, 1., 1.], [0., 0.6, -0.5, 3.], [4., 0.1, 0., 2.], [0.1, 0.2, 0.4, 4.]])
    problem = dict(bounds=FloatVar(lb=[-5.] * 4, ub=[5.] * 4), obj_func=lambda x: x[3], log_to=None,
                   constraints=lambda x: x[2], equality_constraints=lambda x: x[:2])
    model = EsCMAgES.OriginalEsCMAgES(epoch=1, pop_size=4)
    model.solve(problem, starting_solutions=starts, seed=42)
    parents = [model.generate_agent(a) for a in starts]
    model.tolerance = 0.15
    assert sorted(range(len(parents)), key=lambda i: model._rank(parents[i])) == [3, 1, 0, 2]


def test_repair_signed_equalities_with_inequalities_and_bounds():
    evaluated = []

    def cost(x):
        evaluated.append(x.copy())
        return x @ x

    problem = dict(bounds=FloatVar(lb=[0., 0.], ub=[2., 2.]), obj_func=cost, log_to=None,
                   constraints=lambda x: [0.2 - x[0]], equality_constraints=lambda x: [x.sum() - 1.])
    model = EsCMAgES.OriginalEsCMAgES(epoch=18, pop_size=12, relaxation=6)
    best = model.solve(problem, starting_solutions=np.full((12, 2), 1.4), seed=7)
    assert model.constraint_evaluations > 0
    assert len(evaluated) == model.nfe_counter
    assert np.all((np.array(evaluated) >= 0) & (np.array(evaluated) <= 2))
    assert best.violation == 0
    assert abs(best.solution.sum() - 1.) <= model.epsilon
    assert best.target.fitness == pytest.approx(0.5, abs=0.01)
    assert model.tolerance == 0.
    assert model.step_size > 0 and model.step_size != model.sigma
    assert np.all(model.covariance > 0) and np.all(np.isfinite(model.covariance))


def test_diagonal_update_and_restart_reset(sphere_problem):
    model = EsCMAgES.OriginalEsCMAgES(epoch=6, pop_size=10, relaxation=2)
    sphere_problem.update(obj_func=lambda x: 1.)
    model.solve(sphere_problem, seed=3)
    assert model.restarts == 1
    assert len(model.pop) == 12
    assert model.mu == 4
    assert model.pop_size == 10
    assert model.covariance.shape == (5,)
    assert np.sum(model.weights) == pytest.approx(1.)
    model.solve(sphere_problem, seed=3, termination={"max_fe": 21})
    assert model.restarts == 0
    assert model.nfe_counter == 21
    assert model.mu == 3


@pytest.mark.parametrize("option", [dict(sigma=0.), dict(epsilon=-1.), dict(relaxation=0)])
def test_escmages_validation(option):
    with pytest.raises(ValueError):
        EsCMAgES.OriginalEsCMAgES(**option)
