"""Regression checks for EnMODE's staged constraints and competing operators."""

import numpy as np
import pytest

from mealpy import EnMODE, FloatVar


def test_pairwise_selection_prioritizes_lower_violation():
    problem = dict(bounds=FloatVar(lb=[0., 0.], ub=[6., 6.]), obj_func=lambda x: x[0],
                   constraints=lambda x: x[1], log_to=None)
    model = EnMODE.OriginalEnMODE(epoch=1, pop_size=5)
    model.solve(problem, seed=8)
    # Each row contains the objective and one inequality residual.
    model.pop = [model.generate_agent(np.array(x)) for x in [(5, 0), (1, 2), (3, 1), (1, 4), (1, 0)]]
    trials = [model.generate_agent(np.array(x)) for x in [(3, 0), (3, 0), (2, 1), (4, 2), (3, 1)]]
    gains = model._select(trials)
    np.testing.assert_array_equal(gains > 0, [True, True, False, True, False])
    assert [a.target.fitness for a in model.pop] == [3, 3, 3, 4, 1]


def test_constraint_order_and_window(sphere_problem):
    model = EnMODE.OriginalEnMODE(epoch=1, pop_size=12, window=2)
    sphere_problem["constraints"] = lambda x: [3., 0., 1.]
    model.solve(sphere_problem, seed=37)
    np.testing.assert_array_equal(model.active, [1, 2])
    assert model._violation(model.g_best) == 1.
    assert model.g_best.violation == 4.
    model.set_parameters({"epoch": 4})
    model.solve(sphere_problem, seed=37)
    np.testing.assert_array_equal(model.active, [1, 2, 0])
    assert len(model.pop) == 4
    assert len(model.archive) <= 2 * model.pop_size
    assert len(np.unique(model.archive, axis=0)) == len(model.archive)


def test_success_credit_and_final_equal_allocation(sphere_problem):
    model = EnMODE.OriginalEnMODE(epoch=1, pop_size=10)
    model.solve(sphere_problem, seed=11, termination={"max_fe": 10})
    parameters = (np.array([0, 0, 1]), np.array([0.4, 0.8, 1.]), np.array([0.5, 0.7, 0.9]), np.array([1., 1., 0.]))
    model._learn(*parameters, progress=0.25)
    np.testing.assert_allclose(model.probabilities, [0.9, 0.1])
    assert model.memory_f[0] == pytest.approx(0.8 / 1.2)
    assert model.memory_cr[0] == pytest.approx(0.74 / 1.2)
    model._learn(*parameters, progress=0.8)
    np.testing.assert_array_equal(model.probabilities, [0.5, 0.5])
    assert model.memory_pos == 2
    with pytest.raises(ValueError, match="window"):
        EnMODE.OriginalEnMODE(window=0)
