"""COLSHADE keeps separate statistics for Lévy and current-to-pbest steps."""

import numpy as np
import pytest

from mealpy import COLSHADE, FloatVar


def test_equality_tolerances_and_final_violation():
    # After initialization, 20 evaluations remain before the 60% cutoff.
    starts = np.array([[1., 0.01, 1.], [0., 0.6, -0.5], [4., 0.1, 0.], [0.1, 0.2, 0.4]])
    problem = dict(bounds=FloatVar(lb=[-5.] * 3, ub=[5.] * 3), obj_func=np.sum, log_to=None,
                   constraints=lambda x: x[2], equality_constraints=lambda x: x[:2])
    model = COLSHADE.OriginalCOLSHADE(epoch=1, pop_size=4)
    model.solve(problem, starting_solutions=starts, termination={"max_fe": 40}, seed=42)
    np.testing.assert_allclose(model.tolerance, [0.48044977, 0.10532246])
    violations = [model.generate_agent(a).violation for a in starts]
    np.testing.assert_allclose(violations, [2.0098, 0.5999, 4.0998, 0.6998])


def test_independent_memories_and_probability(sphere_problem):
    model = COLSHADE.OriginalCOLSHADE(epoch=1, pop_size=10, memory_size=2)
    model.solve(sphere_problem, seed=83, termination={"max_fe": 10})
    model._learn(np.array([0, 1, 1]), np.array([0.3, 0.5, 0.8]), np.array([0., 0.4, 0.9]), np.array([1., 2., 1.]))
    np.testing.assert_allclose(model.memory_f[:, 0], [0.3, (2 * 0.5 ** 2 + 0.8 ** 2) / (2 * 0.5 + 0.8)])
    np.testing.assert_allclose(model.memory_cr[:, 0], [-1, (2 * 0.4 ** 2 + 0.9 ** 2) / (2 * 0.4 + 0.9)])
    assert model.levy_probability == pytest.approx(0.25 * 0.5 + 0.75 * 0.75)
    model._learn(np.array([1]), np.array([0.9]), np.array([0.7]), np.array([1.]))
    np.testing.assert_array_equal(model.memory_pos, [1, 0])
    assert model.memory_f[0, 1] == 0.5
    assert model.memory_f[1, 1] == pytest.approx(0.9)


def test_dynamic_tolerance_elite_and_archive(sphere_problem):
    model = COLSHADE.OriginalCOLSHADE(epoch=15, pop_size=30, epsilon=1e-5)
    sphere_problem.update(equality_constraints=lambda x: [x[0], x[1]], constraints=lambda x: x[2] - 3.)
    model.solve(sphere_problem, seed=31)
    np.testing.assert_allclose(model.tolerance, [1e-5, 1e-5])
    assert len(model.pop) == 4
    assert 0 < len(model.archive) <= 10
    assert 0.001 <= model.levy_probability <= 0.999
    assert all(0 < f <= 1 for f in model.memory_f.ravel())
    assert model.pop[0].violation == min(a.violation for a in model.pop)


@pytest.mark.parametrize("option", [dict(memory_size=0), dict(prob_levy=-0.1), dict(epsilon=0.)])
def test_colshade_validation(option):
    with pytest.raises(ValueError):
        COLSHADE.OriginalCOLSHADE(**option)
