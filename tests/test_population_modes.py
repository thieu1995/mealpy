"""Regression tests for evaluating full populations during evolution."""

import numpy as np
import pytest

from mealpy import FloatVar, SOO, SSpiderA


def sphere(solution):
    return np.sum(solution ** 2)


@pytest.mark.parametrize("mode", ["single", "swarm", "thread", "process"])
@pytest.mark.parametrize("optimizer, stages", [(SOO.OriginalSOO, 2), (SSpiderA.DevSSpiderA, 1)])
def test_evolution_evaluates_each_candidate_once(optimizer, stages, mode):
    problem = dict(bounds=FloatVar(lb=(-5.,) * 5, ub=(5.,) * 5), obj_func=sphere, log_to=None)
    model = optimizer(epoch=2, pop_size=10)
    model.solve(problem, mode=mode, seed=43)

    assert model.mode == mode
    assert len(model.pop) == model.pop_size
    assert model.nfe_counter == model.pop_size * (1 + stages * model.epoch)
    for agent in model.pop:
        assert agent.target.fitness == pytest.approx(sphere(agent.solution))
        if optimizer is SSpiderA.DevSSpiderA:
            expected = np.log(1. / (abs(agent.target.fitness) + model.EPSILON) + 1)
            assert agent.intensity == pytest.approx(expected)

    # SOO uses immediate updates in single mode and a fixed population for each batch.
    reference = optimizer(epoch=model.epoch, pop_size=model.pop_size)
    reference_mode = "swarm" if optimizer is SOO.OriginalSOO and mode != "single" else "single"
    reference.solve(problem, mode=reference_mode, seed=43)
    np.testing.assert_array_equal([a.solution for a in model.pop], [a.solution for a in reference.pop])
    np.testing.assert_array_equal(model.history.list_global_best_fit, reference.history.list_global_best_fit)
