"""Regression tests for the correspondence between a solution and its target."""

from itertools import chain

import numpy as np
import pytest

from mealpy import AAA, ArchOA, BeesA, FOA, GA, HBO, ICA, SBO, THRO, TSeedA, TWO, WHO, FloatVar, PermutationVar


OPTIMIZERS = [
    AAA.OriginalAAA, SBO.OriginalSBO, TSeedA.OriginalTSeedA, WHO.OriginalWHO,
    HBO.OriginalHBO, ICA.OriginalICA, THRO.OriginalTHRO, ArchOA.OriginalArchOA,
    TWO.OppoTWO, TWO.LevyTWO, FOA.OriginalFOA, FOA.DevFOA, FOA.WhaleFOA,
    BeesA.OriginalBeesA, BeesA.ProbBeesA, GA.SingleGA,
]


def cost(solution):
    # A symmetric function such as sum(x**2) gives every permutation the same fitness.
    return 1.0 + np.sum((solution - np.arange(len(solution))) ** 2)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("mode", ["single", "swarm"])
@pytest.mark.parametrize("permutation", [True, False], ids=["permutation", "float"])
def test_fitness_matches_stored_solution(optimizer, mode, permutation):
    n_dims = 8
    bounds = PermutationVar(tuple(range(n_dims))) if permutation else FloatVar(lb=(-1.,) * n_dims, ub=(1.,) * n_dims)
    evaluated = []

    def objective(solution):
        evaluated.append(solution.copy())
        return cost(solution)

    # Exercise mutation without crossover and use a complete cycle for HBO.
    kwargs = {"pc": 0.01} if optimizer is GA.SingleGA else {}
    pop_size = 12 if optimizer is TSeedA.OriginalTSeedA else 20
    model = optimizer(epoch=25 if optimizer is HBO.OriginalHBO else 3, pop_size=pop_size, **kwargs)
    problem = dict(bounds=bounds, obj_func=objective, log_to=None, save_population=True)
    best = model.solve(problem, mode=mode, seed=43)

    assert len(evaluated) == model.nfe_counter
    history = model.history
    for agent in chain([best], model.pop, history.list_global_best, history.list_current_best,
                       history.list_global_worst, history.list_current_worst, *history.list_population):
        assert agent.target.fitness == pytest.approx(cost(agent.solution))
    positions = np.asarray(evaluated)
    if permutation:
        assert np.all(np.sort(positions, axis=1) == np.arange(n_dims))
    else:
        assert np.all((positions >= bounds.lb) & (positions <= bounds.ub))


@pytest.mark.parametrize("optimizer", [FOA.OriginalFOA, FOA.DevFOA, FOA.WhaleFOA])
def test_foa_preserves_supplied_positions(optimizer):
    bounds = PermutationVar(tuple(range(5)))
    starts = np.array([np.roll(np.arange(5), k) for k in range(5)], dtype=float)
    evaluated = []

    def objective(solution):
        evaluated.append(solution.copy())
        return cost(solution)

    model = optimizer(epoch=2, pop_size=len(starts))
    model.solve(dict(bounds=bounds, obj_func=objective, log_to=None), seed=43, starting_solutions=starts)
    np.testing.assert_array_equal(evaluated[:len(starts)], starts)
