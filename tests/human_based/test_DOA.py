#!/usr/bin/env python
# Created by "Madson" 21:23, 9/30/2026   ----------%
#       Email: madsonddias@gmail.com                %
#       Github: https://github.com/omadson          %
# --------------------------------------------------%

from mealpy import FloatVar, DOA, Optimizer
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


def test_DOA_results(problem):
    # pop_size is larger than the number of dimensions, and the
    # last 10% of epochs use the exploitation phase
    models = [
        DOA.OriginalDOA(epoch=10, pop_size=50),
    ]

    for model in models:
        g_best = model.solve(problem)
        assert isinstance(model, Optimizer)
        assert isinstance(g_best.solution, np.ndarray)
        assert len(g_best.solution) == len(model.problem.lb)
        assert np.all(g_best.solution >= model.problem.lb)
        assert np.all(g_best.solution <= model.problem.ub)


def test_doa_single_dimension(problem):
    model = DOA.OriginalDOA(epoch=20, pop_size=5)
    best = model.solve(dict(problem, bounds=FloatVar(lb=[-2.0], ub=[3.0])), seed=42)
    assert best.solution.shape == (1,)
    assert -2.0 <= best.solution[0] <= 3.0


def test_doa_exploitation_uses_dimension_bounds(problem):
    # Disjoint ranges expose a wrong bound even when every agent index is valid.
    lb = np.arange(5, dtype=float) * 10 + 1
    ub = lb + 2
    model = DOA.OriginalDOA(epoch=20, pop_size=5)
    model.check_problem(dict(problem, bounds=FloatVar(lb=lb, ub=ub)), seed=25)
    model.mode = "single"
    midpoint = (lb + ub) / 2
    model.g_best = model.generate_agent(midpoint)

    # The penultimate epoch has a nonzero step small enough to avoid clipping.
    epoch = model.epoch - 1
    model.evolve(epoch)
    scale = (np.cos(epoch * np.pi / model.epoch) + 1) / 2
    steps = (np.array([agent.solution for agent in model.pop]) - midpoint) / scale
    changed = steps != 0
    assert np.any(changed)
    assert np.all(~changed | ((steps >= lb) & (steps <= ub)))
