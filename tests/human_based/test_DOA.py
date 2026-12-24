#!/usr/bin/env python
# Created by "Madson" 21:23, 9/30/2026   ----------%
#       Email: madsonddias@gmail.com                %
#       Github: https://github.com/omadson          %
# --------------------------------------------------%

import numpy as np

from mealpy import DOA, FloatVar


def test_doa_returns_a_bounded_solution_with_more_agents_than_dimensions(sphere_problem):
    # The last 10% of epochs use the exploitation phase.
    model = DOA.OriginalDOA(epoch=10, pop_size=50)
    best = model.solve(sphere_problem, seed=42)

    assert isinstance(best.solution, np.ndarray)
    assert best.solution.shape == model.problem.lb.shape
    assert np.all(best.solution >= model.problem.lb)
    assert np.all(best.solution <= model.problem.ub)


def test_doa_single_dimension(sphere_problem):
    model = DOA.OriginalDOA(epoch=20, pop_size=5)
    best = model.solve(dict(sphere_problem, bounds=FloatVar(lb=[-2.0], ub=[3.0])), seed=42)
    assert best.solution.shape == (1,)
    assert -2.0 <= best.solution[0] <= 3.0


def test_doa_exploitation_uses_dimension_bounds(sphere_problem):
    # Disjoint ranges expose a wrong bound even when every agent index is valid.
    lb = np.arange(5, dtype=float) * 10 + 1
    ub = lb + 2
    model = DOA.OriginalDOA(epoch=20, pop_size=5)
    model.check_problem(dict(sphere_problem, bounds=FloatVar(lb=lb, ub=ub)), seed=25)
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
