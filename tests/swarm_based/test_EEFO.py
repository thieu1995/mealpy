import numpy as np

from mealpy import Optimizer
from mealpy.swarm_based.EEFO import OriginalEEFO


def test_eefo_returns_a_solution_with_float_fitness(sphere_problem):
    model = OriginalEEFO(epoch=10, pop_size=20)
    best = model.solve(sphere_problem, seed=42)

    assert isinstance(model, Optimizer)
    assert isinstance(best.solution, np.ndarray)
    assert best.solution.shape == model.problem.lb.shape
    assert isinstance(best.target.fitness, (float, np.floating))
