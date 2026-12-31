"""Minimize the Rosenbrock function from a specified point."""

import numpy as np
from mealpy import FloatVar, BFGS


def rosenbrock(x):
    return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2


problem = dict(bounds=FloatVar(lb=[-3., -3.], ub=[3., 3.]), obj_func=rosenbrock)

model = BFGS.OriginalBFGS(epoch=60)
best = model.solve(problem, seed=42, starting_solutions=np.array([[-1.2, 1.]]))
print("Solution", best.solution, "Fitness", best.target.fitness)
