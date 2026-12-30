"""Minimize the sum of absolute coordinate errors with forager recruitment."""

import numpy as np
from mealpy import FloatVar, OFA


def absolute_error(x):
    return np.sum(np.abs(x - 0.25))


problem = dict(bounds=FloatVar(lb=[-2.] * 4, ub=[2.] * 4), obj_func=absolute_error)

model = OFA.OriginalOFA(epoch=60, pop_size=30)
best = model.solve(problem, seed=42)
print("Solution", best.solution, "Fitness", best.target.fitness)
