"""Minimize the five-dimensional Rosenbrock function with an evaluation budget."""

import numpy as np
from mealpy import AGSK, FloatVar


def rosenbrock(x):
    return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)


problem = dict(bounds=FloatVar(lb=[-3.] * 5, ub=[3.] * 5), obj_func=rosenbrock)
model = AGSK.OriginalAGSK(epoch=500, pop_size=100)
best = model.solve(problem, termination={"max_fe": 5000}, seed=42)
print("Solution", best.solution, "Objective", best.target.fitness)
print("Evaluations", model.nfe_counter, "Final population", len(model.pop))
