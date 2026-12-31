"""Minimize a nonsmooth loss with a user-supplied triangle."""

import numpy as np
from mealpy import FloatVar, NelderMead


def objective(x):
    return np.linalg.norm(x - [1., -0.5], ord=1)


vertices = np.array([[0., 0.], [1., 0.], [0., -1.]])
problem = dict(bounds=FloatVar(lb=[-2.] * 2, ub=[2.] * 2), obj_func=objective)

model = NelderMead.OriginalNelderMead(epoch=60)
best = model.solve(problem, seed=42, starting_solutions=vertices)
print("Solution", best.solution, "Fitness", best.target.fitness)
