"""Refine a particle swarm with an analytic gradient."""

import numpy as np
from mealpy import FloatVar, GPSO


def objective(x):
    return np.sum(1 - np.cos(x) + 0.05 * x ** 2)


def gradient(x):
    return np.sin(x) + 0.1 * x


problem = dict(bounds=FloatVar(lb=[-8.] * 3, ub=[8.] * 3), obj_func=objective, gradient=gradient)

model = GPSO.OriginalGPSO(epoch=20, pop_size=15, local_steps=4)
best = model.solve(problem, seed=42)
print("Solution", best.solution, "Fitness", best.target.fitness)
