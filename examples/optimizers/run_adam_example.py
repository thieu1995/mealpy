"""Fit a straight line with bias-corrected first and second moments."""

import numpy as np
from mealpy import FloatVar, Adam


t = np.linspace(-1., 1., 30)
design = np.column_stack((t, np.ones_like(t)))
observed = 2 * t + 0.5


def mse(weights):
    return np.mean((design @ weights - observed) ** 2)


def gradient(weights):
    return 2 * design.T @ (design @ weights - observed) / len(t)


problem = dict(bounds=FloatVar(lb=[-4., -4.], ub=[4., 4.]), obj_func=mse, gradient=gradient)

model = Adam.OriginalAdam(epoch=100, alpha=0.08)
best = model.solve(problem, seed=42)
print("Solution", best.solution, "Fitness", best.target.fitness)
