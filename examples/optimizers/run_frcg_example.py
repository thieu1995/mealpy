"""Minimize a least-squares error using conjugate directions."""

import numpy as np
from mealpy import FloatVar, FRCG


matrix = np.array([[1., 0.], [1., 1.], [1., 2.]])
target = np.array([2., 3., 4.])


def loss(x):
    return np.sum((matrix @ x - target) ** 2)


def gradient(x):
    return 2 * matrix.T @ (matrix @ x - target)


problem = dict(bounds=FloatVar(lb=[-5., -5.], ub=[5., 5.]), obj_func=loss, gradient=gradient)

model = FRCG.OriginalFRCG(epoch=35)
best = model.solve(problem, seed=42)
print("Solution", best.solution, "Fitness", best.target.fitness)
