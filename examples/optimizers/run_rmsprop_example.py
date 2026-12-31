"""Scale steps on a quadratic with unequal curvature."""

import numpy as np
from mealpy import FloatVar, RMSProp


scale = np.array([1., 10., 100.])


def objective(x):
    return np.sum(scale * x ** 2)


def gradient(x):
    return 2 * scale * x


problem = dict(bounds=FloatVar(lb=[-3.] * 3, ub=[3.] * 3), obj_func=objective, gradient=gradient)

model = RMSProp.OriginalRMSProp(epoch=80, alpha=0.1, rho=0.9)
best = model.solve(problem, seed=42)
print("Solution", best.solution, "Fitness", best.target.fitness)
