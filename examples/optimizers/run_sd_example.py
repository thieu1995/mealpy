"""Use bounded finite differences and Armijo backtracking."""

import numpy as np
from mealpy import FloatVar, SD


def objective(x):
    return np.sum((x - 1) ** 2)


problem = dict(bounds=FloatVar(lb=[-3.] * 3, ub=[3.] * 3), obj_func=objective)

model = SD.OriginalSD(epoch=20, beta=0.6, sigma=0.4)
best = model.solve(problem, seed=42)
print("Solution", best.solution, "Fitness", best.target.fitness)
