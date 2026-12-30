"""Use Kriging along lines in a twelve-dimensional search space."""

import numpy as np
from mealpy import FloatVar, L2SMEA


def objective(x):
    return np.sum((x - 0.25) ** 2) + np.sum(np.diff(x) ** 2)


problem = dict(bounds=FloatVar(lb=[-1.] * 12, ub=[1.] * 12), obj_func=objective)

model = L2SMEA.OriginalL2SMEA(epoch=5, pop_size=24, n_lines=4, inner_epoch=6)
best = model.solve(problem, seed=42, termination={"max_fe": 60})
print("Solution", best.solution, "Fitness", best.target.fitness)
print("Real evaluations", model.nfe_counter)
