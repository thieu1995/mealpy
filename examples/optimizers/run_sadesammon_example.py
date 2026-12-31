"""Screen differential evolution trials in a two-dimensional embedding."""

import numpy as np
from mealpy import FloatVar, SADESammon


def objective(x):
    return np.sum(np.cumsum(x) ** 2)


problem = dict(bounds=FloatVar(lb=[-2.] * 8, ub=[2.] * 8), obj_func=objective)

model = SADESammon.OriginalSADESammon(epoch=6, pop_size=16, reduced_dim=2, n_trials=10)
best = model.solve(problem, seed=42, termination={"max_fe": 60})
print("Solution", best.solution, "Fitness", best.target.fitness)
print("Real evaluations", model.nfe_counter)
