"""Cooperate across a fitness-estimation swarm and a social-learning swarm."""

import numpy as np
from mealpy import FloatVar, SACOSO


def objective(x):
    return np.sum(x ** 2) + np.sum(x) ** 2


problem = dict(bounds=FloatVar(lb=[-1.] * 10, ub=[1.] * 10), obj_func=objective)

model = SACOSO.OriginalSACOSO(epoch=8, pop_size=30, n_fes=6)
best = model.solve(problem, seed=42, termination={"max_fe": 60})
print("Solution", best.solution, "Fitness", best.target.fitness)
print("Real evaluations", model.nfe_counter)
