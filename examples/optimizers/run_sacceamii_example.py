"""Discover interacting coordinates before optimizing the blocks."""

import numpy as np
from mealpy import FloatVar, SACCEAMII


def objective(x):
    return (x[0] - x[2]) ** 2 + (x[1] * x[3] - 1) ** 2 + np.sum(x[4:] ** 2)


problem = dict(bounds=FloatVar(lb=[-2.] * 6, ub=[2.] * 6), obj_func=objective)

model = SACCEAMII.OriginalSACCEAMII(epoch=5, pop_size=6, group_size=2, inner_epoch=10)
best = model.solve(problem, seed=42, termination={"max_fe": 60})
print("Groups", model.groups)
print("Cost", best.target.fitness, "Real evaluations", model.nfe_counter)
