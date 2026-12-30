"""Balance learners and PSO particles under an evaluation budget."""

import numpy as np
from mealpy import FloatVar, SAMSO


def objective(x):
    return np.sum((x - np.arange(len(x))) ** 2)


problem = dict(bounds=FloatVar(lb=[-10.] * 6, ub=[10.] * 6), obj_func=objective)

model = SAMSO.OriginalSAMSO(epoch=12, pop_size=20, exponent=1.5)
best = model.solve(problem, seed=42, termination={"max_fe": 60})
print("Solution", best.solution, "Fitness", best.target.fitness)
print("Real evaluations", model.nfe_counter)
