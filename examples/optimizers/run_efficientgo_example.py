"""Choose one expensive measurement per round by expected improvement."""

import numpy as np
from mealpy import FloatVar, EfficientGO


def forrester(x):
    return (6 * x[0] - 2) ** 2 * np.sin(12 * x[0] - 4)


problem = dict(bounds=FloatVar(lb=0., ub=1.), obj_func=forrester)

model = EfficientGO.OriginalEfficientGO(epoch=10, pop_size=12, inner_evals=200)
best = model.solve(problem, seed=42, termination={"max_fe": 60})
print("Solution", best.solution, "Fitness", best.target.fitness)
print("Real evaluations", model.nfe_counter)
