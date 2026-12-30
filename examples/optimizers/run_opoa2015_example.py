"""Use OPOA2015 to locate the minimum of a shifted, anisotropic quadratic."""

import numpy as np
from mealpy import FloatVar, OPOA2015


def objective(x):
    return np.arange(1, x.size + 1) @ (x - 0.25) ** 2


if __name__ == "__main__":
    problem = dict(bounds=FloatVar(lb=[-3.] * 5, ub=[3.] * 5), obj_func=objective, minmax="min")
    model = OPOA2015.OriginalOPOA2015(epoch=40)
    best = model.solve(problem, seed=42)
    print("Solution", best.solution, "Objective", best.target.fitness, "Evaluations", model.nfe_counter)
