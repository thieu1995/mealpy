"""Explore a multimodal Rastrigin function using Cauchy mutations."""

import numpy as np
from mealpy import FloatVar, FEP


def rastrigin(x):
    return np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x) + 10)


problem = dict(bounds=FloatVar(lb=[-5.12] * 6, ub=[5.12] * 6), obj_func=rastrigin)

model = FEP.OriginalFEP(epoch=60, pop_size=40, n_bouts=10)
best = model.solve(problem, seed=42)
print("Solution", best.solution, "Fitness", best.target.fitness)
