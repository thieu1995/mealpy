"""Use the original 7D plus D split for the multimodal Rastrigin function."""

import numpy as np
from mealpy import FloatVar, J2020


def rastrigin(x):
    return 10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))


dimension = 5
problem = dict(bounds=FloatVar(lb=[-5.12] * dimension, ub=[5.12] * dimension), obj_func=rastrigin)
model = J2020.OriginalJ2020(epoch=100, pop_size=8 * dimension)
best = model.solve(problem, seed=42)
print("Solution", best.solution, "Objective", best.target.fitness)
print("Group sizes", model.big_size, model.small_size)
