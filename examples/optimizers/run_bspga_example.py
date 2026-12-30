"""Find the binary mask with the largest weighted score."""

import numpy as np
from mealpy import BinaryVar, BSPGA


weights = np.array([5, -2, 3, -1, -3, 7, -4, 2, 1, 4, -5, 2])


def score(bits):
    return bits @ weights


problem = dict(bounds=BinaryVar(n_vars=len(weights)), obj_func=score, minmax="max")

model = BSPGA.OriginalBSPGA(epoch=20, pop_size=16, learning_rate=0.1)
best = model.solve(problem, seed=42)
print("Selected indices", np.flatnonzero(best.solution))
print("Score", best.target.fitness, "Distinct masks evaluated", model.nfe_counter)
