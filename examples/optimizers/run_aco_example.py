"""Find a short round trip through five locations."""

import numpy as np
from mealpy import PermutationVar, ACO


coordinates = np.array([[0, 0], [1, 3], [3, 0], [2, 1], [3, 2]])
cost = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=2)


def tour_length(x):
    route = x.astype(int)
    return cost[route, np.roll(route, -1)].sum()


problem = dict(bounds=PermutationVar(tuple("ABCDE")), obj_func=tour_length, cost_matrix=cost)

model = ACO.OriginalACO(epoch=20, pop_size=16, evaporation=0.5)
best = model.solve(problem, seed=42)
print("Route", model.problem.decode_solution(best.solution)["permutation"])
print("Round-trip distance", best.target.fitness)
