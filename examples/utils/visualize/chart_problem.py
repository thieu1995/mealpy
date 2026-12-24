"""Shared weighted problem for the chart examples.

The example evaluates three objective components for every candidate.
MEALPY multiplies those components by obj_weights and sums them into one
fitness for ranking candidates. History keeps the individual objectives
for objective charts.

Trajectory charts also need the position of each agent at each epoch.
Enable save_population only for the examples that use those positions,
since storing the entire population uses additional memory.
"""

import numpy as np

from mealpy import BBO, FloatVar


def objectives(solution):
    squared = np.square(solution)
    return [
        (np.sum(squared) - np.mean(solution)) / len(solution),
        np.sum(np.sqrt(np.abs(solution))),
        np.sum(np.mean(squared) - solution),
    ]


def solve_chart_problem(*, save_population=False):
    problem = {
        "obj_func": objectives,
        "bounds": FloatVar(
            lb=[-10, -5, -15, -20, -10, -15, -10, -30],
            ub=[10, 5, 15, 20, 50, 30, 100, 85],
        ),
        "minmax": "min",
        "obj_weights": [0.2, 0.5, 0.3],
        "save_population": save_population,
        "log_to": None,
    }
    model = BBO.OriginalBBO(epoch=50, pop_size=30)
    best = model.solve(problem, seed=42)
    print(f"Best solution = {best.solution}, weighted fitness = {best.target.fitness:.6g}")
    return model.history
