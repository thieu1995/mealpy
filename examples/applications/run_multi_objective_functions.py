#!/usr/bin/env python
# Created by "Thieu" at 17:40, 06/11/2021 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Minimize a weighted combination of three objectives on two coordinates.

Each candidate supplies x and y to the Booth, Bukin, and Matyas functions.
Each function returns its own score and can favor a different location.
MEALPY ranks candidates by 0.4 × Booth + 0.1 × Bukin + 0.5 × Matyas.
The weights set the trade-off, and the scale of each function also affects
its contribution. This run finds a compromise for the chosen weights.

The returned target contains both the weighted fitness and the individual
scores. The two charts show the weighted fitness and each component for
the same sequence of global-best solutions.
"""

import numpy as np
from mealpy import FloatVar, SMA


## Link: https://en.wikipedia.org/wiki/Test_functions_for_optimization
def objective_function(solution):

    def booth(x, y):
        return (x + 2*y - 7)**2 + (2*x + y - 5)**2

    def bukin(x, y):
        return 100 * np.sqrt(np.abs(y - 0.01 * x**2)) + 0.01 * np.abs(x + 10)

    def matyas(x, y):
        return 0.26 * (x**2 + y**2) - 0.48 * x * y

    return [booth(solution[0], solution[1]), bukin(solution[0], solution[1]), matyas(solution[0], solution[1])]


def main():
    problem = {
        "obj_func": objective_function,
        "bounds": FloatVar(lb=(-10, -10), ub=(10, 10)),
        "minmax": "min",
        "log_to": None,
        "obj_weights": [0.4, 0.1, 0.5],
    }
    optimizer = SMA.OriginalSMA(epoch=100, pop_size=50, p_t=0.03)
    best = optimizer.solve(problem, seed=42)
    print(f"Best solution = {best.solution}")
    print(f"Individual objectives = {best.target.objectives}")
    print(f"Weighted fitness = {best.target.fitness:.6g}")
    optimizer.history.save_global_objectives_chart(verbose=False)
    optimizer.history.save_global_best_fitness_chart(verbose=False)


if __name__ == "__main__":
    main()
