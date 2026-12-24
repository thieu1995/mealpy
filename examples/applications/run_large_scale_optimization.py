#!/usr/bin/env python
# Created by "Thieu" at 15:22, 31/10/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Solve a 10,000-variable Sphere problem with a short evaluation budget.

Each of the 10,000 coordinates has its own continuous bound. The objective
still receives a single vector, and NumPy evaluates the sum of squares in
one operation. This example uses a small population and a short run to
illustrate the problem size. The reported evaluation count is a separate
measure of search effort from the number of variables.
"""

import numpy as np

from mealpy import FloatVar, SHADE


def sphere(solution):
    return np.sum(solution ** 2)


def main():
    n_dims = 10_000
    problem = {
        "obj_func": sphere,
        "bounds": FloatVar(lb=[-1000.0] * n_dims, ub=[1000.0] * n_dims),
        "minmax": "min",
        "log_to": None,
    }
    optimizer = SHADE.OriginalSHADE(epoch=20, pop_size=30)
    best = optimizer.solve(problem, seed=42)
    print(f"Variables = {best.solution.size}, evaluations = {optimizer.nfe_counter}")
    print(f"Best fitness = {best.target.fitness:.6g}")


if __name__ == "__main__":
    main()
