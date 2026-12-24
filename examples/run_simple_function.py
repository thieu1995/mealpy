#!/usr/bin/env python
# Created by "Thieu" at 18:37, 27/10/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Minimize a Sphere function with a seeded MEALPY optimizer.

The candidate consists of five real coordinates. FloatVar defines the
interval of each coordinate, and obj_func receives the candidate as a
NumPy array. The Sphere objective sums the squared coordinates, so the
known minimum is zero when all five coordinates equal zero.

epoch and pop_size configure the search, while seed controls random
draws for this solve. The returned Agent exposes its coordinates as
solution and its objective as target.fitness.
"""

import numpy as np

from mealpy import BBO, FloatVar


def sphere(solution):
    return np.sum(solution ** 2)


def main():
    problem = {
        "obj_func": sphere,
        "bounds": FloatVar(lb=[-10.0] * 5, ub=[10.0] * 5, name="x"),
        "minmax": "min",
        "log_to": None,
    }
    model = BBO.OriginalBBO(epoch=50, pop_size=30)
    best = model.solve(problem, seed=42)
    print(f"Best solution = {best.solution}")
    print(f"Best fitness = {best.target.fitness:.6g}")


if __name__ == "__main__":
    main()
