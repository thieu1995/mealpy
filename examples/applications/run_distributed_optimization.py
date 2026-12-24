#!/usr/bin/env python
# Created by "Thieu" at 15:19, 31/10/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Compare the thread and process modes with an importable objective function.

The same objective, bounds, and seed are used for each run. Thread mode
evaluates candidates using workers in the same process, while process
mode uses separate Python processes. The Sphere objective is cheap, so
these runs illustrate how to choose a mode and set n_workers.

Process workers must be able to import the objective. Define it at module
scope and keep the code that launches workers under the main guard.
Parallelization support is specific to each optimizer.

Background paper
https://doi.org/10.1016/j.sysarc.2023.102871
"""

import numpy as np

from mealpy import BBO, FloatVar


def sphere(solution):
    return np.sum(solution ** 2)


def main():
    problem = {
        "obj_func": sphere,
        "bounds": FloatVar(lb=[-100.0] * 30, ub=[100.0] * 30),
        "minmax": "min",
        "log_to": None,
    }
    for mode in ("thread", "process"):
        optimizer = BBO.OriginalBBO(epoch=5, pop_size=20)
        best = optimizer.solve(problem, mode=mode, n_workers=2, seed=42)
        print(f"{mode} mode, fitness = {best.target.fitness:.6g}")


# Spawned processes must be able to import the module without running main().
if __name__ == "__main__":
    main()
