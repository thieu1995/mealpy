#!/usr/bin/env python
# Created by "Thieu" at 16:05, 11/09/2022 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Tune BBO on a Sphere problem, export the trial scores, and solve again.

The problem stays the same while Tuner tries every combination in the
parameter grid. Each combination is run twice and ranked by its mean
fitness. The example uses n_jobs=1 to run those independent trials
sequentially. In a script you can use n_jobs greater than one for
parallel trials with a picklable objective and a main guard.

export_results saves the trial table for later comparison. resolve runs
the best configuration again and returns a fresh Agent, so its score
can differ from the mean score used to select the configuration.
"""

import numpy as np

from mealpy import BBO, FloatVar, Tuner


def sphere(solution):
    return np.sum(solution ** 2)


def main():
    problem = {
        "obj_func": sphere,
        "bounds": FloatVar(lb=[-10.0] * 10, ub=[10.0] * 10),
        "minmax": "min",
        "log_to": None,
    }
    grid = {"epoch": [10, 20], "pop_size": [20], "n_elites": [2, 3], "p_m": [0.01, 0.05]}
    tuner = Tuner(BBO.OriginalBBO(), grid)
    tuner.execute(problem=problem, n_trials=2, n_jobs=1)
    tuner.export_results(save_path="history", file_name="tuning_best_fit.csv")
    best = tuner.resolve()
    print(f"Best parameters = {tuner.best_params}")
    print(f"Mean trial fitness = {tuner.best_score:.6g}")
    print(f"Resolved fitness = {best.target.fitness:.6g}")


if __name__ == "__main__":
    main()
