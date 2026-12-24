#!/usr/bin/env python
# Created by "Thieu" at 18:18, 05/11/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Assign every maintenance task to one asset and minimize the busiest asset's downtime.

The duration matrix gives the downtime for each task on each possible asset.
A candidate such as [2, 0, 2] assigns tasks 0 and 2 to asset 2 and task 1 to
asset 0. Integer bounds give each task exactly one asset.

Tasks on the same asset run in sequence, so their durations add together.
Different assets can undergo maintenance concurrently. The downtime that
determines when maintenance is complete is therefore the longest asset
workload. This example minimizes that maximum. It assumes tasks are
available from the start and each asset can handle all the listed tasks.

Application background
----------------------

In maintenance scheduling, the goal is to optimize the schedule for performing maintenance tasks on
various assets or equipment. The objective is to minimize downtime and maximize the utilization of
assets while considering various constraints such as resource availability, task dependencies,
and time constraints.
"""

import numpy as np

from mealpy import IntegerVar, Problem, WOA


class MaintenanceSchedulingProblem(Problem):
    def __init__(self, durations, **kwargs):
        self.durations = np.asarray(durations)
        self.n_tasks, self.n_assets = self.durations.shape
        bounds = IntegerVar(lb=[0] * self.n_tasks, ub=[self.n_assets - 1] * self.n_tasks, name="asset_by_task")
        super().__init__(bounds=bounds, minmax="min", **kwargs)

    def asset_downtime(self, assignments):
        # Select one duration per task, then group those durations by asset.
        durations = self.durations[np.arange(self.n_tasks), assignments]
        return np.bincount(assignments, weights=durations, minlength=self.n_assets)

    def obj_func(self, solution):
        assignments = self.decode_solution(solution)["asset_by_task"]
        # Concurrent asset schedules finish when the last asset becomes available.
        return self.asset_downtime(assignments).max()


def main():
    durations = np.random.default_rng(42).integers(1, 10, size=(10, 5))
    problem = MaintenanceSchedulingProblem(durations, log_to=None)
    model = WOA.OriginalWOA(epoch=50, pop_size=20)
    best = model.solve(problem, seed=42)
    assignments = problem.decode_solution(best.solution)["asset_by_task"]

    print(f"Asset assigned to each task = {assignments}")
    print(f"Downtime by asset = {problem.asset_downtime(assignments)}")
    print(f"Maximum downtime = {best.target.fitness:g}")


if __name__ == "__main__":
    main()
