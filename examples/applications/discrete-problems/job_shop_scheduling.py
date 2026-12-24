#!/usr/bin/env python
# Created by "Thieu" at 16:48, 05/11/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Decode a priority permutation into a feasible job shop schedule.

Each job has an ordered route of operations. The pair (machine, duration)
describes where an operation runs and how long it takes. Different jobs may
visit the same machines in different orders, and each machine processes at
most one operation at a time.

The optimizer searches permutations of distinct tokens, with one token for
every operation. A token identifies a job and schedules its next operation.
This keeps that job's route in order for every candidate permutation.
An operation starts when both its job and its machine are available.
The makespan is the latest operation end time, which the solver minimizes.

Application background
----------------------

Keep in mind that this is a simplified implementation, and you may need to modify it according to the
      specific requirements and constraints of your Job Shop Scheduling problem.
"""

import numpy as np

from mealpy import PermutationVar, Problem, WOA


class JobShopProblem(Problem):
    def __init__(self, routes):
        self.routes = routes
        self.n_machines = 1 + max(machine for route in routes for machine, _ in route)
        # Each job contributes one priority token per operation.
        self.jobs = np.repeat(np.arange(len(routes)), [len(route) for route in routes])
        bounds = PermutationVar(valid_set=tuple(range(len(self.jobs))), name="priorities")
        super().__init__(bounds=bounds, minmax="min", log_to=None)

    def schedule(self, priorities):
        next_operation = np.zeros(len(self.routes), dtype=int)
        job_available = np.zeros(len(self.routes), dtype=int)
        machine_available = np.zeros(self.n_machines, dtype=int)
        schedule = []
        for token in priorities:
            job = self.jobs[token]
            # Honor the job's operation order regardless of the token order.
            operation = next_operation[job]
            machine, duration = self.routes[job][operation]
            # Both the previous job operation and previous machine booking must finish.
            start = max(job_available[job], machine_available[machine])
            end = start + duration
            schedule.append((int(job), int(operation), machine, int(start), int(end)))
            job_available[job] = machine_available[machine] = end
            next_operation[job] += 1
        return schedule

    def obj_func(self, solution):
        priorities = self.decode_solution(solution)["priorities"]
        return max(end for _, _, _, _, end in self.schedule(priorities))


def main():
    routes = [[(0, 2), (1, 1), (2, 3)], [(1, 2), (2, 1), (0, 4)], [(2, 2), (0, 3), (1, 3)]]
    problem = JobShopProblem(routes)
    best = WOA.OriginalWOA(epoch=100, pop_size=20).solve(problem, seed=42)
    priorities = problem.decode_solution(best.solution)["priorities"]
    print(f"Makespan = {best.target.fitness:g}")
    for job, operation, machine, start, end in problem.schedule(priorities):
        print(f"Job {job}, operation {operation}, machine {machine}, [{start}, {end})")


if __name__ == "__main__":
    main()
