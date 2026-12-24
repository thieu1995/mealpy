#!/usr/bin/env python
# Created by "Thieu" at 17:48, 05/11/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Assign each employee to at most one shift and meet minimum staffing levels.

A roster assigns each employee to at most one shift. Each shift needs a
minimum number of employees, and assigning an employee to different shifts
can have different costs. Here, shift_costs[i, j] is the cost of assigning
employee i to shift j, and shift_requirements[j] is the minimum coverage.

Each position in the candidate corresponds to an employee, and its integer
value identifies the shift. With three shifts, indices 0 through 2 identify
shifts and index 3 means the employee is off duty. Coverage counts the
assignments per shift. The fitness adds the assignment cost and a penalty
for each unfilled position. The penalty exceeds the maximum possible roster
cost so a fully staffed roster ranks ahead of understaffed ones.

Application background
----------------------

Please keep in mind that this is a simplified implementation, and you may need to modify it according to the
  specific requirements and constraints of your employee rostering problem.
Additionally, you might want to introduce additional mechanisms or constraints such as fairness, employee
  preferences, or shift dependencies to enhance the model's effectiveness in real-world scenarios.

For example, if you have 5 employees and 3 shifts, a chromosome could be represented as [2, 1, 0, 2, 0],
where employee 0 is assigned to shift 2, employee 1 is assigned to shift 1, employee 2 is assigned to shift 0, and so on.
"""

import numpy as np

from mealpy import IntegerVar, Problem, WOA


class EmployeeRosteringProblem(Problem):
    def __init__(self, shift_costs, shift_requirements):
        self.shift_costs = np.asarray(shift_costs)
        self.shift_requirements = np.asarray(shift_requirements)
        n_employees, self.n_shifts = self.shift_costs.shape
        self.penalty = self.shift_costs.max(axis=1).sum() + 1
        self.employees = np.arange(n_employees)
        # Choice n_shifts represents an employee who is off duty.
        bounds = IntegerVar(lb=[0] * n_employees, ub=[self.n_shifts] * n_employees, name="shift")
        super().__init__(bounds=bounds, minmax="min", log_to=None)

    def coverage(self, assignment):
        return np.bincount(assignment, minlength=self.n_shifts + 1)[:self.n_shifts]

    def obj_func(self, solution):
        assignment = self.decode_solution(solution)["shift"]
        working = assignment != self.n_shifts
        cost = self.shift_costs[self.employees[working], assignment[working]].sum()
        shortage = np.maximum(0, self.shift_requirements - self.coverage(assignment)).sum()
        return cost + self.penalty * shortage


def main():
    problem = EmployeeRosteringProblem(
        shift_costs=[[10, 8, 12], [8, 10, 14], [6, 9, 15], [12, 9, 8], [12, 10, 7], [9, 8, 10], [11, 12, 13]],
        shift_requirements=[2, 1, 3],
    )
    best = WOA.OriginalWOA(epoch=70, pop_size=30).solve(problem, seed=42)
    assignment = problem.decode_solution(best.solution)["shift"]
    labels = [str(shift + 1) if shift < problem.n_shifts else "off" for shift in assignment]
    print(f"Assigned shift by employee = {labels}")
    print(f"Shift coverage = {problem.coverage(assignment)}")
    print(f"Penalized cost = {best.target.fitness:g}")


if __name__ == "__main__":
    main()
