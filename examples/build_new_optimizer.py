#!/usr/bin/env python
# Created by "Thieu" at 18:01, 28/08/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

"""Implement an optimizer using MEALPY's population and agent lifecycle.

Subclass Optimizer and register the parameters you accept in __init__ so
MEALPY can inspect them and reconstruct the model for utilities like Tuner.
initialize_variables runs once per solve, before the population is
initialized. The inherited initialization supports both generated agents
and starting_solutions supplied by the caller.

This teaching algorithm starts each epoch with the population sorted by
fitness. It occasionally replaces one lower-ranked agent with a random
restart, moves the other lower-ranked agents around the current best, and
nudges the higher-ranked agents toward that best. The step size shrinks
over time. MEALPY calls evolve with a one-based epoch counter.

correct_solution enforces the problem bounds. generate_agent evaluates
the corrected candidate and attaches its Target. get_better_agent uses the
problem's minmax setting when choosing between the candidate and the
incumbent. The example uses sequential evaluation for its in-place updates.
"""

import numpy as np

from mealpy import FloatVar, Optimizer


class MyAlgorithm(Optimizer):
    """Update a sorted population with random restarts and moves toward its best agent."""

    def __init__(self, epoch=50, pop_size=50, m_clusters=2, p1=0.75, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [10, 10000])
        self.m_clusters = self.validator.check_int("m_clusters", m_clusters, [2, 5])
        self.p1 = self.validator.check_float("p1", p1, (0, 1))
        self.set_parameters(["epoch", "pop_size", "m_clusters", "p1"])
        self.sort_flag = True
        self.is_parallelizable = False

    def initialize_variables(self):
        self.n_agents = self.pop_size // self.m_clusters
        self.span = self.problem.ub - self.problem.lb

    def evolve(self, epoch):
        step_size = 1 - epoch / self.epoch
        best_position = self.pop[0].solution.copy()

        # Restart one lower-ranked agent to restore variety in the population.
        if self.generator.random() < self.p1:
            index = self.generator.integers(self.n_agents, self.pop_size)
            self.pop[index] = self.generate_agent()

        for index, current in enumerate(self.pop):
            # Explore around the best with lower-ranked agents and move the others toward it.
            if index >= self.n_agents:
                candidate = best_position + step_size * self.span * self.generator.normal(size=self.problem.n_dims)
            elif index == 0:
                candidate = best_position + step_size * self.span * self.generator.random(self.problem.n_dims)
            else:
                candidate = current.solution + step_size * (best_position - current.solution)
            # Evaluate the corrected proposal before comparing it with the current agent.
            trial = self.generate_agent(self.correct_solution(candidate))
            self.pop[index] = self.get_better_agent(trial, current, self.problem.minmax)


def sphere(solution):
    return np.sum(solution ** 2)


def main():
    problem = {
        "obj_func": sphere,
        "bounds": FloatVar(lb=[-10.0] * 5, ub=[10.0] * 5),
        "minmax": "min",
        "log_to": None,
    }
    model = MyAlgorithm()
    best = model.solve(problem, seed=42)
    print(f"Best solution = {best.solution}, fitness = {best.target.fitness:.6g}")


if __name__ == "__main__":
    main()
