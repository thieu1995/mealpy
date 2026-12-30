"""Ant colony optimization on directed permutation tours."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.space import PermutationVar


class OriginalACO(Optimizer):
    """
    Ant Colony Optimization for cyclic permutations (Dorigo and Di Caro, 1999).

    Use one PermutationVar. The optional problem attribute `cost_matrix`
    gives nonnegative edge costs indexed by encoded labels. Without it, all
    edges have equal prior desirability. Supply the objective separately.
    The closing edge receives pheromone as well.

    Parameters
    ----------
    epoch, pop_size : int
        Number of rounds and ants.
    evaporation : float
        Fraction of trail intensity lost per round, strictly between 0 and 1.

    References
    ----------
    Dorigo, M. and Di Caro, G. (1999). Ant colony optimization, a new
    meta-heuristic. Proceedings of CEC 1999. doi:10.1109/CEC.1999.782657
    """

    OPT_INFO = OptInfo(name="Ant Colony Optimization", year=1999, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, evaporation: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [2, 10000])
        self.evaporation = self.validator.check_float("evaporation", evaporation, (0, 1))
        self.set_parameters(["epoch", "pop_size", "evaporation"])

    def initialize_variables(self):
        if len(self.problem.bounds) != 1 or not isinstance(self.problem.bounds[0], PermutationVar):
            raise ValueError("ACO requires one PermutationVar.")
        n = self.problem.n_dims
        self.pheromone = np.ones((n, n))
        self.cost = np.asarray(getattr(self.problem, "cost_matrix", np.ones((n, n))), dtype=float)
        if self.cost.shape != (n, n) or not np.all(np.isfinite(self.cost)) or np.any(self.cost < 0):
            raise ValueError("cost_matrix must be a finite nonnegative square matrix with one row per node.")

    def generate_empty_agent(self, solution=None):
        agent = super().generate_empty_agent(solution)
        if not np.array_equal(np.sort(agent.solution), np.arange(self.problem.n_dims)):
            raise ValueError("ACO requires each starting solution to be a permutation of the encoded node indices.")
        agent.solution = np.asarray(agent.solution, dtype=int)
        return agent

    def _tour(self):
        n = self.problem.n_dims
        path = np.empty(n, dtype=int)
        path[0] = self.generator.integers(n)
        unused = np.ones(n, dtype=bool)
        for i in range(1, n):
            node = path[i - 1]
            unused[node] = False
            choices = np.flatnonzero(unused)
            weight = 1 / (self.cost[node, choices] / self.pheromone[node, choices] + 1e-6)
            path[i] = self.generator.choice(choices, p=weight / weight.sum())
        return path

    def evolve(self, epoch):
        ants = [self.generate_empty_agent(self._tour()) for _ in self.pop]
        if self.mode == "single":
            for ant in ants:
                ant.target = self.get_target(ant.solution)
        self.pop = self.update_target_for_population(ants)
        costs = np.array([a.target.fitness for a in self.pop], dtype=float)
        if self.problem.minmax == "max":
            costs = -costs
        # Shift signed objectives as a group to preserve the order of rewards.
        if costs.min() <= 0:
            costs += 1 - costs.min()
        self.pheromone *= 1 - self.evaporation
        self.pheromone += 1e-6
        for ant, cost in zip(self.pop, costs):
            self.pheromone[ant.solution, np.roll(ant.solution, -1)] += 1 / cost
