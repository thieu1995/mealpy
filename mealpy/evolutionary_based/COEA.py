"""Cooperative Coevolutionary Algorithm."""

import numpy as np
from mealpy.utils.continuous import ContinuousSearch
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalCOEA(ContinuousSearch, Optimizer):
    """
    Cooperative Coevolutionary Algorithm (COEA).

    Evolve one steady-state genetic population per coordinate and evaluate collaborators in
    the incumbent context.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 20.

    References
    ----------
    Potter and De Jong (2000). https://direct.mit.edu/evco/article/8/1/1/859/Cooperative-Coevolution-An-Architecture-for
    """

    OPT_INFO = OptInfo(name="Cooperative Coevolutionary Algorithm", year=2000, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.set_parameters(["epoch", "pop_size"])

    def before_main_loop(self):
        self.genes = self._positions().T.copy()
        self.rates = np.full_like(self.genes, 0.5)
        weights = np.arange(self.pop_size - 1, -1, -1)
        self.selection = weights / weights.sum()

    def _step(self, epoch):
        for j in range(self.dim):
            context = self._record.solution.copy()
            points = np.tile(context, (self.pop_size, 1))
            points[:, j] = self.genes[j]
            # A new collaborator can change every fitness in this coordinate.
            trials = self._batch(points)
            order = np.argsort([self._cost(a) for a in trials])
            i, k = order[self.generator.choice(self.pop_size, 2, replace=False, p=self.selection)]
            cross = self.generator.random() < self.rates[j, i]
            if cross:
                context[j] = 0.5 * (self.genes[j, i] + self.genes[j, k])
            else:
                context[j] = self.genes[j, i] + self.generator.uniform(self.lb[j], self.ub[j]) / 10
            child = self._one(context)
            worst = order[-1]
            better = self._cost(child) < self._cost(trials[worst])
            if cross:
                self.rates[j, i] = np.clip(self.rates[j, i] + (0.1 if better else -0.1), 0.05, 0.95)
            if better:
                self.genes[j, worst] = child.solution[j]
                self.rates[j, worst] = 0.5
                trials[worst] = child
            self.pop = trials
