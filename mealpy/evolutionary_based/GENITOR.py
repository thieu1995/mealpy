"""Genitor Steady-State Genetic Algorithm."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalGENITOR(ContinuousSearch, Optimizer):
    """
    Genitor Steady-State Genetic Algorithm (GENITOR).

    Choose parents by rank and adapt the probability of arithmetic crossover according to
    replacement success.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 50.
    cr : float
        Initial crossover probability. Default is 0.5.

    References
    ----------
    Whitley (1989). https://dl.acm.org/doi/10.5555/93126.93169
    """

    OPT_INFO = OptInfo(name="Genitor Steady-State Genetic Algorithm", year=1989, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, cr: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.cr = self.validator.check_float("cr", cr, [0., 1.])
        self.set_parameters(["epoch", "pop_size", "cr"])

    def _finalize_agent(self, agent):
        agent.cr = self.cr
        return super()._finalize_agent(agent)

    def _step(self, epoch):
        self.pop = self._rank(self.pop)
        weights = np.arange(self.pop_size - 1, -1, -1)
        i, j = self.generator.choice(self.pop_size, 2, replace=False, p=weights / weights.sum())
        a, b = self.pop[i], self.pop[j]
        cross = self.generator.random() < a.cr
        x = (a.solution + b.solution) / 2 if cross else a.solution + self.generator.uniform(self.lb, self.ub) / 10
        trial = self._one(x)
        success = self._cost(trial) < self._cost(self.pop[-1])
        if cross:
            a.cr = np.clip(a.cr + (0.1 if success else -0.1), 0.05, 0.95)
        if success:
            self.pop[-1] = trial
