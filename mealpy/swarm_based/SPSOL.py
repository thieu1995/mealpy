"""Local Ring Particle Swarm Optimization."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalSPSOL(ContinuousSearch, Optimizer):
    """
    Local Ring Particle Swarm Optimization (SPSOL).

    Use the best personal record in each three-particle ring neighborhood and linearly
    decreasing inertia.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 30.

    References
    ----------
    Blackwell et al. (2018). https://ieeexplore.ieee.org/abstract/document/8531770
    """

    OPT_INFO = OptInfo(name="Local Ring Particle Swarm Optimization", year=2018, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 30, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.set_parameters(["epoch", "pop_size"])

    def before_main_loop(self):
        self.limit = 0.2 * (self.ub - self.lb)
        self.velocity = self.generator.uniform(-self.limit, self.limit, (self.pop_size, self.dim))
        self.personal = list(self.pop)

    def _step(self, epoch):
        inertia = 0.9 - 0.5 * self._progress(epoch)
        for i, a in enumerate(self.pop):
            neighbors = [self.personal[j % self.pop_size] for j in (i - 1, i, i + 1)]
            local = min(neighbors, key=self._cost)
            r, s = 2 * self.generator.random((2, self.dim))
            v = inertia * self.velocity[i] + r * (self.personal[i].solution - a.solution) + s * (local.solution - a.solution)
            self.velocity[i] = np.clip(v, -self.limit, self.limit)
            self.pop[i] = self._one(a.solution + self.velocity[i])
            self.personal[i] = min(self.personal[i], self.pop[i], key=self._cost)
