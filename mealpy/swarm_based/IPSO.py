"""Incremental Particle Swarm Optimization."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalIPSO(ContinuousSearch, Optimizer):
    """
    Incremental Particle Swarm Optimization (IPSO).

    Start with a single particle and add one interpolated particle per sweep until the
    size limit is reached.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    capacity : int
        Maximum swarm size. Default is 1000.

    References
    ----------
    De Oca et al. (2011). https://ieeexplore.ieee.org/document/5582312
    """

    OPT_INFO = OptInfo(name="Incremental Particle Swarm Optimization", year=2011, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, capacity: int = 1000, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.capacity = self.validator.check_int("capacity", capacity, [2, 10000])
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "capacity"])

    def before_main_loop(self):
        self.velocity = [np.zeros(self.dim)]
        self.personal = list(self.pop)

    def _step(self, epoch):
        limit = (self.ub - self.lb) / 2
        for i, a in enumerate(self.pop):
            r, s = 2.05 * self.generator.random((2, self.dim))
            v = self.velocity[i] + r * (self.personal[i].solution - a.solution) + s * (self._record.solution - a.solution)
            self.velocity[i] = np.clip(0.729 * v, -limit, limit)
            self.pop[i] = self._one(a.solution + self.velocity[i])
            self.personal[i] = min(self.personal[i], self.pop[i], key=self._cost)
        if len(self.pop) < self.capacity:
            x = self.generator.uniform(self.lb, self.ub)
            a = self._one(x + self.generator.random(self.dim) * (self._record.solution - x))
            self.pop.append(a)
            self.personal.append(a)
            self.velocity.append(np.zeros(self.dim))
