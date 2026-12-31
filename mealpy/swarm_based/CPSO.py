"""Cooperative Particle Swarm Optimization."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalCPSO(ContinuousSearch, Optimizer):
    """
    Cooperative Particle Swarm Optimization (CPSO).

    Evolve one swarm per coordinate. Evaluate each coordinate in the current best full
    vector.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 30.

    References
    ----------
    Van den Bergh et al. (2004). https://ieeexplore.ieee.org/document/1304845
    """

    OPT_INFO = OptInfo(name="Cooperative Particle Swarm Optimization", year=2004, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 30, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.set_parameters(["epoch", "pop_size"])

    def before_main_loop(self):
        self.positions = self._positions()
        self.limit = 0.2 * (self.ub - self.lb)
        self.velocity = self.generator.uniform(-self.limit, self.limit, self.positions.shape)
        self.personal = self.positions.copy()
        self.costs = np.full_like(self.positions, np.inf)

    def _step(self, epoch):
        inertia = 1 - self._progress(epoch - 1)
        for j in range(self.dim):
            for i in range(self.pop_size):
                x = self.positions[i, j]
                r, s = self.generator.random(2) * 1.49
                v = inertia * self.velocity[i, j] + r * (self.personal[i, j] - x) + s * (self._record.solution[j] - x)
                self.velocity[i, j] = np.clip(v, -self.limit[j], self.limit[j])
                candidate = self._record.solution.copy()
                candidate[j] = x + self.velocity[i, j]
                trial = self._one(candidate)
                self.pop[i] = trial
                self.positions[i, j] = trial.solution[j]
                if self._cost(trial) < self.costs[i, j]:
                    self.costs[i, j] = self._cost(trial)
                    self.personal[i, j] = trial.solution[j]
