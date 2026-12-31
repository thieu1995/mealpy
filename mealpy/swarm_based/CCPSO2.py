"""Cooperatively Coevolving Particle Swarm Optimizer 2."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalCCPSO2(ContinuousSearch, Optimizer):
    """
    Cooperatively Coevolving Particle Swarm Optimizer 2 (CCPSO2).

    Regroup coordinates on stagnation and sample around personal and ring bests with
    Cauchy and normal kernels.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 30.
    p : float
        Probability of a Cauchy step. Default is 0.5.

    References
    ----------
    Li et al. (2012). https://ieeexplore.ieee.org/document/5910380/
    """

    OPT_INFO = OptInfo(name="Cooperatively Coevolving Particle Swarm Optimizer 2", year=2012, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 30, p: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.p = self.validator.check_float("p", p, [0., 1.])
        self.set_parameters(["epoch", "pop_size", "p"])

    def before_main_loop(self):
        self.positions = self._positions()
        self.sizes = [k for k in (2, 5, 10, 50, 100, 250) if k <= self.dim] or [1]
        self.width = None
        self.regroup = True

    def _step(self, epoch):
        if self.regroup:
            self.width = self.generator.choice([k for k in self.sizes if k != self.width] or self.sizes)
            order = self.generator.permutation(self.dim)
            self.groups = [order[i:i + self.width] for i in range(0, self.dim, self.width)]
            self.personal = self.positions.copy()
            self.costs = np.full((len(self.groups), self.pop_size), np.inf)
        previous = self._cost(self._record)
        for k, group in enumerate(self.groups):
            for i in range(self.pop_size):
                candidate = self._record.solution.copy()
                candidate[group] = self.positions[i, group]
                trial = self._one(candidate)
                self.pop[i] = trial
                if self._cost(trial) < self.costs[k, i]:
                    self.personal[i, group] = candidate[group]
                    self.costs[k, i] = self._cost(trial)
            ring = (np.arange(self.pop_size)[:, None] + np.arange(-1, 2)) % self.pop_size
            leaders = ring[np.arange(self.pop_size), self.costs[k, ring].argmin(axis=1)]
            x = self.personal[:, group]
            local = x[leaders]
            spread = np.abs(x - local)
            proposal = np.where(self.generator.random(x.shape) < self.p,
                                x + spread * self.generator.standard_cauchy(x.shape),
                                local + spread * self.generator.standard_normal(x.shape))
            self.positions[:, group] = np.clip(proposal, self.lb[group], self.ub[group])
        self.regroup = self._cost(self._record) >= previous
