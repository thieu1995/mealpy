"""Lévy Evolutionary Programming."""

import numpy as np
from scipy.stats import levy_stable
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalLEP(ContinuousSearch, Optimizer):
    """
    Lévy Evolutionary Programming (LEP).

    Adapt coordinate scales by log-normal mutation, sample skewed stable steps and hold
    stochastic tournaments over parents and offspring.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 50.
    sigma : float
        Initial step size in decision units. Default is 0.2.
    bouts : int
        Opponents per contestant, capped by the pool size. Default is 10.

    References
    ----------
    Lee et al. (2004). https://ieeexplore.ieee.org/document/1266370
    """

    OPT_INFO = OptInfo(name="Lévy Evolutionary Programming", year=2004, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, sigma: float = 0.2, bouts: int = 10, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.bouts = self.validator.check_int("bouts", bouts, [1, 10000])
        self.set_parameters(["epoch", "pop_size", "sigma", "bouts"])

    def before_main_loop(self):
        for a in self.pop:
            a.scale = np.full(self.dim, self.sigma)

    def _step(self, epoch):
        shape = self.pop_size, self.dim
        global_noise = self.generator.normal(size=(self.pop_size, 1)) / np.sqrt(2 * self.dim)
        local = self.generator.normal(size=shape) / np.sqrt(2 * np.sqrt(self.dim))
        scales = np.array([a.scale for a in self.pop]) * np.exp(global_noise + local)
        steps = levy_stable.rvs(1.8, 1., size=shape, random_state=self.generator)
        children = self._batch(self._positions() + scales * steps)
        for a, scale in zip(children, scales):
            a.scale = scale
        pool = children + self.pop
        cost = np.array([self._cost(a) for a in pool])
        for i, a in enumerate(pool):
            ids = self.sample_indexes_exclude_one(self.generator, len(pool), i, min(self.bouts, len(pool) - 1))
            a.wins = np.count_nonzero(cost[i] < cost[ids])
        self.pop = sorted(pool, key=lambda a: -a.wins)[:self.pop_size]
