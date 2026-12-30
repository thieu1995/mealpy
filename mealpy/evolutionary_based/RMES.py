"""Rank-M Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._limited import RankStrategy, remember
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalRMES(RankStrategy, Optimizer):
    """
    Rank-M Evolution Strategy (RMES).

    Combine several time-separated evolution paths with geometrically decreasing
    weights.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 20.
    sigma : float
        Initial step size in decision units. Default is 1.0.
    memory : int
        Number of evolution paths. Default is 2.

    References
    ----------
    Li and Zhang (2018). https://ieeexplore.ieee.org/abstract/document/8080257
    """

    OPT_INFO = OptInfo(name="Rank-M Evolution Strategy", year=2018, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, memory: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.memory = self.validator.check_int("memory", memory, [1, 500])
        self.set_parameters(["epoch", "pop_size", "sigma", "memory"])

    def before_main_loop(self):
        super().before_main_loop()
        self.paths = np.zeros((self.memory, self.dim))
        self.times = np.zeros(self.memory, dtype=int)

    def _step(self, epoch):
        a = np.sqrt(1 - self.rate)
        weights = a ** np.arange(self.memory - 1, -1, -1)
        noise = self.generator.standard_normal((self.pop_size, self.memory))
        steps = a ** self.memory * self._draw() + np.sqrt(self.rate) * (noise * weights) @ self.paths
        self._compare(self._move(steps, 2 / (self.dim + 7)), 0.3)
        remember(self.paths, self.times, self.pc, epoch, self.dim)
