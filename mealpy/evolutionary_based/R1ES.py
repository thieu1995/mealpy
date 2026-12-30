"""Rank-One Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._limited import RankStrategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalR1ES(RankStrategy, Optimizer):
    """
    Rank-One Evolution Strategy (R1ES).

    Add a single evolution path to isotropic sampling and adapt the scale by weighted rank
    improvement.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 20.
    sigma : float
        Initial step size in decision units. Default is 1.0.

    References
    ----------
    Li and Zhang (2018). https://ieeexplore.ieee.org/abstract/document/8080257
    """

    OPT_INFO = OptInfo(name="Rank-One Evolution Strategy", year=2018, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def _step(self, epoch):
        steps = np.sqrt(1 - self.rate) * self._draw()
        steps += np.sqrt(self.rate) * self.generator.normal(size=(self.pop_size, 1)) * self.pc
        self._compare(self._move(steps, 2 / (self.dim + 7)), 0.3)
