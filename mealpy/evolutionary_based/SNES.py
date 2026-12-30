"""Separable Natural Evolution Strategies."""

import numpy as np
from mealpy.evolutionary_based._natural import NaturalStrategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalSNES(NaturalStrategy, Optimizer):
    """
    Separable Natural Evolution Strategies (SNES).

    Learn independent log standard deviations with rank-shaped utilities in normalized
    coordinates.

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
    Schaul et al. (2011). https://doi.org/10.1145/2001576.2001692
    """

    OPT_INFO = OptInfo(name="Separable Natural Evolution Strategies", year=2011, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def before_main_loop(self):
        super().before_main_loop()
        self.scale = np.full(self.dim, self.sigma)

    def _step(self, epoch):
        z = self._draw()
        u = self._utilities(self.scale * z)
        self.mean = np.clip(self.mean + self.scale * (u @ z), self.lb, self.ub)
        rate = 0.2 * (3 + np.log(self.dim)) / np.sqrt(self.dim)
        self.scale = np.clip(self.scale * np.exp(0.5 * rate * (u @ (z ** 2 - 1))), 1e-16, 1e12)
