"""Rank-One Natural Evolution Strategies."""

import numpy as np
from mealpy.evolutionary_based._natural import NaturalStrategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalR1NES(NaturalStrategy, Optimizer):
    """
    Rank-One Natural Evolution Strategies (R1NES).

    Learn a global scale and one principal direction, limiting the relative length of each
    direction update.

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
    Sun et al. (2011). https://arxiv.org/abs/1106.1998
    """

    OPT_INFO = OptInfo(name="Rank-One Natural Evolution Strategies", year=2011, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def before_main_loop(self):
        super().before_main_loop()
        self.vector = self.generator.standard_normal(self.dim)
        self.vector /= np.linalg.norm(self.vector)

    def _step(self, epoch):
        z = self._draw()
        if self.dim > 1:
            z += self.generator.standard_normal((self.pop_size, 1)) * self.vector
        u = self._utilities(self.step * z, centered=False)
        self.mean = np.clip(self.mean + self.step * (u @ z), self.lb, self.ub)
        squared = np.sum(z ** 2, axis=1)
        if self.dim == 1:
            self._adapt_step(0.05 * (u @ squared - 1))
            return
        radius = np.linalg.norm(self.vector)
        v = self.vector / radius
        projection = z @ v
        transverse = squared - projection ** 2
        self._adapt_step(0.05 * (u @ transverse / (self.dim - 1) - 1))
        k = ((radius ** 2 - self.dim + 2) * projection ** 2 - (radius ** 2 + 1) * squared) / (2 * radius * (self.dim - 1))
        change = (u @ k) * v + (u * projection) @ z / radius
        radial = (change @ v) / radius
        rate = min(0.1, 2 * radius / max(np.linalg.norm(change), 1e-30))
        if radial > 0:
            self.vector += rate * change
        else:
            v += rate * (change / radius - radial * v)
            self.vector = max(1e-12, radius * np.exp(rate * radial)) * v / np.linalg.norm(v)
