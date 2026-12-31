"""Cumulative Step-Size Adaptation Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._strategy import Strategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalCSAES(Strategy, Optimizer):
    """
    Cumulative Step-Size Adaptation Evolution Strategy (CSAES).

    Accumulate selected normal steps and control both marginal and overall scale using
    the path length.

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
    Ostermeier et al. (1994). http://link.springer.com/chapter/10.1007/3-540-58484-6_263
    """

    OPT_INFO = OptInfo(name="Cumulative Step-Size Adaptation Evolution Strategy", year=1994, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def _step(self, epoch):
        z = self._draw()
        count = self.pop_size // 4
        ids = self._select(self.mean + self.step * z, count)
        self.mean = self._positions()[ids].mean(axis=0)
        rate = np.sqrt(count / (self.dim + count))
        self.path = (1 - rate) * self.path + np.sqrt(rate * (2 - rate) * count) * z[ids].mean(axis=0)
        axis = (np.abs(self.path) * np.sqrt(np.pi / 2) - 1) / (3 * self.dim)
        self._adapt_step(axis + rate * (np.linalg.norm(self.path) / self.chi - 1) / (1 + np.sqrt(count / self.dim)))
