"""Schwefel Self-Adaptive Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._strategy import Strategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalSSAES(Strategy, Optimizer):
    """
    Schwefel Self-Adaptive Evolution Strategy (SSAES).

    Recombine the best quarter with shared and coordinate-specific log-normal
    mutations.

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
    Schwefel (1988). https://link.springer.com/chapter/10.1007/978-3-642-73953-8_8
    """

    OPT_INFO = OptInfo(name="Schwefel Self-Adaptive Evolution Strategy", year=1988, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def _step(self, epoch):
        common = self.generator.standard_normal((self.pop_size, 1)) / np.sqrt(self.dim)
        scales = self.step * np.exp(common + self._draw() / self.dim ** 0.25)
        ids = self._select(self.mean + scales * self._draw(), self.pop_size // 4)
        self.mean = self._positions()[ids].mean(axis=0)
        self.step = np.clip(scales[ids].mean(axis=0), 1e-16, 1e12)
