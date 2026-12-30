"""Separable CMA-ES."""

import numpy as np
from mealpy.evolutionary_based._strategy import Strategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalSEPCMAES(Strategy, Optimizer):
    """
    Separable CMA-ES (SEPCMAES).

    Use diagonal rank-one and rank-mu updates and a cumulative step-size path with linear
    storage.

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
    Ros et al. (2008). https://link.springer.com/chapter/10.1007/978-3-540-87700-4_30
    """

    OPT_INFO = OptInfo(name="Separable CMA-ES", year=2008, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def before_main_loop(self):
        super().before_main_loop()
        self.variance = np.ones(self.dim)

    def _step(self, epoch):
        d, eff = self.dim, self.eff
        z = self._draw()
        steps = z * np.sqrt(self.variance)
        ids = self._select(self.mean + self.step * steps)
        self.mean = self.weights @ self._positions()[ids]
        rate = (eff + 2) / (d + eff + 3)
        self._csa(self.weights @ z[ids], rate)
        active = np.linalg.norm(self.path) / np.sqrt(1 - (1 - rate) ** (2 * epoch)) < (1.4 + 2 / (d + 1)) * self.chi
        self.pc = self._cumulate(self.pc, active * (self.weights @ steps[ids]), 4 / (d + 4))
        c = 2 / (eff * (d + np.sqrt(2)) ** 2) + (1 - 1 / eff) * min(1., (2 * eff - 1) / ((d + 2) ** 2 + eff))
        c = min(1., c * (d + 2) / 3)
        estimate = self.pc ** 2 / eff + (1 - 1 / eff) * (self.weights @ steps[ids] ** 2)
        self.variance = np.maximum(1e-30, (1 - c) * self.variance + c * estimate)
