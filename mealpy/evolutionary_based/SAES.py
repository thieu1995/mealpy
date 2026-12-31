"""Self-Adaptive Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._strategy import Strategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalSAES(Strategy, Optimizer):
    """
    Self-Adaptive Evolution Strategy (SAES).

    Recombine log-normally mutated scalar step sizes of selected
    offspring.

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
    Beyer and Schwefel (2002). https://doi.org/10.1023/A:1015059928466
    """

    OPT_INFO = OptInfo(name="Self-Adaptive Evolution Strategy", year=2002, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def _step(self, epoch):
        scales = self.step * np.exp(self.generator.normal(size=self.pop_size) / np.sqrt(2 * self.dim))
        ids = self._select(self.mean + scales[:, None] * self._draw())
        self.mean = self._positions()[ids].mean(axis=0)
        self.step = np.clip(scales[ids].mean(), 1e-16, 1e12)
