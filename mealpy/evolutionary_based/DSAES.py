"""Derandomized Self-Adaptive Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._strategy import Strategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalDSAES(Strategy, Optimizer):
    """
    Derandomized Self-Adaptive Evolution Strategy (DSAES).

    Adapt axis lengths from the absolute components of the winning mutation and its
    global multiplier.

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
    Ostermeier et al. (1994). https://direct.mit.edu/evco/article-abstract/2/4/369/1407/A-Derandomized-Approach-to-Self-Adaptation-of
    """

    OPT_INFO = OptInfo(name="Derandomized Self-Adaptive Evolution Strategy", year=1994, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def _step(self, epoch):
        z = self._draw()
        log_scale = self.generator.normal(size=(self.pop_size, 1)) / 3
        winner = self._select(self.mean + self.step * np.exp(log_scale) * z, 1)[0]
        self.mean = self.pop[winner].solution.copy()
        self._adapt_step((np.abs(z[winner]) * np.sqrt(np.pi / 2) - 1) / self.dim + log_scale[winner, 0] / np.sqrt(self.dim))
