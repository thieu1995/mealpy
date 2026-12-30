"""Self-Adaptive Matrix Adaptation Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._strategy import MatrixStrategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalSAMAES(MatrixStrategy, Optimizer):
    """
    Self-Adaptive Matrix Adaptation Evolution Strategy (SAMAES).

    Combine scalar step-size inheritance with a transformation fitted to selected normal
    directions.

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
    Beyer (2020). https://dl.acm.org/doi/abs/10.1145/3377929.3389870
    """

    OPT_INFO = OptInfo(name="Self-Adaptive Matrix Adaptation Evolution Strategy", year=2020, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def _step(self, epoch):
        z = self._draw()
        steps = z @ self.factor.T
        scales = self.step * np.exp(self.generator.normal(size=self.pop_size) / np.sqrt(2 * self.dim))
        ids = self._select(self.mean + scales[:, None] * steps)
        self.mean = self._positions()[ids].mean(axis=0)
        self.step = np.clip(scales[ids].mean(), 1e-16, 1e12)
        rate = 1 / (2 + self.dim * (self.dim + 1) / self.mu)
        self.factor += rate * (steps[ids].T @ z[ids] / self.mu - self.factor)
