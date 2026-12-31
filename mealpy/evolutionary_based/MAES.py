"""Matrix Adaptation Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._strategy import MatrixStrategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalMAES(MatrixStrategy, Optimizer):
    """
    Matrix Adaptation Evolution Strategy (MAES).

    Learn a linear transformation by right multiplication with a path and weighted
    second-moment correction.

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
    Beyer and Sendhoff (2017). https://ieeexplore.ieee.org/document/7875115
    """

    OPT_INFO = OptInfo(name="Matrix Adaptation Evolution Strategy", year=2017, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def _step(self, epoch):
        z, _ = self._sample()
        self._csa(self.weights @ z, (self.eff + 2) / (self.eff + self.dim + 5))
        identity = np.eye(self.dim)
        correction = self.c1 * (np.outer(self.path, self.path) - identity)
        correction += self.cmu * ((z.T * self.weights) @ z - identity)
        self.factor += 0.5 * self.factor @ correction
