"""Fast Matrix Adaptation Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._strategy import MatrixStrategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalFMAES(MatrixStrategy, Optimizer):
    """
    Fast Matrix Adaptation Evolution Strategy (FMAES).

    Apply the MA-ES update directly as weighted outer products, avoiding a cubic matrix
    product.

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
    Beyer et al. (2020). https://dl.acm.org/doi/abs/10.1145/3377929.3389870
    """

    OPT_INFO = OptInfo(name="Fast Matrix Adaptation Evolution Strategy", year=2020, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def _step(self, epoch):
        z, steps = self._sample()
        self._csa(self.weights @ z, (self.eff + 2) / (self.eff + self.dim + 5))
        direction = self.factor @ self.path
        self.factor *= 1 - 0.5 * (self.c1 + self.cmu)
        self.factor += 0.5 * self.c1 * np.outer(direction, self.path)
        self.factor += 0.5 * self.cmu * (steps.T * self.weights) @ z
