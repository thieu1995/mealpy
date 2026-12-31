"""Fast Covariance Matrix Adaptation Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._limited import RankStrategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalFCMAES(RankStrategy, Optimizer):
    """
    Fast Covariance Matrix Adaptation Evolution Strategy (FCMAES).

    Assign each offspring a historical path alongside the current path, refreshing the
    archive periodically.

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
    Li et al. (2020). https://ieeexplore.ieee.org/abstract/document/8533604
    """

    OPT_INFO = OptInfo(name="Fast Covariance Matrix Adaptation Evolution Strategy", year=2020, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def before_main_loop(self):
        super().before_main_loop()
        self.paths = np.zeros((self.pop_size, self.dim))

    def _step(self, epoch):
        steps = self._draw()
        if epoch > self.pop_size:
            a, b = self.generator.standard_normal((2, self.pop_size, 1))
            steps *= 1 - self.rate
            steps += np.sqrt(self.rate * (1 - self.rate)) * a * self.paths + np.sqrt(self.rate) * b * self.pc
        scores = self._move(steps, 2 / (self.dim + 5))
        if (epoch - 1) % self.dim == 0:
            self.paths[:-1] = self.paths[1:]
            self.paths[-1] = self.pc
        if epoch > 1:
            self._compare(scores, 0.27)
