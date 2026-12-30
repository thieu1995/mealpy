"""Exponential Natural Evolution Strategies."""

import numpy as np
from mealpy.evolutionary_based._natural import NaturalStrategy
from scipy.linalg import expm
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalXNES(NaturalStrategy, Optimizer):
    """
    Exponential Natural Evolution Strategies (XNES).

    Exponentiate the symmetric natural gradient to update the full Gaussian
    transformation.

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
    Glasmachers et al. (2010). https://doi.org/10.1145/1830483.1830557
    """

    OPT_INFO = OptInfo(name="Exponential Natural Evolution Strategies", year=2010, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def before_main_loop(self):
        super().before_main_loop()
        self.factor = np.eye(self.dim) * self.sigma

    def _step(self, epoch):
        z = self._draw()
        steps = z @ self.factor.T
        u = self._utilities(steps)
        self.mean = np.clip(self.mean + u @ steps, self.lb, self.ub)
        # Scale and shape have the same learning rate, so their generators add.
        rate = 0.6 * (3 + np.log(self.dim)) / self.dim ** 1.5
        gradient = (z.T * u) @ z - u.sum() * np.eye(self.dim)
        self.factor = self.factor @ expm(0.5 * rate * gradient)
