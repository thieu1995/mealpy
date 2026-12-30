"""Differentiable Cross-Entropy Method."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalDCEM(ContinuousSearch, Optimizer):
    """
    Differentiable Cross-Entropy Method (DCEM).

    Use limited multi-label projection for soft elite selection. This NumPy forward pass
    does not propagate gradients through the optimizer.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 50.
    sigma : float
        Initial step size in decision units. Default is 1.0.
    temp : float
        Inverse temperature of the soft top-k projection. Default is 1.0.

    References
    ----------
    Amos et al. (2020). http://proceedings.mlr.press/v119/amos20a.html
    """

    OPT_INFO = OptInfo(name="Differentiable Cross-Entropy Method", year=2020, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, sigma: float = 1.0, temp: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.temp = self.validator.check_float("temp", temp, (0., 1e6))
        self.set_parameters(["epoch", "pop_size", "sigma", "temp"])

    def before_main_loop(self):
        self.mean = self._positions().mean(axis=0)
        self.scale = np.full(self.dim, self.sigma)

    def _step(self, epoch):
        x = self.generator.normal(self.mean, self.scale, (self.pop_size, self.dim))
        self.pop = self._batch(x)
        count = max(2, self.pop_size // 5)
        values = np.array([self._cost(a) for a in self.pop])
        scores = self.temp * (values.mean() - values) / (values.std() + 1e-6)
        shift = brentq(lambda t: expit(scores + t).sum() - count, -scores.max() - 50, 50 - scores.min())
        self.weights = expit(scores + shift) / count
        points = self._positions()
        self.mean = self.weights @ points
        self.scale = np.sqrt(self.weights @ (points - self.mean) ** 2)
