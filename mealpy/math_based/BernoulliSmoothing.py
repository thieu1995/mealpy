"""Bernoulli Smoothing."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalBernoulliSmoothing(ContinuousSearch, Optimizer):
    """
    Bernoulli Smoothing (BES).

    Estimate a gradient from one-sided directional differences and take a stochastic
    descent step.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    samples : int
        Number of random directions. Default is 20.
    sigma : float
        Initial step size in decision units. Default is 0.1.
    rate : float
        Update rate. Default is 0.01.

    References
    ----------
    Gao et al. (2022). https://proceedings.mlr.press/v162/gao22f.html
    """

    OPT_INFO = OptInfo(name="Bernoulli Smoothing", year=2022, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, samples: int = 20, sigma: float = 0.1, rate: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.samples = self.validator.check_int("samples", samples, [1, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.rate = self.validator.check_float("rate", rate, (0., 1.))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "samples", "sigma", "rate"])

    def _step(self, epoch):
        base = self.pop[0]
        directions = self.generator.choice([-1., 1.], size=(self.samples, self.dim))
        probes = self._batch(base.solution + self.sigma * directions)
        diff = np.array([self._cost(a) - self._cost(base) for a in probes])
        gradient = diff @ directions / (self.samples * self.sigma)
        self.pop[0] = self._one(base.solution - self.rate * gradient)
