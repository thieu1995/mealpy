"""Model Reference Adaptive Search."""

import numpy as np
from scipy.stats import multivariate_normal
from scipy.special import softmax
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalMRAS(ContinuousSearch, Optimizer):
    """
    Model Reference Adaptive Search (MRAS).

    Fit a Gaussian to a moving elite level by importance weighting against a defensive
    mixture. Grow the batch if the previous level is missed.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 100.
    sigma : float
        Initial step size in decision units. Default is 1.0.
    rate : float
        Update rate. Default is 0.2.

    References
    ----------
    Hu et al. (2007). https://pubsonline.informs.org/doi/abs/10.1287/opre.1060.0367
    """

    OPT_INFO = OptInfo(name="Model Reference Adaptive Search", year=2007, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 100, sigma: float = 1.0, rate: float = 0.2, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.rate = self.validator.check_float("rate", rate, (0., 1.))
        self.set_parameters(["epoch", "pop_size", "sigma", "rate"])

    def before_main_loop(self):
        self.origin = self._positions().mean(axis=0)
        self.mean = self.origin.copy()
        self.initial_cov = np.eye(self.dim) * self.sigma ** 2
        self.cov = self.initial_cov.copy()
        self.threshold = np.inf
        self.quantile = 0.1
        self.batch_size = self.pop_size

    def _step(self, epoch):
        current = multivariate_normal(self.mean, self.cov, allow_singular=True)
        initial = multivariate_normal(self.origin, self.initial_cov)
        size = self.batch_size
        points = self.generator.multivariate_normal(self.mean, self.cov, size)
        mask = self.generator.random(size) < 0.01
        points[mask] = self.generator.normal(self.origin, self.sigma, (mask.sum(), self.dim))
        self.pop = self._rank(self._batch(points))
        costs = np.array([self._cost(a) for a in self.pop])
        count = max(2, int(np.ceil(self.quantile * size)))
        if costs[count - 1] > self.threshold + 5e-6:
            hits = np.count_nonzero(costs <= self.threshold + 5e-6)
            if hits < 2:
                self.batch_size = min(10000, int(np.ceil(size * 1.1)))
                return
            count = hits
            self.quantile = count / size
        self.threshold = costs[count - 1]
        elite = self._positions(self.pop[:count])
        log_pdf = np.logaddexp(np.log(0.99) + current.logpdf(elite), np.log(0.01) + initial.logpdf(elite))
        weights = softmax(-0.0001 * epoch * costs[:count] - log_pdf)
        center = weights @ elite
        centered = elite - center
        self.mean += self.rate * (center - self.mean)
        self.cov += self.rate * ((centered.T * weights) @ centered - self.cov)
        self.cov += np.eye(self.dim) * 1e-14
