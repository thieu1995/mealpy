"""Dynamic Smoothing Cross-Entropy Method."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalDSCEM(ContinuousSearch, Optimizer):
    """
    Dynamic Smoothing Cross-Entropy Method (DSCEM).

    Smooth the elite mean at a fixed rate and reduce the weight given to new standard
    deviations using a power schedule.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 50.
    sigma : float
        Initial step size in decision units. Default is 1.0.
    alpha : float
        Interpolation weight. Default is 0.8.
    beta : float
        Initial smoothing weight for deviations. Default is 0.7.
    power : int
        Decay exponent. Default is 5.

    References
    ----------
    Kroese et al. (2006). https://link.springer.com/article/10.1007/s11009-006-9753-0
    """

    OPT_INFO = OptInfo(name="Dynamic Smoothing Cross-Entropy Method", year=2006, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, sigma: float = 1.0, alpha: float = 0.8,
                 beta: float = 0.7, power: int = 5, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.alpha = self.validator.check_float("alpha", alpha, (0., 1.))
        self.beta = self.validator.check_float("beta", beta, (0., 1.))
        self.power = self.validator.check_int("power", power, [1, 100])
        self.set_parameters(["epoch", "pop_size", "sigma", "alpha", "beta", "power"])

    def before_main_loop(self):
        self.mean = self._positions().mean(axis=0)
        self.scale = np.full(self.dim, self.sigma)

    def _step(self, epoch):
        x = self.generator.normal(self.mean, self.scale, (self.pop_size, self.dim))
        self.pop = self._batch(x)
        count = max(2, self.pop_size // 5)
        elite = self._positions(self._rank(self.pop)[:count])
        self.mean += self.alpha * (elite.mean(axis=0) - self.mean)
        weight = self.beta * (1 - (1 - 1 / epoch) ** self.power)
        self.scale += weight * (elite.std(axis=0) - self.scale)
