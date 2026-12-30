"""(1+1) Cholesky CMA-ES (2006)."""

import numpy as np
from mealpy.evolutionary_based._strategy import OnePlusOne
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalOPOC2006(OnePlusOne, Optimizer):
    """
    (1+1) Cholesky CMA-ES (2006) (OPOC2006).

    Adapt the covariance factor directly from a successful mutation below the success
    threshold.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    sigma : float
        Initial step size in decision units. Default is 1.0.

    References
    ----------
    Igel et al. (2006). https://dl.acm.org/doi/abs/10.1145/1143997.1144082
    """

    OPT_INFO = OptInfo(name="(1+1) Cholesky CMA-ES (2006)", year=2006, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "sigma"])

    def _positive(self, change, z, decay):
        if self.success < 0.44:
            root = np.sqrt(decay)
            scale = self.rate / (np.sqrt(decay + self.rate * (z @ z)) + root)
            self.factor = root * self.factor + scale * np.outer(change, z)
