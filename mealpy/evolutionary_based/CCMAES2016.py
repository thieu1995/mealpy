"""Cholesky CMA-ES (2016)."""

import numpy as np
from mealpy.evolutionary_based._strategy import MatrixStrategy, chol_update
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalCCMAES2016(MatrixStrategy, Optimizer):
    """
    Cholesky CMA-ES (2016) (CCMAES2016).

    Accumulate path and selected-step rank-one modifications of a triangular Cholesky
    factor.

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
    Krause et al. (2016). https://proceedings.neurips.cc/paper/2016/hash/289dff07669d7a23de0ef88d2f7129e7-Abstract.html
    """

    OPT_INFO = OptInfo(name="Cholesky CMA-ES (2016)", year=2016, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def _step(self, epoch):
        z, steps = self._sample()
        d, eff = self.dim, self.eff
        self.pc = self._cumulate(self.pc, self.weights @ steps, (4 + eff / d) / (d + 4 + 2 * eff / d))
        self._csa(self.weights @ z, eff / (d + eff), 1 + np.sqrt(eff / d))
        denominator = max(d ** 2 + eff, 2.1 + eff)
        self.factor *= np.sqrt(1 - (2 + eff) / denominator)
        chol_update(self.factor, np.sqrt(2 / denominator) * self.pc)
        for w, step in zip(self.weights, steps):
            chol_update(self.factor, np.sqrt(eff * w / denominator) * step)
