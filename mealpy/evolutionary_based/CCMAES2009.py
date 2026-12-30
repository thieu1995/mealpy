"""Cholesky CMA-ES (2009)."""

import numpy as np
from mealpy.evolutionary_based._strategy import MatrixStrategy, rank_update
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalCCMAES2009(MatrixStrategy, Optimizer):
    """
    Cholesky CMA-ES (2009) (CCMAES2009).

    Maintain an invertible covariance factor and its inverse using a rank-one evolution
    path update.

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
    Suttorp et al. (2009). https://link.springer.com/article/10.1007/s10994-009-5102-1
    """

    OPT_INFO = OptInfo(name="Cholesky CMA-ES (2009)", year=2009, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def before_main_loop(self):
        super().before_main_loop()
        self.inverse = np.eye(self.dim)

    def _step(self, epoch):
        z, steps = self._sample()
        self.pc = self._cumulate(self.pc, self.weights @ steps, 4 / (self.dim + 4))
        c = 2 / (self.dim + np.sqrt(2)) ** 2
        self.factor, self.inverse = rank_update(self.factor, self.inverse, self.pc, 1 - c, c)
        self._csa(self.weights @ z, 1 / (1 + np.sqrt(self.dim / self.eff)))
