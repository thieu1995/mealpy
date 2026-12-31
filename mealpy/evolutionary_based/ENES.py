"""Exact Natural Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._natural import ScoreStrategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalENES(ScoreStrategy, Optimizer):
    """
    Exact Natural Evolution Strategy (ENES).

    Apply the exact inverse Fisher matrix in triangular blocks, each with its own
    variance-reducing baseline.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 100.
    sigma : float
        Initial step size in decision units. Default is 1.0.
    learning_rate : float
        Mean and factor learning rate. Default is 1.0.

    References
    ----------
    Sun et al. (2009). https://doi.org/10.1145/1553374.1553522
    """

    OPT_INFO = OptInfo(name="Exact Natural Evolution Strategy", year=2009, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 100, sigma: float = 1.0, learning_rate: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.learning_rate = self.validator.check_float("learning_rate", learning_rate, (0., 2.))
        self.set_parameters(["epoch", "pop_size", "sigma", "learning_rate"])

    @staticmethod
    def _reduce(block, weights):
        norm = np.sum(block ** 2, axis=1)
        baseline = (weights @ norm) / max(norm.sum(), 1e-30)
        return (weights - baseline) @ block / len(weights)

    def _gradient(self, z, weights):
        mean = self._reduce(z @ self.factor.T, weights)
        update = np.zeros_like(self.factor)
        for j in range(self.dim):
            # In whitened coordinates the first element of each block has Fisher information two.
            block = z[:, j:] * z[:, j, None]
            block[:, 0] = (block[:, 0] - 1) / 2
            natural = block @ self.factor[j:, j:].T
            update[j:, j] = self._reduce(natural, weights)
        return np.r_[mean, update[self.indices]]
