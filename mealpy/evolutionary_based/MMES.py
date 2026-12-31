"""Mixture Model-based Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._limited import RankStrategy, remember
from scipy.special import ndtr
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalMMES(RankStrategy, Optimizer):
    """
    Mixture Model-based Evolution Strategy (MMES).

    Mirror Gaussian mixtures drawn from a geometric distribution of path ages and use paired
    success adaptation.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 20.
    sigma : float
        Initial step size in decision units. Default is 1.0.
    components : int
        Paths sampled per mixture. Default is 4.

    References
    ----------
    He et al. (2021). https://ieeexplore.ieee.org/abstract/document/9244595
    """

    OPT_INFO = OptInfo(name="Mixture Model-based Evolution Strategy", year=2021, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, components: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.components = self.validator.check_int("components", components, [1, 100])
        self.set_parameters(["epoch", "pop_size", "sigma", "components"])

    def before_main_loop(self):
        super().before_main_loop()
        self.depth = 2 * int(np.ceil(np.sqrt(self.dim)))
        self.paths = np.zeros((self.depth, self.dim))
        self.times = np.zeros(self.depth, dtype=int)

    def _step(self, epoch):
        half = (self.pop_size + 1) // 2
        prob = min(0.95, 3.8 / self.dim)
        gamma = 1 - (1 - prob) ** self.depth
        indices = -self.generator.geometric(prob, (half, self.components)) % self.depth
        mix = self.generator.standard_normal(indices.shape)
        steps = np.sqrt(1 - gamma) * self.generator.standard_normal((half, self.dim))
        steps += np.sqrt(gamma / self.components) * np.einsum("ij,ijk->ik", mix, self.paths[indices])
        rate = 0.4 / np.sqrt(self.dim)
        old, new = self._move(np.vstack([steps, -steps])[:self.pop_size], rate)
        remember(self.paths, self.times, self.pc, epoch, np.ceil(1 / rate))
        wins = self.weights @ (new[:self.mu] < old[:self.mu])
        self.success = self._cumulate(self.success, 2 * wins - 1, 0.3)
        self._adapt_step(ndtr(self.success) - 0.95)
