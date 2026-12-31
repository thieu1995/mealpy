"""Random Projection Estimation of Distribution Algorithm."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalRPEDA(ContinuousSearch, Optimizer):
    """
    Random Projection Estimation of Distribution Algorithm (RPEDA).

    Average samples from projected Gaussian models, rescale their variance and preserve
    the elite.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 50.
    rank : int
        Projection dimension. Default is 3.
    projections : int
        Number of independent projections. Default is 10.

    References
    ----------
    Kabán et al. (2016). https://direct.mit.edu/evco/article-abstract/24/2/255/1016/Toward-Large-Scale-Continuous-EDA-A-Random-Matrix
    """

    OPT_INFO = OptInfo(name="Random Projection Estimation of Distribution Algorithm", year=2016, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, rank: int = 3, projections: int = 10, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.rank = self.validator.check_int("rank", rank, [1, 1000])
        self.projections = self.validator.check_int("projections", projections, [1, 10000])
        self.set_parameters(["epoch", "pop_size", "rank", "projections"])

    def _step(self, epoch):
        elite = self._positions(self._rank(self.pop)[:self.pop_size // 2])
        self.mean = elite.mean(axis=0)
        k = min(self.rank, self.dim)
        steps = np.zeros((self.pop_size - 1, self.dim))
        for _ in range(self.projections):
            matrix = self.generator.standard_normal((self.dim, k)) / np.sqrt(self.dim)
            projected = (elite - self.mean) @ matrix
            cov = np.atleast_2d(np.cov(projected.T))
            samples = self.generator.multivariate_normal(np.zeros(k), cov, len(steps))
            steps += samples @ matrix.T
        scale = np.sqrt(self.dim / (k * self.projections))
        self.pop = [self._record.copy()] + self._batch(self.mean + scale * steps)
