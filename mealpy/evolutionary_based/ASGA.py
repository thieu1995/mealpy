"""Active Subspace Genetic Algorithm."""

import numpy as np
from scipy.spatial import cKDTree
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalASGA(ContinuousSearch, Optimizer):
    """
    Active Subspace Genetic Algorithm (ASGA).

    Estimate an active subspace by local linear regressions. Recombine projected elites
    and lift offspring using sampled inactive coordinates.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 40.
    rank : int
        Number of active coordinates. Default is 1.

    References
    ----------
    Demo et al. (2021). https://epubs.siam.org/doi/10.1137/20M1345219
    """

    OPT_INFO = OptInfo(name="Active Subspace Genetic Algorithm", year=2021, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 40, rank: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.rank = self.validator.check_int("rank", rank, [1, 1000])
        self.set_parameters(["epoch", "pop_size", "rank"])

    def before_main_loop(self):
        self.archive = list(self.pop)

    def _step(self, epoch):
        x = self._positions(self.archive)
        cost = np.array([self._cost(a) for a in self.archive])
        tree = cKDTree(x)
        count = min(len(x), max(self.dim + 2, 2 * self.dim))
        anchors = self.generator.choice(len(x), min(len(x), self.pop_size), replace=False)
        gradients = []
        for i in anchors:
            neighbors = tree.query(x[i], k=count)[1]
            gradients.append(np.linalg.lstsq(x[neighbors] - x[i], cost[neighbors] - cost[i], rcond=None)[0])
        _, _, basis = np.linalg.svd(gradients, full_matrices=False)
        self.active = basis[:self.rank].T
        half = (self.pop_size + 1) // 2
        elite = self._positions(self._rank(self.pop)[:half]) @ self.active
        a, b = elite[self.generator.integers(half, size=(2, half))]
        weight = self.generator.uniform(-1., 2., elite.shape)
        reduced = np.where(self.generator.random(elite.shape) < 0.5, a + weight * (b - a), elite)
        reduced *= 1 + (self.generator.random(elite.shape) < 0.5) * self.generator.normal(0., 0.1, elite.shape)
        anchors = self.generator.uniform(self.lb, self.ub, (self.pop_size, self.dim))
        targets = np.repeat(reduced, 2, axis=0)[:self.pop_size]
        self.pop = self._batch(anchors + (targets - anchors @ self.active) @ self.active.T)
        self.archive.extend(self.pop)
