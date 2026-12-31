"""Cooperative Synapse Neuroevolution."""

import numpy as np
from mealpy.utils.continuous import ContinuousSearch
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalCOSYNE(ContinuousSearch, Optimizer):
    """
    Cooperative Synapse Neuroevolution (COSYNE).

    Combine tournament crossover and mutation with independent, rank-biased permutations of
    each coordinate.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 20.
    sigma : float
        Initial step size in decision units. Default is 1.0.
    tournament : int
        Tournament size. Default is 2.
    elite : float
        Fraction of elite parents retained. Default is 0.3.

    References
    ----------
    Gomez et al. (2008). https://jmlr.org/papers/v9/gomez08a.html
    """

    OPT_INFO = OptInfo(name="Cooperative Synapse Neuroevolution", year=2008, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, tournament: int = 2, elite: float = 0.3, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.tournament = self.validator.check_int("tournament", tournament, [1, 1000])
        self.elite = self.validator.check_float("elite", elite, (0., 1.))
        self.set_parameters(["epoch", "pop_size", "sigma", "tournament", "elite"])

    def _permute(self, population):
        shuffled = population.copy()
        probability = 1 - np.sqrt(1 - np.linspace(0., 1., self.pop_size))
        for j in range(self.dim):
            ids = np.flatnonzero(self.generator.random(self.pop_size) < probability)
            shuffled[ids, j] = population[self.generator.permutation(ids), j]
        return shuffled

    def _step(self, epoch):
        ranked = self._rank(self.pop)
        x = self._positions(ranked)
        pool = max(2, self.pop_size // 4)
        children = []
        for _ in range(pool):
            # The lowest rank wins each tournament.
            left, right = x[self.generator.integers(pool, size=(2, self.tournament)).min(axis=1)]
            cut = self.generator.integers(self.dim)
            children.extend([np.r_[left[:cut], right[cut:]], np.r_[right[:cut], left[cut:]]])
        mutated = np.asarray(children) + self.generator.normal(0, self.sigma, (len(children), self.dim))
        trials = self._batch(np.vstack([mutated, self._permute(x)]))
        elite = ranked[:max(1, int(self.elite * self.pop_size))]
        self.pop = self._rank(elite + trials)[:self.pop_size]
