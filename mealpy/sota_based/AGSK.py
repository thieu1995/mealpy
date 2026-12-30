"""Adaptive gaining-sharing knowledge algorithm (AGSK)."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.cec2020 import CECSearch, draw_indices
from mealpy.utils.opt_info import OptInfo


class OriginalAGSK(CECSearch, Optimizer):
    """
    Adaptive Gaining-Sharing Knowledge (AGSK).

    Each individual keeps its knowledge rate throughout selection and population
    reduction. The four pairs of knowledge factors and sharing ratios compete on
    their accumulated fitness gains in each generation.

    Parameters
    ----------
    epoch : int
        Maximum number of generations.
    pop_size : int
        Initial population size. The default is 100. The nonlinear reduction
        schedule stops at 12 individuals or the initial size if smaller.

    References
    ----------
    Mohamed, A. W., Hadi, A. A., Mohamed, A. K. and Awad, N. H. (2020).
    Evaluating the performance of adaptive gaining-sharing knowledge based
    algorithm on CEC 2020 benchmark problems. IEEE CEC.
    https://doi.org/10.1109/CEC48606.2020.9185901
    """

    OPT_INFO = OptInfo(name="Adaptive Gaining-Sharing Knowledge", year=2020, difficulty="hard", kind="sota")

    def __init__(self, epoch: int = 1000, pop_size: int = 100, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.set_parameters(["epoch", "pop_size"])
        self.sort_flag = True

    def before_main_loop(self):
        self.probabilities = np.array([0.85, 0.05, 0.05, 0.05])
        self._shares = np.full(4, 0.25)
        for agent in self.pop:
            agent.knowledge_rate = self.generator.random() if self.generator.random() < 0.5 else self.generator.integers(1, 21)

    @staticmethod
    def _gain_shares(choices, improvements):
        gains = np.bincount(choices, weights=improvements, minlength=4)
        if not gains.sum():
            return np.full(4, 0.25)
        shares = gains / gains.sum()
        winner = shares.argmax()
        shares = np.maximum(shares, 0.05)
        shares[winner] -= shares.sum() - 1
        return shares

    @staticmethod
    def _junior_neighbors(size):
        # At either end of the sorted population use both adjacent ranks.
        ranks = np.arange(size)
        better, worse = ranks - 1, ranks + 1
        better[0], worse[0] = 1, 2
        better[-1], worse[-1] = size - 3, size - 2
        return better, worse

    def _proposals(self, progress, choices):
        rng = self.generator
        x = np.array([a.solution for a in self.pop])
        cost = np.array([self._cost(a) for a in self.pop])
        rates = np.array([a.knowledge_rate for a in self.pop])
        size, dim = x.shape
        factor = np.array([0.1, 1., 0.5, 1.])[choices, None]
        ratio = np.array([0.2, 0.1, 0.9, 0.9])[choices, None]

        better, worse = self._junior_neighbors(size)
        peer = draw_indices(rng, size, np.arange(size), better, worse)
        sign = np.where(cost[peer] < cost, 1., -1.)[:, None]
        junior = x[better] - x[worse] + sign * (x[peer] - x)

        top = max(1, int(0.05 * size + 0.5))
        bottom = min(size - 1, int(0.95 * size + 0.5))
        elite = rng.integers(top, size=size)
        middle = rng.integers(top, bottom, size=size)
        poor = rng.integers(bottom, size, size=size)
        sign = np.where(cost[middle] < cost, 1., -1.)[:, None]
        senior = x[elite] - x[poor] + sign * (x[middle] - x)

        junior_dims = np.ceil(dim * (1. - progress) ** rates)
        junior_mask = rng.random(x.shape) < junior_dims[:, None] / dim
        trial = x + factor * np.where(junior_mask, junior, senior)
        lb, ub = self.problem.lb, self.problem.ub
        trial = np.where(trial < lb, (lb + x) / 2, np.where(trial > ub, (ub + x) / 2, trial))
        return np.where(rng.random(x.shape) < ratio, trial, x)

    def evolve(self, epoch):
        if not self._allowance(1):
            return
        progress = self._progress(epoch - 1)
        if epoch > 1 and progress >= 0.1:
            self.probabilities = 0.95 * self.probabilities + 0.05 * self._shares
        choices = self.generator.choice(4, size=len(self.pop), p=self.probabilities)
        trials = self._evaluate(self._proposals(progress, choices))
        improvements = np.zeros(len(trials))
        for i, trial in enumerate(trials):
            parent = self.pop[i]
            if trial.is_better_than(parent, self.problem.minmax):
                improvements[i] = self._cost(parent) - self._cost(trial)
                trial.knowledge_rate = parent.knowledge_rate
                self.pop[i] = trial
        self._shares = self._gain_shares(choices[:len(trials)], improvements)
        # Apply the nonlinear reduction to the initial size to avoid cumulative rounding.
        t = self._progress(epoch)
        size = self.pop_size - max(0, self.pop_size - 12) * t ** (1 - t)
        self.pop = sorted(self.pop, key=self._cost)[:int(size + 0.5)]
