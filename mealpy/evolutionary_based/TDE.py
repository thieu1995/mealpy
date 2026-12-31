"""Trigonometric Differential Evolution."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalTDE(ContinuousSearch, Optimizer):
    """
    Trigonometric Differential Evolution (TDE).

    Interleave conventional differential mutation with a fitness-weighted displacement
    around a three-parent centroid.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 30.
    f : float
        Differential weight. Default is 0.99.
    tm : float
        Trigonometric mutation probability. Default is 0.05.
    cr : float
        Crossover probability. Default is 0.85.

    References
    ----------
    Fan et al. (2003). https://link.springer.com/article/10.1023/A:1024653025686
    """

    OPT_INFO = OptInfo(name="Trigonometric Differential Evolution", year=2003, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 30, f: float = 0.99, tm: float = 0.05, cr: float = 0.85, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.f = self.validator.check_float("f", f, (0., 2.))
        self.tm = self.validator.check_float("tm", tm, [0., 1.])
        self.cr = self.validator.check_float("cr", cr, [0., 1.])
        self.set_parameters(["epoch", "pop_size", "f", "tm", "cr"])

    def _step(self, epoch):
        x = self._positions()
        costs = np.abs([self._cost(a) for a in self.pop])
        rows = []
        for i, parent in enumerate(x):
            ids = self.sample_indexes_exclude_one(self.generator, len(x), i, 3)
            a, b, c = x[ids]
            if self.generator.random() < self.tm:
                weight = costs[ids]
                u, v, w = weight / (weight.sum() or 1.)
                mutant = (a + b + c) / 3 + (v - u) * (a - b) + (w - v) * (b - c) + (u - w) * (c - a)
            else:
                mutant = a + self.f * (b - c)
            mask = self.generator.random(self.dim) < self.cr
            mask[self.generator.integers(self.dim)] = True
            rows.append(np.where(mask, mutant, parent))
        self.pop = [min(b, a, key=self._cost) for a, b in zip(self.pop, self._batch(rows))]
