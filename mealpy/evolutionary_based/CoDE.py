"""Composite Differential Evolution."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalCoDE(ContinuousSearch, Optimizer):
    """
    Composite Differential Evolution (CODE).

    Compete rand/1/bin, rand/2/bin and current-to-rand/1 trials for each parent. At least
    six parents are required.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 30.

    References
    ----------
    Wang et al. (2011). https://doi.org/10.1109/TEVC.2010.2087271
    """

    OPT_INFO = OptInfo(name="Composite Differential Evolution", year=2011, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 30, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [6, 10000])
        self.set_parameters(["epoch", "pop_size"])

    def _step(self, epoch):
        x = self._positions()
        pool = np.array([[1., 0.1], [1., 0.9], [0.8, 0.2]])
        rows = []
        for i, parent in enumerate(x):
            f, cr = pool[self.generator.integers(3, size=3)].T
            a, b, c = x[self.sample_indexes_exclude_one(self.generator, len(x), i, 3)]
            first = a + f[0] * (b - c)
            a, b, c, d, e = x[self.sample_indexes_exclude_one(self.generator, len(x), i, 5)]
            second = a + self.generator.random() * (b - c) + f[1] * (d - e)
            for vector, rate in zip((first, second), cr):
                mask = self.generator.random(self.dim) < rate
                mask[self.generator.integers(self.dim)] = True
                rows.append(np.where(mask, vector, parent))
            a, b, c = x[self.sample_indexes_exclude_one(self.generator, len(x), i, 3)]
            rows.append(parent + self.generator.random() * (a - parent) + f[2] * (b - c))
        trials = self._batch(rows)
        self.pop = [min([a] + trials[3 * i:3 * i + 3], key=self._cost) for i, a in enumerate(self.pop)]
