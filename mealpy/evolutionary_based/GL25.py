"""Global and Local Real-Coded Genetic Algorithm."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalGL25(ContinuousSearch, Optimizer):
    """
    Global and Local Real-Coded Genetic Algorithm (GL25).

    Switch from global to local mating after one quarter of the run. Pair a rarely
    selected elite with a distant mate.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 400.
    alpha : float
        Interpolation weight. Default is 0.8.

    References
    ----------
    García-Martínez et al. (2008). https://www.sciencedirect.com/science/article/abs/pii/S0377221706006308
    """

    OPT_INFO = OptInfo(name="Global and Local Real-Coded Genetic Algorithm", year=2008, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 400, alpha: float = 0.8, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.alpha = self.validator.check_float("alpha", alpha, (0., 1.))
        self.set_parameters(["epoch", "pop_size", "alpha"])

    def _finalize_agent(self, agent):
        agent.uses = 0
        return super()._finalize_agent(agent)

    def _step(self, epoch):
        self.pop = self._rank(self.pop)
        local = self._progress(epoch - 1) >= 0.25
        if local:
            self.pop = self.pop[:min(self.pop_size, 100)]
        count = min(5, len(self.pop)) if local else min(200, self.pop_size // 2)
        mother = min(self.pop[:count], key=lambda a: a.uses)
        mother.uses += 1
        indices = self.generator.choice(len(self.pop), min(5, len(self.pop)), replace=False)
        x = mother.solution
        father = max((self.pop[i] for i in indices), key=lambda a: np.linalg.norm(a.solution - x))
        width = self.alpha * np.abs(father.solution - x)
        trial = self._one(self.generator.uniform(np.maximum(self.lb, x - width), np.minimum(self.ub, x + width)))
        self.pop[-1] = min(self.pop[-1], trial, key=self._cost)
