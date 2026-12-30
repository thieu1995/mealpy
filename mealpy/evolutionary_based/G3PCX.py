"""Generalized Generation Gap with Parent-Centric Crossover."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalG3PCX(ContinuousSearch, Optimizer):
    """
    Generalized Generation Gap with Parent-Centric Crossover (G3PCX).

    Generate children near the elite using axial and orthogonal perturbations, then
    compete with two randomly chosen incumbents.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 50.
    sigma : float
        Initial step size in decision units. Default is 0.1.

    References
    ----------
    Deb et al. (2002). https://direct.mit.edu/evco/article-abstract/10/4/371/1136/A-Computationally-Efficient-Evolutionary-Algorithm
    """

    OPT_INFO = OptInfo(name="Generalized Generation Gap with Parent-Centric Crossover", year=2002, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, sigma: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def _step(self, epoch):
        ranked = self._rank(self.pop)
        best = ranked[0].solution
        other = self.generator.choice(np.arange(1, self.pop_size), 2, replace=False)
        delta = np.array([ranked[i].solution - best for i in other])
        axis = delta.sum(axis=0) / 3
        unit = axis / (np.linalg.norm(axis) or 1.)
        radius = np.linalg.norm(delta - np.outer(delta @ unit, unit), axis=1).mean()
        noise = self.generator.normal(0., self.sigma, (2, self.dim))
        orthogonal = noise - np.outer(noise @ unit, unit)
        axial = self.generator.normal(0., self.sigma, (2, 1)) * axis
        children = self._batch(best + axial + radius * orthogonal)
        i, j = self.generator.choice(self.pop_size, 2, replace=False)
        self.pop[i], self.pop[j] = self._rank(children + [self.pop[i], self.pop[j]])[:2]
