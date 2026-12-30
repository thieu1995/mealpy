"""Efficient global optimization of expensive black-box functions."""

import numpy as np
from scipy.special import ndtr
from scipy.spatial.distance import cdist
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.real_operators import polynomial_mutation
from mealpy.utils.surrogate import Kriging, SurrogateSearch, offspring


def expected_improvement(best, mean, std):
    """Expected improvement for minimization, including deterministic predictions."""
    gain = best - mean
    z = np.divide(gain, std, out=np.zeros_like(gain, dtype=float), where=std > 0)
    ei = gain * ndtr(z) + std * np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
    return np.where(std > 0, np.maximum(ei, 0.), np.maximum(gain, 0.))


class OriginalEfficientGO(SurrogateSearch, Optimizer):
    """
    Efficient Global Optimization (Jones, Schonlau and Welch, 1998).

    Fit a Gaussian Kriging model to the full archive. Use a genetic search
    to maximize expected improvement, then measure one new point per epoch.

    Parameters
    ----------
    epoch : int
        Number of infill rounds.
    pop_size : int or None
        Size of the initial Latin hypercube. Defaults to 10 times n_dims.
    inner_evals : int
        Maximum number of acquisition predictions per round.

    References
    ----------
    Jones, D. R., Schonlau, M. and Welch, W. J. (1998). Efficient global
    optimization of expensive black-box functions. Journal of Global
    Optimization, 13, 455–492. doi:10.1023/A:1008306431147
    """

    initial_multiplier = 10
    OPT_INFO = OptInfo(name="Efficient Global Optimization", year=1998, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 100, pop_size: int = None, inner_evals: int = 10000, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        self.inner_evals = self.validator.check_int("inner_evals", inner_evals, [1, 1000000])
        self.set_parameters(["epoch", "pop_size", "inner_evals"])

    def initialize_variables(self):
        super().initialize_variables()
        self.theta = 10.

    def evolve(self, epoch):
        if not self._remaining():
            return
        x, y = self._data()
        model = Kriging(x, y, theta=self.theta)
        self.theta = model.theta
        order = np.argsort(y)[:11 * self.problem.n_dims - 1]
        parents, scores = x[order], y[order]
        best_value = -np.inf
        candidate = None
        remaining = self.inner_evals
        while remaining:
            batch = np.vstack((offspring(self.generator, parents, scores), polynomial_mutation(self.generator, parents)))[:remaining]
            remaining -= len(batch)
            ei = expected_improvement(y.min(), *model.predict(batch, return_std=True))
            distances = cdist(batch, x).min(axis=1)
            ei[distances < 1e-9] = -np.inf
            order = np.lexsort((-distances, -ei))[:len(parents)]
            if ei[order[0]] > best_value:
                best_value, candidate = ei[order[0]], batch[order[0]]
            parents, scores = batch[order], -ei[order]
        self._observe(self.generator.random(x.shape[1]) if candidate is None else candidate)
        self._refresh()
