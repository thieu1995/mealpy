"""Differential evolution screened in a Sammon embedding."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.real_operators import polynomial_mutation
from mealpy.utils.surrogate import Kriging, SurrogateSearch


def sammon(points, dimensions):
    """Minimize distance-weighted stress on unique sites, initialized by PCA."""
    unique, inverse = np.unique(points, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    x = unique - unique.mean(axis=0)
    if len(x) < 2 or x.shape[1] <= dimensions:
        return x[inverse]
    u, singular, _ = np.linalg.svd(x, full_matrices=False)
    start = u[:, :dimensions] * singular[:dimensions]
    original = cdist(x, x)
    scale = original.sum()

    def stress(flat):
        z = flat.reshape(start.shape)
        dist = cdist(z, z)
        diff = dist - original
        weighted = diff / np.maximum(original, 1e-12)
        slope = weighted / np.maximum(dist, 1e-12)
        grad = 4 * (slope.sum(axis=1)[:, None] * z - slope @ z) / scale
        return np.sum(diff * weighted) / scale, grad.ravel()

    result = minimize(stress, start.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 500})
    return result.x.reshape(start.shape)[inverse]


class OriginalSADESammon(SurrogateSearch, Optimizer):
    """
    Sammon mapping assisted Differential Evolution (Chen et al., 2020).

    Embed the recent training window and DE trials jointly. Kriging in
    that embedding ranks trials by a lower confidence bound. Exactly one
    trial receives a real evaluation per epoch.

    Parameters
    ----------
    epoch, pop_size : int
        Rounds and initial design size. The default window is twice n_dims,
        with a minimum of four samples.
    wf, cr : float
        DE weight and crossover probability.
    reduced_dim, n_trials : int
        Embedding dimension and maximum number of screened candidates.
    exploration : float
        Multiplier of predictive standard deviation.

    References
    ----------
    Chen, G. et al. (2020). Surrogate-assisted evolutionary algorithm with
    dimensionality reduction method for water flooding production optimization.
    Journal of Petroleum Science and Engineering, 185, 106633.
    """

    OPT_INFO = OptInfo(name="Sammon Mapping Assisted Differential Evolution", year=2020, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 100, pop_size: int = None, wf: float = 0.5, cr: float = 0.5, reduced_dim: int = 4,
                 exploration: float = 2., n_trials: int = 50, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        self.wf = self.validator.check_float("wf", wf, (0, 3))
        self.cr = self.validator.check_float("cr", cr, [0, 1])
        self.reduced_dim = self.validator.check_int("reduced_dim", reduced_dim, [1, 10000])
        self.exploration = self.validator.check_float("exploration", exploration, [0, 10000])
        self.n_trials = self.validator.check_int("n_trials", n_trials, [2, 10000])
        self.set_parameters(["epoch", "pop_size", "wf", "cr", "reduced_dim", "exploration", "n_trials"])

    def evolve(self, epoch):
        if not self._remaining():
            return
        x, y = self._data()
        count = min(self.n_trials, len(x))
        donors = self.generator.choice(len(x), count, replace=False)
        second = np.roll(donors, self.generator.integers(1, count))
        mask = self.generator.random((count, x.shape[1])) < self.cr
        trials = x[y.argmin()] + self.wf * mask * (x[donors] - x[second])
        trials = polynomial_mutation(self.generator, np.clip(trials, 0, 1))
        repeated = cdist(trials, x).min(axis=1) < 1e-9
        trials[repeated] = self.generator.random((repeated.sum(), x.shape[1]))
        n = self.pop_size
        embedded = sammon(np.vstack((x[-n:], trials)), self.reduced_dim)
        model = Kriging(embedded[:n], y[-n:], theta=0.002, optimize=False)
        mean, std = model.predict(embedded[n:], return_std=True)
        self._observe(trials[np.argmin(mean - self.exploration * std)])
        self._refresh()
