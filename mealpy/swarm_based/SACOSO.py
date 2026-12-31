"""Cooperative fitness-estimation and social-learning swarms."""

import numpy as np
from scipy.spatial.distance import cdist

from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.surrogate import SurrogateSearch


class _GaussianNetwork:
    """Fit Gaussian basis functions greedily at the largest residuals."""

    def __init__(self, sites, values, spread):
        self.width = max(spread, 1e-9)
        centers = []
        design = np.ones((len(sites), 1))
        error = values - values.mean()
        for _ in range(min(8, len(sites))):
            index = np.abs(error).argmax()
            if index in centers:
                break
            centers.append(index)
            design = np.column_stack((design, self._basis(sites, sites[[index]])))
            self.weights = np.linalg.lstsq(design, values, rcond=None)[0]
            error = values - design @ self.weights
            if np.mean(error ** 2) <= 0.1:
                break
        self.centers = sites[centers]

    def _basis(self, x, centers):
        return np.exp(-np.log(2) * cdist(x, centers, "sqeuclidean") / self.width ** 2)

    def predict(self, x):
        return self.weights[0] + self._basis(x, self.centers) @ self.weights[1:]


class OriginalSACOSO(SurrogateSearch, Optimizer):
    """
    Surrogate-Assisted Cooperative Swarm Optimization (Sun et al., 2017).

    The smaller swarm uses positional fitness estimation (FES) with two
    leaders. The larger social-learning swarm searches a Gaussian RBF
    network. Only measured fitness values enter the shared archive.
    Inputs and velocities are scaled to the unit search box.

    Parameters
    ----------
    epoch, pop_size : int
        Cooperative rounds and combined swarm size.
    n_fes : int or None
        FES particle count. Defaults to approximately 30 of every 230
        particles with at least two particles in each swarm.

    References
    ----------
    Sun, C. et al. (2017). Surrogate-assisted cooperative swarm optimization
    of high-dimensional expensive problems. IEEE Transactions on Evolutionary
    Computation, 21, 644–660. doi:10.1109/TEVC.2017.2675628
    """

    OPT_INFO = OptInfo(name="Surrogate-Assisted Cooperative Swarm Optimization", year=2017, difficulty="nightmare", kind="original")

    def __init__(self, epoch: int = 100, pop_size: int = 230, n_fes: int = None, **kwargs):
        if pop_size is None:
            pop_size = 230
        super().__init__(epoch, pop_size, **kwargs)
        if n_fes is None:
            n_fes = max(2, round(self.pop_size * 30 / 230))
        self.n_fes = self.validator.check_int("n_fes", n_fes, [2, self.pop_size - 2])
        self.set_parameters(["epoch", "pop_size", "n_fes"])

    def before_main_loop(self):
        x, y = self._data()
        n = self.n_fes
        self.fes, self.values = x[:n], y[:n]
        self.previous, self.previous_values = self.fes.copy(), self.values.copy()
        self.personal, self.personal_values = self.fes.copy(), self.values.copy()
        self.social, self.social_values = x[n:], y[n:]
        self.velocity = self.generator.uniform(-0.5, 0.5, self.fes.shape)
        self.delta = self.generator.uniform(-0.5, 0.5, self.social.shape)
        self.fes_best = self.fes[self.values.argmin()].copy(), self.values.min()
        self.social_best = self.social[self.social_values.argmin()].copy(), self.social_values.min()
        self.spread_sum = 0.

    def _estimate(self, moved, prediction, strengths):
        """Equate two inverse-distance averages at a virtual position, Eqs. 11–14."""
        values = prediction.copy()
        estimated = np.zeros(self.n_fes, dtype=bool)
        distances = cdist(moved, moved)
        distances[distances < 1e-12] = np.inf
        done = set()
        leaders = [self.fes_best[0], self.social_best[0]]
        scores = [self.fes_best[1], self.social_best[1]]
        for i in np.argsort(self.values):
            done.add(i)
            j = distances[i].argmin()
            if j in done or not np.isfinite(distances[i, j]):
                continue
            r1, r2, r3 = strengths[:, j]
            virtual = moved[i] + 0.7298 * self.previous[i] + (1 + 0.7298 - r1 - r2 - r3) * self.fes[j]
            virtual += r1 * self.personal[j] + r2 * leaders[0] + r3 * leaders[1]
            left = [moved[i], self.previous[i], self.fes[j], self.personal[j], *leaders]
            right = [moved[j], self.previous[j], self.fes[i], self.personal[i], *leaders]
            dist = np.linalg.norm(np.array(left + right) - virtual, axis=1)
            if dist.min() <= 1e-12:
                continue
            a, b = np.split(1 / dist, 2)
            known = [values[i], self.previous_values[i], self.values[j], self.personal_values[j], *scores]
            other = [self.previous_values[j], self.values[i], self.personal_values[i], *scores]
            inferred = ((a @ known) * b.sum() / a.sum() - b[1:] @ other) / b[0]
            values[j] = min(values[j], inferred) if estimated[j] else inferred
            estimated[j] = True
        return values, estimated

    def _move_fes(self, network, epoch):
        factors = np.array([2.05, 1.025, 1.025])[:, None, None]
        strengths = 0.7298 * factors * self.generator.random((3, *self.fes.shape))
        v = 0.7298 * self.velocity + strengths[0] * (self.personal - self.fes)
        v += strengths[1] * (self.fes_best[0] - self.fes) + strengths[2] * (self.social_best[0] - self.fes)
        self.velocity = np.clip(v, -1, 1)
        moved = np.clip(self.fes + self.velocity, 0., 1.)
        prediction = network.predict(moved)
        if epoch == 1:
            values, selected = prediction.copy(), np.ones(self.n_fes, dtype=bool)
        else:
            values, estimated = self._estimate(moved, prediction, strengths)
            selected = estimated & (np.maximum(values, prediction) < self.personal_values)
            if not selected.any():
                disagreement = np.abs(prediction - values)
                selected = disagreement > disagreement.mean()
            # Verify a potential global improvement even if it has only one estimate.
            if values.min() < self.fes_best[1]:
                selected[values.argmin()] = True
        for i in np.flatnonzero(selected):
            if not self._remaining():
                break
            agent = self._observe(moved[i])
            values[i] = self.sign * agent.target.fitness
            if values[i] < self.fes_best[1]:
                self.fes_best = moved[i].copy(), values[i]
        better = values < self.personal_values
        self.personal[better], self.personal_values[better] = moved[better], values[better]
        self.previous, self.previous_values = self.fes, self.values
        self.fes, self.values = moved, values

    def _move_social(self, network, x, y):
        n, d = self.social.shape
        sample = self.generator.choice(len(x), n, replace=False)
        pool = np.vstack((self.social, x[sample]))
        scores = np.r_[self.social_values, y[sample]]
        for i, point in enumerate(self.social):
            better = np.flatnonzero(scores < self.social_values[i])
            if len(better):
                exemplar = pool[self.generator.choice(better, d), np.arange(d)]
                self.delta[i] = self.generator.random(d) * self.delta[i] + self.generator.random(d) * (exemplar - point)
                self.social[i] = np.clip(point + self.delta[i], 0, 1)
        self.social_values = network.predict(self.social)
        i = self.social_values.argmin()
        agent = self._observe(self.social[i])
        self.social_values[i] = self.sign * agent.target.fitness
        if self.social_values[i] < self.social_best[1]:
            self.social_best = self.social[i].copy(), self.social_values[i]

    def evolve(self, epoch):
        if not self._remaining():
            return
        x, y = self._data()
        limit = 8 * self.problem.n_dims + 10
        selected = cdist(x, self.social).min(axis=1).argsort()[:limit]
        self.spread_sum += np.linalg.norm(np.ptp(x[selected], axis=0))
        network = _GaussianNetwork(x[selected], y[selected], self.spread_sum / epoch)
        self._move_fes(network, epoch)
        if self._remaining():
            self._move_social(network, x, y)
        self._refresh()
