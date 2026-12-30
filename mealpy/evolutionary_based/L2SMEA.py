"""Linear subspace surrogate search for expensive single-objective problems."""

from itertools import combinations
from math import comb
import numpy as np

from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.surrogate import Kriging, SurrogateSearch, latin_hypercube, offspring


def _dominance(values):
    """Entry (i, j) indicates strict Pareto dominance of row j by row i."""
    delta = values[:, None, :] - values[None, :, :]
    return (delta <= 0).all(axis=2) & (delta < 0).any(axis=2)


def _directions(m, target):
    if m == 1:
        return np.ones((1, 1))
    divisions = 1
    while comb(divisions + m, m - 1) <= target:
        divisions += 1
    cuts = list(combinations(range(1, divisions + m), m - 1))
    lattice = np.diff(cuts, axis=1, prepend=0, append=divisions + m) - 1.
    return lattice / np.linalg.norm(lattice, axis=1, keepdims=True)


def _select(generator, values, size, directions, ideal):
    """NSGA-III environmental selection on the internal surrogate objectives."""
    dominates = _dominance(values)
    count = dominates.sum(axis=0)
    chosen = []
    while len(chosen) < size:
        front = np.flatnonzero(count == 0)
        if len(chosen) + len(front) > size:
            break
        chosen.extend(front)
        count[front] = -1
        count -= dominates[front].sum(axis=0)
    if len(chosen) == size:
        return chosen

    # Normalize by the extreme points before associating with reference rays.
    shifted = values - ideal
    weights = np.eye(values.shape[1]) + 1e-6
    extreme = [np.max(shifted / w, axis=1).argmin() for w in weights]
    normalized = shifted / np.maximum(shifted[extreme].max(axis=0), 1e-12)
    distance = np.sum(normalized ** 2, axis=1)[:, None] - (normalized @ directions.T) ** 2
    niche = distance.argmin(axis=1)
    load = np.bincount(niche[chosen], minlength=len(directions))
    while len(chosen) < size:
        available = np.unique(niche[front])
        ray = generator.choice(available[load[available] == load[available].min()])
        members = front[niche[front] == ray]
        pick = generator.choice(members) if load[ray] else members[distance[members, ray].argmin()]
        chosen.append(pick)
        load[ray] += 1
        front = front[front != pick]
    return chosen


class _Line:
    """A bounded one-dimensional subproblem in the normalized search box."""

    def __init__(self, start, end, x, y):
        self.start = start
        delta = end - start
        if np.linalg.norm(delta) < 1e-12:
            delta[0] = 1.
        self.direction = delta / np.linalg.norm(delta)
        active = self.direction != 0
        t0 = -start[active] / self.direction[active]
        t1 = (1 - start[active]) / self.direction[active]
        self.low = np.minimum(t0, t1).max()
        self.width = np.maximum(t0, t1).min() - self.low
        projection = (x - start) @ self.direction
        error = x - start - np.outer(projection, self.direction)
        nearest = np.linalg.norm(error, axis=1).argsort()[:10]
        self.samples = (projection[nearest] - self.low) / self.width
        self.model = Kriging(self.samples[:, None], y[nearest], linear=False)

    def point(self, coordinate):
        return np.clip(self.start + (self.low + coordinate * self.width) * self.direction, 0., 1.)

    def candidates(self, coordinates, scores, threshold):
        distance = np.abs(coordinates[:, None] - self.samples).min(axis=1)
        keep = np.flatnonzero(distance >= threshold)
        while len(keep) > 2:
            separation = np.abs(coordinates[keep, None] - coordinates[keep])
            np.fill_diagonal(separation, np.inf)
            nearest = np.sort(separation, axis=1)[:, :2]
            diversity = nearest @ [1., 0.1]
            dominated = _dominance(np.column_stack((-diversity, scores[keep]))).any(axis=0)
            if not dominated.any():
                break
            worst = np.flatnonzero(dominated)[scores[keep[dominated]].argmax()]
            keep = np.delete(keep, worst)
        return [(scores[i], self.point(coordinates[i])) for i in keep]


class OriginalL2SMEA(SurrogateSearch, Optimizer):
    """
    Linear Subspace Surrogate Modeling assisted Evolutionary Algorithm.

    Sample pairs of reference points from an adapting Gaussian distribution.
    Each line receives an independent Kriging model. NSGA-III searches the
    vector of line coordinates before a diversity filter chooses real probes.

    Parameters
    ----------
    epoch, pop_size : int
        Number of model updates and initial design size (default twice the
        dimension, minimum four).
    n_lines : int
        Number of linear subspaces per round.
    inner_epoch : int
        Number of internal NSGA-III generations with 40 individuals.

    References
    ----------
    Si, L. et al. (2025). Linear subspace surrogate modeling for large-scale
    expensive single/multiobjective optimization. IEEE Transactions on
    Evolutionary Computation, 29, 697–710. doi:10.1109/TEVC.2023.3319640
    """

    OPT_INFO = OptInfo(name="Linear Subspace Surrogate Modeling Assisted Evolutionary Algorithm",
                       year=2025, difficulty="nightmare", kind="original")

    def __init__(self, epoch: int = 100, pop_size: int = None, n_lines: int = 8, inner_epoch: int = 30, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        self.n_lines = self.validator.check_int("n_lines", n_lines, [1, 100])
        self.inner_epoch = self.validator.check_int("inner_epoch", inner_epoch, [1, 1000])
        self.set_parameters(["epoch", "pop_size", "n_lines", "inner_epoch"])

    def initialize_variables(self):
        super().initialize_variables()
        d = self.problem.n_dims
        self.center = self.generator.random(d)
        self.sigma = 0.5
        self.covariance = np.eye(d)
        self.path_c = np.zeros(d)
        self.path_s = np.zeros(d)
        self.directions = _directions(self.n_lines, 40)

    def _search(self, lines):
        def evaluate(pop):
            return np.column_stack([line.model.predict(pop[:, [i]]) for i, line in enumerate(lines)])

        pop = latin_hypercube(self.generator, 40, self.n_lines)
        values = evaluate(pop)
        ideal = values.min(axis=0)
        for _ in range(self.inner_epoch):
            children = offspring(self.generator, pop, values.sum(axis=1))
            combined = np.vstack((pop, children))
            objectives = np.vstack((values, evaluate(children)))
            ideal = np.minimum(ideal, objectives.min(axis=0))
            selected = _select(self.generator, objectives, len(pop), self.directions, ideal)
            pop, values = combined[selected], objectives[selected]
        front = ~_dominance(values).any(axis=0)
        pop, values = pop[front], values[front]
        candidates = []
        for i, line in enumerate(lines):
            candidates.extend(line.candidates(pop[:, i], values[:, i], 0.05 * self.n_lines))
        if not candidates:
            i, j = np.unravel_index(values.argmin(), values.shape)
            candidates.append((values[i, j], lines[j].point(pop[i, j])))
        return sorted(candidates, key=lambda pair: pair[0])

    def _adapt(self, epoch, inverse):
        """Rank-one and rank-mu covariance updates from the measured elites."""
        x, y = self._data()
        d = x.shape[1]
        mu = min(len(x), 2 * self.n_lines)
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        w /= w.sum()
        eff = 1 / (w @ w)
        cs = (eff + 2) / (d + eff + 5)
        cc = (4 + eff / d) / (d + 4 + 2 * eff / d)
        c1 = 2 / ((d + 1.3) ** 2 + eff)
        cmu = min(1 - c1, 2 * (eff - 2 + 1 / eff) / ((d + 2) ** 2 + eff))
        damping = 1 + cs + 2 * max(0, np.sqrt((eff - 1) / (d + 1)) - 1)
        chi = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d ** 2))
        elite = x[y.argsort()[:mu]]
        steps = (elite - self.center) / self.sigma
        self.center = w @ elite
        move = w @ steps
        self.path_s = (1 - cs) * self.path_s + np.sqrt(cs * (2 - cs) * eff) * (inverse @ move)
        length = np.linalg.norm(self.path_s)
        active = length / np.sqrt(1 - (1 - cs) ** (2 * epoch)) < (1.4 + 2 / (d + 1)) * chi
        self.path_c = (1 - cc) * self.path_c + active * np.sqrt(cc * (2 - cc) * eff) * move
        correction = 0 if active else cc * (2 - cc)
        self.covariance *= 1 - c1 - cmu + c1 * correction
        self.covariance += c1 * np.outer(self.path_c, self.path_c) + cmu * (steps.T * w) @ steps
        self.sigma = np.clip(self.sigma * np.exp(np.clip(cs / damping * (length / chi - 1), -10, 10)), 1e-8, 10.)

    def evolve(self, epoch):
        if not self._remaining():
            return
        x, y = self._data()
        eigen, basis = np.linalg.eigh(self.covariance)
        scales = np.sqrt(np.maximum(eigen, 1e-14))
        noise = self.generator.normal(size=(2 * self.n_lines, self.problem.n_dims))
        refs = np.clip(self.center + self.sigma * ((noise * scales) @ basis.T), 1e-6, 1 - 1e-6)
        lines = [_Line(a, b, x, y) for a, b in zip(refs[::2], refs[1::2])]
        for _, point in self._search(lines):
            if not self._remaining():
                break
            self._observe(point)
        self._refresh()
        self._adapt(epoch, (basis / scales) @ basis.T)
