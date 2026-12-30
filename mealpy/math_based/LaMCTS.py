"""Latent Action Monte Carlo Tree Search."""

import numpy as np
from scipy.spatial.distance import cdist
from mealpy.evolutionary_based._cooperative import LocalCMA
from mealpy.utils.continuous import ContinuousSearch
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalLaMCTS(ContinuousSearch, Optimizer):
    """
    Latent Action Monte Carlo Tree Search (LAMCTS).

    Partition the archive with two-means clustering and RBF support vector machines, descend
    by confidence bounds and run local CMA-ES.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 20.
    leaf_size : int
        Minimum samples to attempt a split. Default is 40.
    training_size : int
        Maximum training samples per split. Default is 256.
    exploration : float
        Exploration weight for confidence bounds. Default is 0.01.

    References
    ----------
    Wang et al. (2020). https://arxiv.org/abs/2007.00708
    """

    OPT_INFO = OptInfo(name="Latent Action Monte Carlo Tree Search", year=2020, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, leaf_size: int = 40, training_size: int = 256, exploration: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.leaf_size = self.validator.check_int("leaf_size", leaf_size, [4, 100000])
        self.training_size = self.validator.check_int("training_size", training_size, [4, 10000])
        self.exploration = self.validator.check_float("exploration", exploration, [0., 100.])
        self.set_parameters(["epoch", "pop_size", "leaf_size", "training_size", "exploration"])

    def before_main_loop(self):
        self.archive = self._positions()
        self.costs = np.array([self._cost(a) for a in self.pop])
        self.depth = 0

    @staticmethod
    def _fit_svm(x, labels):
        """Solve the binary soft-margin dual by pairwise coordinate ascent."""
        kernel = np.exp(-cdist(x, x, "sqeuclidean") / x.shape[1])
        # Signed multipliers sum to zero. A pair update preserves this invariant.
        low, high = np.minimum(labels, 0.), np.maximum(labels, 0.)
        dual = np.zeros(len(x))
        gradient = labels.astype(float)
        for _ in range(20 * len(x)):
            i = np.argmax(np.where(dual < high - 1e-10, gradient, -np.inf))
            j = np.argmin(np.where(dual > low + 1e-10, gradient, np.inf))
            violation = gradient[i] - gradient[j]
            if violation < 1e-4:
                break
            change = min(high[i] - dual[i], dual[j] - low[j], violation / max(2 - 2 * kernel[i, j], 1e-12))
            dual[i] += change
            dual[j] -= change
            gradient -= change * (kernel[:, i] - kernel[:, j])
        return dual, 0.5 * (gradient[i] + gradient[j])

    def _split(self, x, costs):
        # Bound the size of the dense kernel matrix for long runs.
        if len(x) > self.training_size:
            indices = self.generator.choice(len(x), self.training_size, replace=False)
            train, y = x[indices], costs[indices]
        else:
            train, y = x, costs
        if np.ptp(y) == 0:
            return None
        features = np.column_stack((train, (y - y.mean()) / max(y.std(), 1e-15)))
        first = self.generator.integers(len(features))
        distances = np.sum((features - features[first]) ** 2, axis=1)
        second = self.generator.choice(len(features), p=distances / distances.sum())
        centers = features[[first, second]]
        for _ in range(30):
            labels = cdist(features, centers, "sqeuclidean").argmin(axis=1)
            if labels.min() == labels.max():
                return None
            new = np.array([features[labels == j].mean(axis=0) for j in (0, 1)])
            if np.allclose(centers, new):
                break
            centers = new
        dual, bias = self._fit_svm(train, 2 * labels - 1)
        return train, dual, bias

    @staticmethod
    def _predict(x, rule):
        train, dual, bias = rule
        values = np.exp(-cdist(x, train, "sqeuclidean") / x.shape[1]) @ dual
        return values + bias > 0

    def _descend(self):
        # Lazily rebuild the visited branch after incorporating new evaluations.
        indices = np.arange(len(self.costs))
        path = []
        while len(indices) >= self.leaf_size:
            x, y = self.archive[indices], self.costs[indices]
            center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-12)
            normalized = (x - center) / scale
            rule = self._split(normalized, y)
            if rule is None:
                break
            side = self._predict(normalized, rule)
            groups = [indices[~side], indices[side]]
            if min(map(len, groups)) < 2:
                break
            penalty = 2 * self.exploration * np.ptp(y) * np.sqrt(2 * np.sqrt(len(indices)))
            scores = [self.costs[g].min() - penalty / np.sqrt(len(g)) for g in groups]
            branch = np.argmin(scores)
            path.append((center, scale, rule, branch))
            indices = groups[branch]
        return self.archive[indices], path

    def _propose(self, model, path, leaf, count):
        accepted = []
        for _ in range(8):
            trials = np.clip(model.ask(self.generator, count), self.lb, self.ub)
            for center, scale, rule, branch in path:
                trials = trials[self._predict((trials - center) / scale, rule) == branch]
                if not len(trials):
                    break
            accepted.extend(trials)
            if len(accepted) >= count:
                return np.array(accepted[:count])
        # Thin regions may reject every draw. Previously assigned points are feasible.
        ids = self.generator.integers(len(leaf), size=count - len(accepted))
        return np.array(accepted + list(leaf[ids]))

    def _step(self, epoch):
        leaf, path = self._descend()
        self.depth = len(path)
        deviations = leaf.std(axis=0)
        sigma = (deviations.mean() + 3 * deviations.std()) / 3
        if not path or sigma <= 1e-15:
            sigma = max(np.max(self.ub - self.lb) / 6, 1e-12)
        model = LocalCMA(leaf.mean(axis=0), sigma, 4)
        batch = []
        while len(batch) < self.pop_size:
            count = min(model.size, self.pop_size - len(batch))
            trials = self._batch(self._propose(model, path, leaf, count))
            batch.extend(trials)
            if count == model.size:
                model.tell(self._positions(self._rank(trials)))
        self.pop = batch
        self.archive = np.vstack([self.archive, self._positions()])
        self.costs = np.r_[self.costs, [self._cost(a) for a in batch]]
