"""Path archives and rank-based step control for large-scale evolution strategies."""

import numpy as np
from scipy.stats import rankdata
from mealpy.evolutionary_based._strategy import Strategy


def remember(paths, times, path, epoch, gap):
    """Preserve widely spaced paths and always include the newest one."""
    index = 0
    if times[0] and len(paths) > 1:
        differences = np.diff(times)
        if differences.min() < gap:
            index = differences.argmin() + 1
    paths[index:-1] = paths[index + 1:]
    times[index:-1] = times[index + 1:]
    paths[-1], times[-1] = path, epoch


class RankStrategy(Strategy):
    def before_main_loop(self):
        super().before_main_loop()
        self.rate = 1 / (3 * np.sqrt(self.dim) + 5)
        self.success = 0.

    def _move(self, steps, rate):
        previous = np.sort([self._cost(a) for a in self.pop])
        selected = self._select(self.mean + self.step * steps)
        new = self.weights @ self._positions()[selected]
        self.pc = self._cumulate(self.pc, (new - self.mean) / self.step, rate)
        self.mean = new
        return previous, np.sort([self._cost(a) for a in self.pop])

    def _compare(self, scores, target, all_ranks=False):
        count = self.pop_size if all_ranks else self.mu
        old, new = rankdata(np.concatenate([s[:count] for s in scores])).reshape(2, count)
        difference = (old - new) / count
        improvement = difference.mean() if all_ranks else self.weights @ difference
        self.success = 0.7 * self.success + 0.3 * (improvement - target)
        self._adapt_step(self.success)


class LimitedFactor:
    """Implicit products of Cholesky rank-one updates stored as pairs of vectors."""

    def __init__(self, dim, memory, gap):
        self.paths = np.zeros((memory, dim))
        self.times = np.zeros(memory, dtype=int)
        self.gap = gap
        self.rate = 0.1 / np.log1p(dim)
        self.root = np.sqrt(1 - self.rate)
        self.pairs = []

    def transform(self, z, start=0):
        out = z.copy()
        for p, v, b, _ in self.pairs[start:]:
            out = self.root * out + b * (v @ z) * p
        return out

    def inverse(self, x):
        for _, v, _, d in self.pairs:
            x = x / self.root - d * (v @ x) * v
        return x

    def add(self, path, epoch):
        remember(self.paths, self.times, path, epoch, self.gap)
        self.pairs = []
        for p in self.paths[self.times > 0]:
            v = self.inverse(p)
            length = np.sqrt(1 + self.rate * (v @ v) / self.root ** 2)
            b = self.rate / (self.root * (1 + length))
            self.pairs.append((p, v, b, b / (self.root ** 2 * length)))


class LimitedCMA(RankStrategy):
    def _rademacher(self, index):
        z = self.generator.choice([-1., 1.], size=self.dim)
        span = abs(self.generator.normal()) * (40 if index == 0 else 4)
        start = max(0, int(len(self.factor.pairs) - span))
        return self.factor.transform(z, start)

    def before_main_loop(self):
        super().before_main_loop()
        self.depth = 4 + int(3 * np.log(self.dim))
        self.factor = LimitedFactor(self.dim, self.depth, self.dim if self.subsample else self.depth)

    def _step(self, epoch):
        half = (self.pop_size + 1) // 2
        samples = np.array([self._sample(i) for i in range(half)])
        steps = np.stack([samples, -samples], axis=1).reshape(-1, self.dim)[:self.pop_size]
        rate = 0.5 / np.sqrt(self.dim) if self.subsample else 1 / self.depth
        scores = self._move(steps, rate)
        period = max(1, int(np.log(self.dim))) if self.subsample else 1
        if (epoch - 1) % period == 0:
            self.factor.add(self.pc, epoch)
        if epoch > 1:
            self._compare(scores, 0.3 if self.subsample else 0.25, all_ranks=True)
