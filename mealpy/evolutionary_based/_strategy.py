"""Recombination and rank-one updates used by evolution strategies."""

import numpy as np
from mealpy.utils.continuous import ContinuousSearch, log_weights


class Strategy(ContinuousSearch):
    """Gaussian sampling with truncation selection."""

    def before_main_loop(self):
        self.mu = self.pop_size // 2
        self.weights = log_weights(self.mu)
        self.eff = 1. / (self.weights @ self.weights)
        self.mean = self.weights @ self._positions(self._rank(self.pop)[:self.mu])
        self.step = self.sigma
        self.path = np.zeros(self.dim)
        self.pc = np.zeros(self.dim)
        self.chi = np.sqrt(self.dim) * (1 - 1 / (4 * self.dim) + 1 / (21 * self.dim ** 2))

    def _draw(self):
        return self.generator.standard_normal((self.pop_size, self.dim))

    def _select(self, points, count=None):
        self.pop = self._batch(points)
        return np.argsort([self._cost(a) for a in self.pop], kind="stable")[:count or self.mu]

    def _adapt_step(self, change):
        self.step = np.clip(self.step * np.exp(np.clip(change, -50, 50)), 1e-16, 1e12)

    def _cumulate(self, path, step, rate):
        return (1 - rate) * path + np.sqrt(rate * (2 - rate) * self.eff) * step

    def _csa(self, z, rate, damping=None):
        self.path = self._cumulate(self.path, z, rate)
        if damping is None:
            damping = 1 + rate + 2 * max(0., np.sqrt((self.eff - 1) / (self.dim + 1)) - 1)
        self._adapt_step(rate / damping * (np.linalg.norm(self.path) / self.chi - 1))


class MatrixStrategy(Strategy):
    def before_main_loop(self):
        super().before_main_loop()
        self.factor = np.eye(self.dim)
        self.c1 = 2 / ((self.dim + 1.3) ** 2 + self.eff)
        self.cmu = min(1 - self.c1, 2 * (self.eff - 2 + 1 / self.eff) / ((self.dim + 2) ** 2 + self.eff))

    def _sample(self):
        z = self._draw()
        steps = z @ self.factor.T
        ids = self._select(self.mean + self.step * steps)
        self.mean = self.weights @ self._positions()[ids]
        return z[ids], steps[ids]


def rank_update(factor, inverse, direction, decay, weight):
    """Update a square root and its inverse for decay*C + weight*d*d.T."""
    v = inverse @ direction
    norm = v @ v
    root = np.sqrt(decay)
    length = np.sqrt(max(1e-14, 1 + norm * weight / decay))
    scale = weight / (decay * (length + 1))
    return (root * (factor + scale * np.outer(direction, v)),
            (inverse - scale / length * np.outer(v, v @ inverse)) / root)


def chol_update(factor, vector, sign=1):
    """Rank-one Cholesky update or downdate using plane rotations."""
    x = vector.copy()
    for j in range(len(x)):
        r = np.sqrt(max(1e-30, factor[j, j] ** 2 + sign * x[j] ** 2))
        c, s = r / factor[j, j], x[j] / factor[j, j]
        factor[j, j] = r
        tail = factor[j + 1:, j]
        tail[:] = (tail + sign * s * x[j + 1:]) / c
        x[j + 1:] = c * x[j + 1:] - s * tail


class OnePlusOne(ContinuousSearch):
    """Shared success probability control for the (1+1) CMA strategies."""

    def before_main_loop(self):
        self.factor = np.eye(self.dim)
        self.inverse = np.eye(self.dim)
        self.pc = np.zeros(self.dim)
        self.success = self.target_rate = 2 / 11
        self.step = self.sigma
        self.cc = 2 / (self.dim + 2)
        self.rate = 2 / (self.dim ** 2 + 6)
        self.ancestors = []

    def _step(self, epoch):
        z = self.generator.standard_normal(self.dim)
        change = self.factor @ z
        child = self._one(self.pop[0].solution + self.step * change)
        cost = self._cost(child)
        accepted = cost <= self._cost(self.pop[0])
        self.success += (float(accepted) - self.success) / 12
        adjustment = (self.success - self.target_rate) / ((1 + self.dim / 2) * (1 - self.target_rate))
        self.step = np.clip(self.step * np.exp(adjustment), 1e-16, 1e12)
        if accepted:
            self.pop[0] = child
            self.ancestors = (self.ancestors + [cost])[-5:]
            self.pc *= 1 - self.cc
            decay = 1 - self.rate
            if self.success < 0.44:
                self.pc += np.sqrt(self.cc * (2 - self.cc)) * change
            else:
                decay += self.rate * self.cc * (2 - self.cc)
            self._positive(change, z, decay)
        elif len(self.ancestors) == 5 and cost > self.ancestors[0]:
            self.ancestors.pop(0)
            weight = min(0.4 / (self.dim ** 1.6 + 1), 0.5 / max(1., z @ z))
            self._negative(change, weight)

    def _positive(self, change, z, decay):
        self.factor, self.inverse = rank_update(self.factor, self.inverse, self.pc, decay, self.rate)

    def _negative(self, change, weight):
        """Only active variants downdate on rejection."""
