"""Adaptive Low-Rank Projection Covariance Matrix Adaptation."""

import numpy as np
from mealpy.evolutionary_based._strategy import Strategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalVKDCMA(Strategy, Optimizer):
    """
    Adaptive Low-Rank Projection Covariance Matrix Adaptation (VKDCMA).

    Project covariance updates onto an adaptive number of directions plus a diagonal and
    inject mirrored mean shifts.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 20.
    sigma : float
        Initial step size in decision units. Default is 1.0.

    References
    ----------
    Akimoto and Hansen (2016). https://link.springer.com/chapter/10.1007/978-3-319-45823-6_1
    """

    OPT_INFO = OptInfo(name="Adaptive Low-Rank Projection Covariance Matrix Adaptation", year=2016, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def before_main_loop(self):
        super().before_main_loop()
        self.scale = np.ones(self.dim)
        self.vectors = np.empty((0, self.dim))
        self.spectrum = np.empty(0)
        self.shift = np.zeros(self.dim)
        self.success = 0.
        self.age = 0

    def _normalize(self):
        log_volume = np.log(self.scale).sum() + 0.5 * np.log1p(self.spectrum).sum()
        normalizer = np.exp(log_volume / self.dim)
        self.scale /= normalizer
        self.pc /= normalizer

    def _log_variance(self):
        return 2 * np.log(self.scale) + np.log1p(self.spectrum @ self.vectors ** 2)

    def _project(self, updates, decay):
        k = len(self.spectrum)
        # Thin SVD avoids forming a full covariance for small ranks.
        _, singular, vectors = np.linalg.svd(updates, full_matrices=False)
        eigen = singular ** 2
        residual = eigen[k:].sum() / (self.dim - k)
        self.spectrum = np.maximum(0., (eigen[:k] - residual) / (decay + residual))
        self.vectors = vectors[:k]
        diagonal = decay + np.sum(updates ** 2, axis=0)
        self.scale *= np.sqrt(diagonal / (1 + self.spectrum @ self.vectors ** 2))
        self._normalize()

    def _resize(self, previous, variance, rate):
        self.age += 1
        k = len(previous)
        stable = abs(self.success) / np.sqrt(self.dim) < min(1., self.pop_size / self.dim) / 60
        stable &= np.max(np.abs(self._log_variance() - variance)) < rate
        drop = (self.spectrum < 29) & (self.spectrum < previous)
        if self.age >= 2 * self.dim and stable and k < self.dim - 1 and np.all(self.spectrum > 29):
            count = min(self.dim - 1, max(k + 1, int(np.ceil(np.sqrt(2) * k))))
            self.vectors = np.pad(self.vectors, ((0, count - k), (0, 0)))
            self.spectrum = np.pad(self.spectrum, (0, count - k))
            self.age = 0
        elif self.age > k * (2 * self.dim - 1) and np.any(drop):
            self.spectrum, self.vectors = self.spectrum[~drop], self.vectors[~drop]
            self._normalize()
            self.age = 0

    def _step(self, epoch):
        k, d = len(self.spectrum), self.dim
        noise = self.generator.standard_normal((self.pop_size, k)) * np.sqrt(self.spectrum)
        steps = (self._draw() + noise @ self.vectors) * self.scale
        inject = np.linalg.norm(self.shift) > 1e-15
        if inject:
            vector = self.shift / self.scale
            metric = vector @ vector - (self.spectrum / (1 + self.spectrum)) @ (self.vectors @ vector) ** 2
            steps[0] = self.shift * np.linalg.norm(self.generator.standard_normal(d)) / np.sqrt(max(metric, 1e-30))
            steps[1] = -steps[0]
        order = self._select(self.mean + self.step * steps, self.pop_size)
        ids = order[:self.mu]
        self.shift = self.weights @ steps[ids]
        self.mean = self.weights @ self._positions()[ids]
        if inject:
            ranks = np.argsort(order)
            self.success = 0.7 * self.success + 0.3 * (ranks[1] - ranks[0]) / (self.pop_size - 1)
            self._adapt_step(self.success / np.sqrt(d))
        one = 2 / ((d + 2) * (k + 2) + self.eff)
        many = min(1 - one, 2 * (self.eff - 2 + 1 / self.eff) / (d * (k + 1) + 4 * (k + 2) + self.eff))
        cc = np.sqrt(one)
        active = self.success < 0.5
        self.pc = self._cumulate(self.pc, active * self.shift, cc)
        decay = 1 - many - one + one * (not active) * cc * (2 - cc)
        updates = np.vstack([np.sqrt(decay * self.spectrum[:, None]) * self.vectors,
                             np.sqrt(many * self.weights[:, None]) * steps[ids] / self.scale, cc * self.pc / self.scale])
        previous, variance = self.spectrum, self._log_variance()
        self._project(updates, decay)
        self._resize(previous, variance, one + many)
