"""Diagonal Decoding Covariance Matrix Adaptation."""

import numpy as np
from mealpy.evolutionary_based._strategy import Strategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalDDCMA(Strategy, Optimizer):
    """
    Diagonal Decoding Covariance Matrix Adaptation (DDCMA).

    Adapt a diagonal decoder separately from the correlation matrix using active updates and
    condition-dependent damping.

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
    Akimoto and Hansen (2020). https://direct.mit.edu/evco/article/28/3/405/94999/Diagonal-Acceleration-for-Covariance-Matrix
    """

    OPT_INFO = OptInfo(name="Diagonal Decoding Covariance Matrix Adaptation", year=2020, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def before_main_loop(self):
        super().before_main_loop()
        self.scale = np.ones(self.dim)
        self.factor = self.inverse = np.eye(self.dim)
        self.pending = np.zeros_like(self.factor)
        self.condition = 1.
        self.full = self._rates(self.dim * (self.dim + 1) / 2)
        self.diagonal = self._rates(self.dim)
        self.interval = max(1, int(0.1 / (self.dim * sum(self.full[:2]))))

    def _rates(self, size):
        one = 1 / (2 * (size / self.dim + 1) * (self.dim + 1) ** 0.75 + self.eff / 2)
        multiplier = self.eff + 1 / self.eff - 2 + self.pop_size / (2 * self.pop_size + 10)
        many = min(1 - one, multiplier * one)
        negative = np.log(np.arange(self.mu + 1, self.pop_size + 1) * 2 / (self.pop_size + 1))
        negative /= negative.sum()
        strength = min(1 + one / many, 1 + 2 / ((negative @ negative) * (self.eff + 2)))
        return [one, many, np.r_[self.weights, -strength * negative], np.zeros(self.dim), 0.]

    def _update(self, params, direction, z, active, diagonal):
        one, many, weights, path, gamma = params
        rate = min(1., np.sqrt(self.eff * one) / 2)
        params[3] = self._cumulate(path, active * self.scale * direction, rate)
        params[4] = (1 - rate) ** 2 * gamma + active * rate * (2 - rate)
        p = self.inverse @ (params[3] / self.scale)
        offset = one * params[4] + many * weights.sum()
        if diagonal:
            return one * p ** 2 + many * weights @ (z ** 2) - offset
        return one * np.outer(p, p) + many * (z.T * weights) @ z - offset * np.eye(self.dim)

    def _decode(self):
        limit = max(1., -np.linalg.eigvalsh(self.pending)[0] / 0.75)
        cov = self.factor @ (np.eye(self.dim) + self.pending / limit) @ self.factor
        scale = np.sqrt(np.diag(cov))
        self.scale *= scale
        values, vectors = np.linalg.eigh(cov / np.outer(scale, scale))
        roots = np.sqrt(np.maximum(values, 1e-14))
        self.condition = roots[-1] / roots[0]
        self.factor = (vectors * roots) @ vectors.T
        self.inverse = (vectors / roots) @ vectors.T
        self.pending.fill(0.)

    def _step(self, epoch):
        z = self._draw()
        order = self._select(self.mean + self.step * self.scale * (z @ self.factor), self.pop_size)
        self.mean = self.weights @ self._positions()[order[:self.mu]]
        z = z[order]
        shift = self.weights @ z[:self.mu]
        rate = (self.eff + 2) / (self.dim + self.eff + 5)
        damping = 1 + rate + 2 * max(0., np.sqrt((self.eff - 1) / (self.dim + 1)) - 1)
        self.path = self._cumulate(self.path, shift, rate)
        gamma = 1 - (1 - rate) ** (2 * epoch)
        self._adapt_step(rate / damping * (np.linalg.norm(self.path) / self.chi - np.sqrt(gamma)))
        active = self.path @ self.path < gamma * self.dim * (2 + 4 / (self.dim + 1))
        z[self.mu:] *= np.sqrt(self.dim) / np.maximum(np.linalg.norm(z[self.mu:], axis=1, keepdims=True), 1e-15)
        direction = self.factor @ shift
        self.pending += self._update(self.full, direction, z, active, False)
        change = self._update(self.diagonal, direction, z, active, True)
        self.scale *= np.exp(np.clip(0.5 * change / max(1., self.condition - 1), -10, 10))
        if epoch % self.interval == 0:
            self._decode()
        self.scale = np.clip(self.scale, 1e-14, 1e14)
