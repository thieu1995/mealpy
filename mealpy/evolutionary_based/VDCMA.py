"""Vector-Diagonal Covariance Matrix Adaptation."""

import numpy as np
from mealpy.evolutionary_based._strategy import Strategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalVDCMA(Strategy, Optimizer):
    """
    Vector-Diagonal Covariance Matrix Adaptation (VDCMA).

    Optimize a diagonal plus rank-one covariance with a restricted natural gradient and
    cumulative step control.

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
    Akimoto et al. (2014). https://dl.acm.org/doi/abs/10.1145/2576768.2598258
    """

    OPT_INFO = OptInfo(name="Vector-Diagonal Covariance Matrix Adaptation", year=2014, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def before_main_loop(self):
        super().before_main_loop()
        self.vector = self.generator.standard_normal(self.dim) / np.sqrt(self.dim)
        self.scale = np.ones(self.dim)

    def _gradient(self, samples, weights, v, r2):
        projection = samples @ v
        p = weights @ (samples ** 2 - r2 / (1 + r2) * projection[:, None] * samples * v - 1)
        q = (weights * projection) @ samples - 0.5 * (weights @ (projection ** 2 + 1 + r2)) * v
        # Solve the restricted Fisher system by a diagonal plus rank-one inverse.
        square = v ** 2
        bound = (2 - 1 / np.sqrt(1 + r2)) / square.max()
        alpha = min(1., np.sqrt(r2 ** 2 + (1 + r2) * bound) / (2 + r2))
        beta = max(0., 4 - bound) / (1 + 2 / r2) ** 2
        b = 2 * alpha ** 2 - beta
        a = 2 - (b + 2 * alpha ** 2) * square
        ratio = square / a
        rhs = p - alpha / (1 + r2) * ((2 + r2) * v * q - r2 * (v @ q) * square)
        delta = rhs / a - b * (rhs @ ratio) / (1 + b * (square @ ratio)) * ratio
        dv = (q - alpha * v * ((2 + r2) * delta - delta @ square)) / np.sqrt(r2)
        limit = max(0.7, np.abs(delta).max(), np.linalg.norm(dv) / np.sqrt(r2))
        self.vector += 0.7 / limit * dv
        self.scale *= 1 + 0.7 / limit * delta

    def _step(self, epoch):
        d = self.dim
        z = self._draw()
        r2 = max(self.vector @ self.vector, 1e-24)
        v = self.vector / np.sqrt(r2)
        steps = (z + (np.sqrt(1 + r2) - 1) * np.outer(z @ v, v)) * self.scale
        ids = self._select(self.mean + self.step * steps)
        self.mean = self.weights @ self._positions()[ids]
        self._csa(self.weights @ z[ids], 1 / (2 * np.sqrt(d / self.eff) + 1))
        active = self.path @ self.path < (2 + 4 / (d + 1)) * d
        cc = (4 + self.eff / d) / (d + 4 + 2 * self.eff / d)
        self.pc = self._cumulate(self.pc, active * (self.weights @ steps[ids]), cc)
        factor = max(1., (d - 5) / 3)
        one = factor / ((d + 1.3) ** 2 + self.eff)
        many = min(1 - one, factor * (self.eff - 2 + 1 / self.eff) / ((d + 2) ** 2 + self.eff))
        self._gradient(np.vstack([steps[ids], self.pc]) / self.scale, np.r_[many * self.weights, one * active], v, r2)
