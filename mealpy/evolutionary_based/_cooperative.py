"""Local CMA populations used by cooperative and partition-based searches."""

import numpy as np
from mealpy.utils.continuous import log_weights, symmetric_root


class LocalCMA:
    """CMA-ES state for one subspace. The parent optimizer owns the evaluation budget."""

    def __init__(self, mean, sigma, size):
        self.mean, self.step, self.size = mean.copy(), sigma, size
        d = self.dim = len(mean)
        self.weights = log_weights(size // 2)
        m = self.eff = 1 / (self.weights @ self.weights)
        self.cs = (m + 2) / (d + m + 5)
        self.damping = 1 + self.cs + 2 * max(0., np.sqrt((m - 1) / (d + 1)) - 1)
        self.cc = (4 + m / d) / (d + 4 + 2 * m / d)
        self.one = 2 / ((d + 1.3) ** 2 + m)
        self.many = min(1 - self.one, 2 * (m - 2 + 1 / m) / ((d + 2) ** 2 + m))
        self.chi = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d ** 2))
        self.cov = self.root = self.inverse = np.eye(d)
        self.pc = np.zeros(d)
        self.ps = np.zeros(d)
        self.age = 0

    def ask(self, rng, count=None):
        noise = rng.standard_normal((count or self.size, self.dim))
        return self.mean + self.step * (noise @ self.root)

    def tell(self, ranked):
        self.age += 1
        selected = ranked[:len(self.weights)]
        steps = (selected - self.mean) / self.step
        direction = self.weights @ steps
        self.mean = self.weights @ selected
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.eff * self.cs * (2 - self.cs)) * (self.inverse @ direction)
        length = np.linalg.norm(self.ps) / self.chi
        active = length < (1.4 + 2 / (self.dim + 1)) * np.sqrt(1 - (1 - self.cs) ** (2 * self.age))
        self.pc = (1 - self.cc) * self.pc + active * np.sqrt(self.eff * self.cc * (2 - self.cc)) * direction
        decay = 1 - self.one - self.many + (not active) * self.one * self.cc * (2 - self.cc)
        self.cov = decay * self.cov + self.one * np.outer(self.pc, self.pc) + self.many * (steps.T * self.weights) @ steps
        self.root, self.inverse = symmetric_root(self.cov)
        exponent = np.clip(self.cs / self.damping * (length - 1), -20, 20)
        self.step = np.clip(self.step * np.exp(exponent), 1e-16, 1e12)


class BlockSearch:
    def _init_blocks(self):
        self.blocks = []
        for start in range(0, self.dim, self.block_size):
            section = slice(start, min(start + self.block_size, self.dim))
            self.blocks.append((section, LocalCMA(self._record.solution[section], self.sigma, self.pop_size)))

    def _sweep(self):
        for section, model in self.blocks:
            points = np.tile(self._record.solution, (self.pop_size, 1))
            points[:, section] = model.ask(self.generator)
            trials = self._rank(self._batch(points))
            model.tell(self._positions(trials)[:, section])
            self.pop = self._rank(self.pop + trials)[:self.pop_size]
