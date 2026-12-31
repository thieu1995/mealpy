"""Limited-Memory Matrix Adaptation Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._strategy import Strategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalLMMAES(Strategy, Optimizer):
    """
    Limited-Memory Matrix Adaptation Evolution Strategy (LMMAES).

    Transform normal samples with a sequence of direction vectors learned at different time
    scales.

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
    Loshchilov et al. (2019). https://ieeexplore.ieee.org/abstract/document/8410043
    """

    OPT_INFO = OptInfo(name="Limited-Memory Matrix Adaptation Evolution Strategy", year=2019, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    def before_main_loop(self):
        super().before_main_loop()
        depth = 4 + int(3 * np.log(self.dim))
        self.paths = np.zeros((depth, self.dim))
        self.rates = np.minimum(1., self.pop_size / self.dim * 0.25 ** np.arange(depth))
        self.decay = (2 / 3) ** np.arange(depth) / self.dim

    def _step(self, epoch):
        z = self._draw()
        steps = z.copy()
        for path, c in zip(self.paths[:epoch - 1], self.decay):
            steps = (1 - c) * steps + c * np.outer(steps @ path, path)
        ids = self._select(self.mean + self.step * steps)
        self.mean = self.weights @ self._positions()[ids]
        direction = self.weights @ z[ids]
        self.paths = self._cumulate(self.paths, direction, self.rates[:, None])
        rate = min(1., 2 * self.pop_size / self.dim)
        self.path = self._cumulate(self.path, direction, rate)
        self._adapt_step(0.5 * rate * (self.path @ self.path / self.dim - 1))
