"""Gaussian search distributions and rank utilities for natural evolution strategies."""

import numpy as np
from mealpy.evolutionary_based._strategy import Strategy


class NaturalStrategy(Strategy):
    def _utilities(self, steps, centered=True):
        order = self._select(self.mean + steps, self.pop_size)
        weights = np.maximum(0., np.log((self.pop_size / 2 + 1) / np.arange(1, self.pop_size + 1)))
        weights /= weights.sum()
        return weights[np.argsort(order)] - (1 / self.pop_size if centered else 0.)


class ScoreStrategy(Strategy):
    """Parameterize the normal distribution by a mean and lower triangular factor."""

    def before_main_loop(self):
        super().before_main_loop()
        self.factor = self.sigma * np.eye(self.dim)
        self.indices = np.tril_indices(self.dim)

    def _scores(self, z):
        inverse = np.linalg.inv(self.factor)
        mean = z @ inverse
        i, j = self.indices
        factor = mean[:, i] * z[:, j] - inverse[j, i]
        return np.column_stack((mean, factor))

    def _step(self, epoch):
        z = self._draw()
        order = self._select(self.mean + z @ self.factor.T, self.pop_size)
        weights = np.maximum(0., self.pop_size / 2 - 1 - np.argsort(order))
        gradient = self._gradient(z, weights / weights.max())
        self.mean = np.clip(self.mean + self.learning_rate * gradient[:self.dim], self.lb, self.ub)
        self.factor[self.indices] += self.learning_rate * gradient[self.dim:]
        # Column sign flips leave the covariance unchanged.
        self.factor *= np.where(self.factor.diagonal() < 0, -1., 1.)
        np.fill_diagonal(self.factor, np.maximum(self.factor.diagonal(), 1e-12))
