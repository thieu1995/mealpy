"""Adaptive moment estimation."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.math_based._local import LocalSearch, decay, gradient
from mealpy.utils.opt_info import OptInfo


class OriginalAdam(LocalSearch, Optimizer):
    """
    Adam with bias correction for both exponential moving averages.

    alpha is the positive learning rate. beta1 and beta2 in [0, 1) control
    the first and second raw moments. One epoch takes one step on the
    supplied scalar objective. Use gradient(x) for an analytic gradient.

    References
    ----------
    Kingma, D. P. and Ba, J. (2014). Adam, a method for stochastic
    optimization. https://arxiv.org/abs/1412.6980
    """

    OPT_INFO = OptInfo(name="Adaptive Moment Estimation", year=2014, difficulty="easy", kind="original")

    def __init__(self, epoch: int = 1000, alpha: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, **kwargs):
        super().__init__(epoch, **kwargs)
        self.alpha = self.validator.check_float("alpha", alpha, (0, float("inf")))
        self.beta1 = decay(self.validator, "beta1", beta1)
        self.beta2 = decay(self.validator, "beta2", beta2)
        self.set_parameters(["epoch", "alpha", "beta1", "beta2"])

    def initialize_variables(self):
        super().initialize_variables()
        self.m = np.zeros(self.problem.n_dims)
        self.v = np.zeros(self.problem.n_dims)

    def evolve(self, epoch):
        x = self.pop[0].solution
        g = gradient(self, x)
        self.m = self.beta1 * self.m + (1 - self.beta1) * g
        self.v = self.beta2 * self.v + (1 - self.beta2) * g ** 2
        mean = self.m / (1 - self.beta1 ** epoch)
        variance = self.v / (1 - self.beta2 ** epoch)
        step = self.alpha * mean / (np.sqrt(variance) + 1e-8)
        self.pop[0] = self.generate_agent(self.correct_solution(x - step))
