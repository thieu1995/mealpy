"""Root mean square propagation."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.math_based._local import LocalSearch, decay, gradient
from mealpy.utils.opt_info import OptInfo


class OriginalRMSProp(LocalSearch, Optimizer):
    """
    RMSProp (Tieleman and Hinton, 2012) with a per-coordinate exponential
    average of squared gradients.

    alpha is the positive learning rate and rho in [0, 1) is the decay
    coefficient. The numerical stabilizer inside the square root is 1e-6.
    """

    OPT_INFO = OptInfo(name="Root Mean Square Propagation", year=2012, difficulty="easy", kind="original")

    def __init__(self, epoch: int = 1000, alpha: float = 0.01, rho: float = 0.9, **kwargs):
        super().__init__(epoch, **kwargs)
        self.alpha = self.validator.check_float("alpha", alpha, (0, float("inf")))
        self.rho = decay(self.validator, "rho", rho)
        self.set_parameters(["epoch", "alpha", "rho"])

    def initialize_variables(self):
        super().initialize_variables()
        self.v = np.zeros(self.problem.n_dims)

    def evolve(self, epoch):
        x = self.pop[0].solution
        g = gradient(self, x)
        self.v = self.rho * self.v + (1 - self.rho) * g ** 2
        step = self.alpha * g / np.sqrt(self.v + 1e-6)
        self.pop[0] = self.generate_agent(self.correct_solution(x - step))
