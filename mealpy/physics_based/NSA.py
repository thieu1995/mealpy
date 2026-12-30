"""Noisy Simulated Annealing."""

import numpy as np
from mealpy.utils.target import Target
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalNSA(ContinuousSearch, Optimizer):
    """
    Noisy Simulated Annealing (NSA).

    Compare fresh averages from both states. A zero sample count uses increasing Poisson
    replication at exponential arrival times.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    sigma : float
        Initial step size in decision units. Default is 0.5.
    temp : float
        Initial temperature. Default is 1.0.
    samples : int
        Replications per state, or zero for adaptive sampling. Default is 3.
    gamma : float
        Step contraction factor. Default is 0.99.

    References
    ----------
    Bouttier et al. (2019). https://www.jmlr.org/papers/v20/16-588.html
    """

    OPT_INFO = OptInfo(name="Noisy Simulated Annealing", year=2019, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, sigma: float = 0.5, temp: float = 1.0, samples: int = 3, gamma: float = 0.99, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.temp = self.validator.check_float("temp", temp, (0., 1e12))
        self.samples = self.validator.check_int("samples", samples, [0, 10000])
        self.gamma = self.validator.check_float("gamma", gamma, (0., 1.))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "sigma", "temp", "samples", "gamma"])

    def before_main_loop(self):
        self.clock = 0.
        self.temperature = self.temp

    def _estimate(self, x, count):
        if self._limit:
            count = min(count, self._limit - self.nfe_counter)
        if count <= 0:
            return self._one(x)
        values = [self.get_target(x).objectives for _ in range(count)]
        agent = self.generate_empty_agent(x.copy())
        agent.target = Target(np.mean(values, axis=0), self.problem.obj_weights)
        return self._finalize_agent(agent)

    def _step(self, epoch):
        self.clock += self.generator.exponential()
        count = self.samples or 1 + self.generator.poisson(self.clock)
        x = self.pop[0].solution
        trial = self._estimate(self.correct_solution(x + self.generator.normal(0., self.sigma, self.dim)), count)
        parent = self._estimate(x, count)
        change = self._cost(trial) - self._cost(parent)
        self.pop[0] = trial if change <= 0 or self.generator.random() < np.exp(-change / self.temperature) else parent
        self.temperature = max(1e-200, self.temperature * self.gamma)
