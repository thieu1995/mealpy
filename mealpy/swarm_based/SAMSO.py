"""Surrogate-assisted multiswarm optimization."""

import numpy as np
from scipy.linalg import orth
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.surrogate import MultiquadricRBF, SurrogateSearch


class OriginalSAMSO(SurrogateSearch, Optimizer):
    """
    Surrogate-Assisted Multiswarm Optimization (Li et al., 2021).

    Combine TLBO learners and PSO particles. Over time PSO takes a larger
    share of the swarm. A multiquadric RBF screens trial points and supplies
    a candidate from bounded local minimization of the surrogate.

    Parameters
    ----------
    epoch, pop_size : int
        Number of rounds and initial design size. Defaults to 40 samples
        through 50 dimensions and twice the dimension above 50.
    exponent : float
        Shape of the learner population decay.
    pr : float
        Probability of using ordinary PSO instead of the elite subspace.

    References
    ----------
    Li, F. et al. (2021). A surrogate-assisted multiswarm optimization
    algorithm for high-dimensional computationally expensive problems.
    IEEE Transactions on Cybernetics, 51, 1390–1402. doi:10.1109/TCYB.2020.2967553
    """

    OPT_INFO = OptInfo(name="Surrogate-Assisted Multiswarm Optimization", year=2021, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 100, pop_size: int = None, exponent: float = 1., pr: float = 0.5, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        self.exponent = self.validator.check_float("exponent", exponent, (0, 100))
        self.pr = self.validator.check_float("pr", pr, [0, 1])
        self.set_parameters(["epoch", "pop_size", "exponent", "pr"])

    def initialize_variables(self):
        super().initialize_variables()
        self.swarm_size = min(self.pop_size, 40 if self.problem.n_dims <= 50 else 80)
        self.eta = min(0.001 * np.sqrt(self.problem.n_dims), 5e-4 * self.span.min())

    def _default_size(self):
        return 40 if self.problem.n_dims <= 50 else 2 * self.problem.n_dims

    def before_main_loop(self):
        self.particles = self.get_sorted_and_trimmed_population(self.pop, self.swarm_size, self.problem.minmax)
        self.velocity = self.generator.uniform(-0.25, 0.5, (self.swarm_size, self.problem.n_dims))

    def _moves(self, progress, sites, values, leader):
        x, costs = self._data(self.particles)
        n, d = x.shape
        learners = min(n, 2 + int(np.ceil(n * (1 - progress) ** self.exponent)))
        split = n - learners
        self.n_learners = learners
        trials, velocity = x.copy(), self.velocity.copy()
        if split:
            # Greedy replacement keeps each particle at its personal best.
            offset = leader - x[:split]
            project = self.generator.random(split) >= self.pr
            if np.any(project):
                elite = sites[values.argsort()[:2 * d]]
                basis = orth((elite - elite.mean(axis=0)).T)
                offset[project] = offset[project] @ basis @ basis.T
            velocity[:split] = 0.792 * velocity[:split] + 1.491 * self.generator.random((split, 1)) * offset
            trials[:split] += velocity[:split]
        order = self.generator.permutation(learners) + split
        partners = np.roll(order, 1)
        direction = np.where(costs[order] < costs[partners], 1., -1.)
        trials[order] += self.generator.random((learners, 1)) * direction[:, None] * (x[order] - x[partners])
        return np.clip(trials, 0., 1.), velocity, costs

    def evolve(self, epoch):
        if not self._remaining():
            return
        sites, values = self._data()
        model = MultiquadricRBF(sites, values)
        leader = sites[values.argmin()]
        result = minimize(lambda x: model.predict(x)[0], leader, bounds=[(0., 1.)] * len(leader), method="L-BFGS-B")
        if cdist([result.x * self.span], sites * self.span).min() > self.eta:
            measured = self._observe(result.x)
            if self.sign * measured.target.fitness < values.min():
                leader = result.x
                sites, values = self._data()
                model = MultiquadricRBF(sites, values)
        progress = (epoch - 1) / self.epoch
        if self.max_fe is not None:
            progress = (self.nfe_counter - self.pop_size) / (self.max_fe - self.pop_size)
        trials, velocities, costs = self._moves(progress, sites, values, leader)
        prediction = model.predict(trials)
        distance = cdist(trials * self.span, self._data()[0] * self.span).min(axis=1)
        selected = np.flatnonzero((distance > self.eta) & (prediction < costs))
        if not len(selected):
            selected = [np.argmin(np.where(distance > self.eta, prediction, np.inf)) if np.any(distance > self.eta) else distance.argmax()]
        for i in selected:
            if not self._remaining():
                break
            trial = self._observe(trials[i])
            if self.sign * trial.target.fitness < costs[i]:
                self.particles[i] = trial
                self.velocity[i] = velocities[i]
        self._refresh()
