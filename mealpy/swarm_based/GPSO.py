"""Particle swarm optimization with gradient-based local refinement."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.math_based._local import gradient, require_real
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.real_operators import NumericSearch


class OriginalGPSO(NumericSearch, Optimizer):
    """
    Gradient-based Particle Swarm Optimization (Noel, 2012).

    Use FloatVar bounds and optionally provide gradient(x). A short spectral
    gradient search refines the best personal position. Every numerical
    gradient probe counts toward the objective evaluation total.

    Parameters
    ----------
    epoch, pop_size : int
        Number of generations and particles.
    local_steps : int
        Maximum number of gradient steps per refinement.
    w : float
        Velocity multiplier in [0, 1]. The default of 1 keeps the full
        previous velocity. Smaller values damp its contribution.

    References
    ----------
    Noel, M. M. (2012). A new gradient based particle swarm optimization
    algorithm for accurate computation of global minimum. Applied Soft
    Computing, 12, 353–359. doi:10.1016/j.asoc.2011.08.037
    """

    OPT_INFO = OptInfo(name="Gradient-based Particle Swarm Optimization", year=2012, difficulty="medium", kind="hybrid")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, local_steps: int = 4, w: float = 1., **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [2, 10000])
        self.local_steps = self.validator.check_int("local_steps", local_steps, [1, 1000])
        self.w = self.validator.check_float("w", w, [0., 1.])
        self.set_parameters(["epoch", "pop_size", "local_steps", "w"])

    def initialize_variables(self):
        require_real(self.problem)

    def _refine(self):
        i = self.get_best_agent(self.personal, self.problem.minmax)[1]
        current = best = self.personal[i]
        grad = gradient(self, current.solution)
        step = 1.
        for _ in range(self.local_steps):
            x = self.correct_solution(current.solution - step * grad)
            delta = x - current.solution
            if not np.any(delta):
                break
            current = self.generate_agent(x)
            if self.compare_target(current.target, best.target, self.problem.minmax):
                best = current
            if np.linalg.norm(delta) <= 1e-3:
                break
            new_grad = gradient(self, x)
            change = new_grad - grad
            if change @ change <= np.finfo(float).eps:
                break
            step = abs(delta @ change) / (change @ change)
            grad = new_grad
        self.personal[i] = best
        self.pop[i] = best.copy()
        return best.solution

    def before_main_loop(self):
        self.personal = [a.copy() for a in self.pop]
        self.velocity = np.zeros((self.pop_size, self.problem.n_dims))
        self.leader = self._refine()

    def evolve(self, epoch):
        x = np.array([a.solution for a in self.pop])
        p = np.array([a.solution for a in self.personal])
        self.velocity = (self.w * self.velocity + self.generator.random(x.shape) * (p - x)
                         + self.generator.random(x.shape) * (self.leader - x))
        self.pop = [self.generate_empty_agent(self.correct_solution(pos)) for pos in x + self.velocity]
        if self.mode == "single":
            for particle in self.pop:
                particle.target = self.get_target(particle.solution)
        self.pop = self.update_target_for_population(self.pop)
        self.personal = self.greedy_selection_population(self.personal, self.pop, self.problem.minmax)
        self.leader = self._refine()
