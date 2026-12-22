#!/usr/bin/env python
# Created by "Ahmet Emin Karkinli" on 21/11/2026
# Github: https://github.com/Aekarkinli
# ------------------------------------------%

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalMDE(Optimizer):
    """
    The original version of: Multi-population based Differential Evolution (MDE)

    Parameters
    ----------
    epoch : int
        Maximum number of iterations (MaxCycle in the paper), in range [1, 100000]. Default is 1000.
    pop_size : int
        Size of the full population A, in range [9, 10000]. It must be a multiple of 3. Default is 90.
        The paper requires ``|A| = 3*N`` and ``|B| = N`` (Eqs. 1 and 4), so ``N = pop_size // 3``.

    Links
    -----
    1. Paper: https://doi.org/10.1007/s00521-022-07969-w

    Note
    ----
    MDE has no hyper-parameters other than ``epoch`` and ``pop_size``. This class follows the equations and
    the pseudocode (Fig. 1) of the paper. In every iteration:

    1. ``N`` distinct agents of A form the sub-population B, and B is evaluated (Eqs. 4-6).
    2. Mutation (Eqs. 10, 11 and 14): ``temp_i = B_r1 + scale * (dx - dy)``. Each ``dx_j`` is taken from ``B_r1`` or
       the best agent of A, and each ``dy_j`` from ``B_i`` or ``B_r1``, with equal probability.
    3. Scale (Eq. 12): ``scale = |kappa - a^b| * c^d`` with ``a ~ U{0, 1}``, ``b ~ U{0..10}``, ``c ~ N(0, 1)``
       and ``d ~ U{0..5}``. One scale is drawn per agent.
    4. Crossover map (Eqs. 8 and 9): ``|alpha - beta^delta| < 0.5`` with ``alpha ~ U{0, 1}`` of shape (N, 1),
       ``beta ~ U(0, 1)`` of shape (N, D) and ``delta ~ U{0..5}`` of shape (N, c). Here ``c = 1`` if
       ``kappa^omega < 0.5`` and ``c = D`` otherwise, with ``omega ~ U{0..5}``.
    5. Trial vectors (Eqs. 7 and 15): ``T = B + map * (temp + noise - B)``. Out-of-bound variables are re-sampled
       uniformly inside [lb, ub].
    6. T is evaluated, replaces B greedily, and B is written back into A (Eqs. 16-18).
    7. Noise for the next iteration (Eq. 13): ``B * 10^phi * (kappa - 0.5)`` with ``phi ~ U{-12..-9}``.

    An iteration therefore costs ``2*N`` function evaluations (B and T).

    Interpretation of the ambiguous notation:

    - **kappa** is given as ``U(0, 1)`` in Table 1, ``U{0, 1}`` in Eq. 12 and ``N(0, 1)`` in Fig. 1 (line 2). The
      definition of Table 1 ("generates a new kappa at each call with uniform distribution") is used everywhere. It is
      also the one stated next to Eqs. 9 and 13, and it suits the ``kappa < 0.5`` tests of Eq. 14. Each use of kappa
      is a new draw: one per agent in Eq. 12, one per iteration in Eq. 9, one per variable for each of ``dx`` and
      ``dy`` in Eq. 14, and one per agent, shared across dimensions, in Eq. 13.
    - **0^0** is 1, so ``a^b = 1`` whenever ``b = 0``.
    - **r(2)** is drawn in Eq. 11 but no equation uses it, so only ``r1 != i`` is drawn here. The distribution of
      ``r1`` is the same.
    - **phi** has no explicit shape in Eq. 13. An independent value is drawn for every element of B, because ``10^phi``
      enters an element-wise product with B and Fig. 1 (line 1) generates a new value at each call.

    The author's MATLAB code uses different update rules. It is available as :class:`DevMDE`.

    References
    ----------
    1. Karkinli, A. E. (2023). Detection of object boundary from point cloud by using
       multi-population based differential evolution algorithm. Neural Computing and
       Applications, 35, 5193-5206. https://doi.org/10.1007/s00521-022-07969-w

    Examples
    --------
    >>> import numpy as np
    >>> from mealpy import FloatVar, MDE
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> problem_dict = {
    >>>     "bounds": FloatVar(lb=(-10.,) * 30, ub=(10.,) * 30, name="delta"),
    >>>     "minmax": "min",
    >>>     "obj_func": objective_function
    >>> }
    >>>
    >>> model = MDE.OriginalMDE(epoch=1000, pop_size=90)
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")
    >>> print(f"Solution: {model.g_best.solution}, Fitness: {model.g_best.target.fitness}")
    """

    OPT_INFO = OptInfo(name="Multi-population based Differential Evolution", year=2023, difficulty="easy", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 90, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 1000
            pop_size (int): size of the full population (3 * sub-population size), a multiple of 3, default = 90
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self._validate_pop_size(pop_size)
        self.set_parameters(["epoch", "pop_size"])
        self.sort_flag = False

    def _validate_pop_size(self, value: int) -> int:
        size = self.validator.check_int("pop_size", value, [9, 10000])
        if size != value or size % 3 != 0:
            raise ValueError(f"'pop_size' must be an integer multiple of 3 (|A| = 3N), but got {value}.")
        return size

    def set_parameters(self, parameters) -> None:
        """Validate the population size before applying any updates from Tuner or the caller."""
        if isinstance(parameters, dict) and "pop_size" in parameters:
            parameters = {**parameters, "pop_size": self._validate_pop_size(parameters["pop_size"])}
        super().set_parameters(parameters)

    def initialize_variables(self):
        self.n_sub = self.pop_size // 3
        self.noise = np.zeros((self.n_sub, self.problem.n_dims))

    def amend_solution(self, solution: np.ndarray) -> np.ndarray:
        """
        Eq. 15: every out-of-bound variable is re-sampled uniformly inside [lb, ub].
        """
        solution = np.array(solution, dtype=float)
        invalid = (solution < self.problem.lb) | (solution > self.problem.ub)
        if np.any(invalid):
            solution[invalid] = self.generator.uniform(self.problem.lb[invalid], self.problem.ub[invalid])
        return solution

    def get_scale__(self) -> float:
        """Eq. 12: scale = |kappa - a^b| * c^d, with 0^0 = 1"""
        kappa = self.generator.random()
        a, b = self.generator.integers(0, 2), self.generator.integers(0, 11)
        c, d = self.generator.standard_normal(), self.generator.integers(0, 6)
        return abs(kappa - a ** b) * c ** d

    def generate_mutant__(self, pos_sub: np.ndarray, pos_best: np.ndarray) -> np.ndarray:
        """Eqs. 10, 11 and 14: the temporary vectors (temp), shape (N, D)"""
        n_sub, n_dims = pos_sub.shape
        pos_mutant = np.empty((n_sub, n_dims))
        for idx in range(n_sub):
            scale = self.get_scale__()
            r1 = self.sample_indexes_exclude_one(self.generator, n_sub, idx, 1)
            dx = np.where(self.generator.random(n_dims) < 0.5, pos_sub[r1], pos_best)
            dy = np.where(self.generator.random(n_dims) < 0.5, pos_sub[idx], pos_sub[r1])
            pos_mutant[idx] = pos_sub[r1] + scale * (dx - dy)
        return pos_mutant

    def generate_crossover_map__(self, n_sub: int, n_dims: int) -> np.ndarray:
        """Eqs. 8 and 9: the binary crossover control matrix (map), shape (N, D)"""
        cc = 1 if self.generator.random() ** self.generator.integers(0, 6) < 0.5 else n_dims
        alpha = self.generator.integers(0, 2, (n_sub, 1))
        beta = self.generator.random((n_sub, n_dims))
        delta = self.generator.integers(0, 6, (n_sub, cc))
        return np.abs(alpha - beta ** delta) < 0.5

    def generate_trial__(self, pos_sub: np.ndarray, pos_best: np.ndarray) -> np.ndarray:
        """
        Eq. 7: generate the trial vectors of the sub-population.

        Args:
            pos_sub (np.ndarray): positions of the sub-population B, shape (N, D)
            pos_best (np.ndarray): position of the best agent in the full population A

        Returns:
            np.ndarray: trial positions before the boundary control, shape (N, D)
        """
        pos_mutant = self.generate_mutant__(pos_sub, pos_best)
        cmap = self.generate_crossover_map__(*pos_sub.shape)
        return pos_sub + cmap * (pos_mutant + self.noise - pos_sub)

    def generate_noise__(self, pos_sub: np.ndarray) -> np.ndarray:
        """Eq. 13: the noise added to the trial vectors of the next iteration, shape (N, D)"""
        phi = self.generator.integers(-12, -8, pos_sub.shape)
        return pos_sub * 10.0 ** phi * (self.generator.random((len(pos_sub), 1)) - 0.5)

    def evaluate__(self, pop):
        """Evaluate every agent of pop. Each objective call is counted once in nfe_counter."""
        if self.mode in self.AVAILABLE_MODES:
            return self.update_target_for_population(pop)
        for agent in pop:
            agent.target = self.get_target(agent.solution)
        return pop

    def evaluate_sub_population__(self, pop_sub):
        """Eq. 6 and Fig. 1 (line 14): the sub-population B is evaluated in every iteration"""
        return self.evaluate__(pop_sub)

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        best_agent, _ = self.get_best_agent(self.pop, self.problem.minmax)
        # Select the sub-population B (N distinct agents of A), Eqs. 4-6
        idx_sub = self.generator.permutation(self.pop_size)[:self.n_sub]
        pop_sub = self.evaluate_sub_population__([self.pop[idx] for idx in idx_sub])
        # Float buffer: starting_solutions may hold integers, which would truncate the mutation
        pos_sub = np.array([agent.solution for agent in pop_sub], dtype=float)
        pos_trial = self.generate_trial__(pos_sub, best_agent.solution)
        pop_new = self.evaluate__([self.generate_empty_agent(self.correct_solution(pos)) for pos in pos_trial])
        # Greedy selection inside B, then write B back into A, Eqs. 17-18
        pop_sub = self.greedy_selection_population(pop_sub, pop_new, self.problem.minmax)
        for jdx, idx in enumerate(idx_sub):
            self.pop[idx] = pop_sub[jdx]
        # Noise term for the next iteration, computed from the updated B
        self.noise = self.generate_noise__(np.array([agent.solution for agent in pop_sub], dtype=float))


class DevMDE(OriginalMDE):
    """
    The MATLAB version of: Multi-population based Differential Evolution (MDE)

    Parameters
    ----------
    epoch : int
        Maximum number of iterations, in range [1, 100000]. Default is 1000.
    pop_size : int
        Size of the full population A, in range [9, 10000]. It must be a multiple of 3. Default is 90.

    Links
    -----
    1. Matlab code: https://github.com/Aekarkinli/Multi-Population-based-Differential-Evolution-Algorithm

    Note
    ----
    This class follows the update rules of the author's MATLAB code (``algo_MDE.m``). They differ from the equations
    of the paper, which are implemented in :class:`OriginalMDE`, as follows:

    - Mutation: ``temp_i = B_r2 + scale * (dx - dy)`` with ``r1 != r2 != i``. ``dx_j`` is taken from ``B_r1`` or the best
      agent, and ``dy_j`` from ``B_i`` or ``B_r2``.
    - Scale: ``|a - u^b| * z^d`` with ``a ~ U{0, 1}``, ``u ~ U(0, 1)``, ``b ~ U{1..10}``, ``z ~ N(0, 1)`` and
      ``d ~ U{1..5}``. The base of the first power is continuous, and no exponent is zero.
    - Crossover map: ``alpha`` has shape (N, c) instead of (N, 1), and the exponents are drawn from ``U{1..5}``.
    - B is not evaluated again, because the fitness values of A are kept. An iteration costs ``N`` function
      evaluations instead of ``2*N``. This assumes a deterministic objective function.

    Examples
    --------
    >>> import numpy as np
    >>> from mealpy import FloatVar, MDE
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> problem_dict = {
    >>>     "bounds": FloatVar(lb=(-10.,) * 30, ub=(10.,) * 30, name="delta"),
    >>>     "minmax": "min",
    >>>     "obj_func": objective_function
    >>> }
    >>>
    >>> model = MDE.DevMDE(epoch=1000, pop_size=90)
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")
    >>> print(f"Solution: {model.g_best.solution}, Fitness: {model.g_best.target.fitness}")
    """

    OPT_INFO = OptInfo(name="Multi-population based Differential Evolution (Dev)", year=2023, difficulty="easy", kind="developed")

    def get_scale__(self) -> float:
        """scale = |a - u^b| * z^d"""
        return abs(self.generator.integers(0, 2) - self.generator.random() ** self.generator.integers(1, 11)) * \
            self.generator.standard_normal() ** self.generator.integers(1, 6)

    def generate_mutant__(self, pos_sub: np.ndarray, pos_best: np.ndarray) -> np.ndarray:
        """The temporary vectors, with B_r2 as the base vector and as the second option of dy"""
        n_sub, n_dims = pos_sub.shape
        pos_mutant = np.empty((n_sub, n_dims))
        for idx in range(n_sub):
            scale = self.get_scale__()
            r1, r2 = self.sample_indexes_exclude_one(self.generator, n_sub, idx, 2)
            dx = np.where(self.generator.random(n_dims) < 0.5, pos_sub[r1], pos_best)
            dy = np.where(self.generator.random(n_dims) < 0.5, pos_sub[idx], pos_sub[r2])
            pos_mutant[idx] = pos_sub[r2] + scale * (dx - dy)
        return pos_mutant

    def generate_crossover_map__(self, n_sub: int, n_dims: int) -> np.ndarray:
        """The binary crossover control matrix, with alpha of shape (N, c)"""
        cc = 1 if self.generator.random() ** self.generator.integers(1, 6) < 0.5 else n_dims
        alpha = self.generator.integers(0, 2, (n_sub, cc))
        beta = self.generator.random((n_sub, n_dims))
        delta = self.generator.integers(1, 6, (n_sub, cc))
        return np.abs(alpha - beta ** delta) < 0.5

    def evaluate_sub_population__(self, pop_sub):
        """The MATLAB code reuses the known fitness values of B"""
        return pop_sub
