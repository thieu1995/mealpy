"""Multifactorial evolution with fixed or learned inter-task mating rates."""

from itertools import combinations
import numpy as np
from scipy.optimize import minimize_scalar

from mealpy.optimizer import Optimizer
from mealpy.utils.agent import Agent
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.problem import Problem
from mealpy.utils.real_operators import polynomial_mutation, sbx
from mealpy.utils.space import BinaryVar, BoolVar, IntegerVar, StringVar


class OriginalMFEA(Optimizer):
    """
    Multifactorial Evolutionary Algorithm (Gupta, Ong and Feng, 2016).

    Call ``solve([problem_a, problem_b, ...])`` to obtain the best Agent for
    each task in input order. Fitness values are compared only within a
    task. A shared random-key chromosome enables transfer between tasks
    of different dimensionality. Each child inherits one parental skill.
    The standard population and history track task zero. Inspect
    ``subpopulations`` and ``task_history`` for all tasks.

    Parameters
    ----------
    epoch, pop_size : int
        Number of generations and number of individuals **per task**.
    rmp : float
        Random mating probability between different skills, in [0, 1].

    References
    ----------
    Gupta, A., Ong, Y.-S. and Feng, L. (2016). Multifactorial evolution
    toward evolutionary multitasking. IEEE Transactions on Evolutionary
    Computation, 20, 343–357.
    """

    OPT_INFO = OptInfo(name="Multifactorial Evolutionary Algorithm", year=2016, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, rmp: float = 0.3, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.rmp = self.validator.check_float("rmp", rmp, [0, 1])
        self.set_parameters(["epoch", "pop_size", "rmp"])
        self.is_parallelizable = False

    def solve(self, problem=None, mode="single", n_workers=None, termination=None, starting_solutions=None, seed=None):
        """Solve a sequence of tasks. Optional starts are unit chromosomes per task."""
        if not isinstance(problem, (list, tuple)) or len(problem) < 2:
            raise ValueError("MFEA requires a sequence of at least two problems.")
        self.tasks = [Problem(**task) if isinstance(task, dict) else task for task in problem]
        if not all(isinstance(task, Problem) for task in self.tasks):
            raise ValueError("Each MFEA task must be a Problem or problem dictionary.")
        for task in self.tasks[1:]:
            task.set_seed(seed)
        super().solve(self.tasks[0], mode, n_workers, termination, starting_solutions, seed)
        return [pop[0].copy() for pop in self.subpopulations]

    def _evaluate(self, chromosome, skill):
        task = self.tasks[skill]
        x = task.lb + chromosome[:task.n_dims] * (task.ub - task.lb)
        start = 0
        for var in task.bounds:
            part = slice(start, start + var.n_vars)
            if isinstance(var, IntegerVar):
                x[part] = var.round(x[part])
            elif isinstance(var, (BinaryVar, BoolVar, StringVar)):
                x[part] = np.floor(x[part])
            start += var.n_vars
        x = task.correct_solution(x)
        self.nfe_counter += 1
        return Agent(x, task.get_target(x), chromosome=chromosome.copy(), skill=skill)

    def before_initialization(self, starting_solutions=None):
        d = max(task.n_dims for task in self.tasks)
        shape = (len(self.tasks), self.pop_size, d)
        starts = self.generator.random(shape) if starting_solutions is None else np.asarray(starting_solutions, dtype=float)
        if starts.shape != shape or not np.all((starts >= 0) & (starts <= 1)):
            raise ValueError(f"starting_solutions must contain chromosomes in [0, 1] with shape {shape}.")
        self.task_history = []
        self.subpopulations = []
        for i, task in enumerate(self.tasks):
            pop = [self._evaluate(row, i) for row in starts[i]]
            self.subpopulations.append(self.get_sorted_population(pop, task.minmax)[0])
        self.pop = self.subpopulations[0]

    def _mating_rates(self):
        rates = np.full((len(self.tasks), len(self.tasks)), self.rmp)
        np.fill_diagonal(rates, 1.)
        return rates

    def _separate_child(self, parent, parents):
        return parent.chromosome

    def _mate(self, a, b, parents):
        if self.generator.random() < self.rmp_matrix[a.skill, b.skill]:
            return sbx(self.generator, a.chromosome, b.chromosome, swap=a.skill == b.skill)
        return self._separate_child(a, parents), self._separate_child(b, parents)

    def evolve(self, epoch):
        self.rmp_matrix = self._mating_rates()
        parents = [pop[:self.pop_size // 2] for pop in self.subpopulations]
        pool = [a for group in parents for a in group]
        self.generator.shuffle(pool)
        children = [[] for _ in self.tasks]
        for i in range(0, len(pool), 2):
            a, b = pool[i], pool[(i + 1) % len(pool)]
            # A final unpaired parent borrows a partner without giving the
            # first skill in the shuffled pool a second child.
            for parent, genes in zip(pool[i:i + 2], self._mate(a, b, parents)):
                child = self._evaluate(polynomial_mutation(self.generator, genes), parent.skill)
                children[parent.skill].append(child)
        for i, task in enumerate(self.tasks):
            combined = self.subpopulations[i] + children[i]
            self.subpopulations[i] = self.get_sorted_and_trimmed_population(combined, self.pop_size, task.minmax)
        self.task_history.append([pop[0].target.fitness for pop in self.subpopulations])
        self.pop = self.subpopulations[0]


class OriginalMFEAII(OriginalMFEA):
    """
    Multifactorial Evolutionary Algorithm II (Bali et al., 2020).

    Estimate the symmetric random mating probability matrix at each
    generation by maximizing pairwise mixture likelihoods. Rejected
    inter-task pairings recombine with same-skill parents. See OriginalMFEA
    for the task interface, chromosome format and per-task population size.

    References
    ----------
    Bali, K. K. et al. (2020). Multifactorial evolutionary algorithm with
    online transfer parameter estimation, MFEA-II. IEEE Transactions on
    Evolutionary Computation, 24, 69–83.
    """

    OPT_INFO = OptInfo(name="Multifactorial Evolutionary Algorithm II", year=2020, difficulty="hard", kind="variant")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        self.set_parameters(["epoch", "pop_size"])

    def _separate_child(self, parent, parents):
        group = parents[parent.skill]
        partner = group[self.generator.integers(len(group))]
        return sbx(self.generator, parent.chromosome, partner.chromosome)[0]

    def _mating_rates(self):
        data = [np.array([a.chromosome for a in pop]) for pop in self.subpopulations]
        models = []
        for samples in data:
            noise = self.generator.random((len(samples) // 10, samples.shape[1]))
            fit = np.vstack((samples, noise))
            models.append((fit.mean(axis=0), np.maximum(fit.std(axis=0, ddof=1), self.EPSILON)))

        def log_density(samples, model, dims):
            mean, std = model
            z = (samples[:, :dims] - mean[:dims]) / std[:dims]
            return -0.5 * np.sum(z ** 2, axis=1) - np.log(std[:dims]).sum()

        count = len(data)
        rates = np.eye(count)
        for i, j in combinations(range(count), 2):
            dims = min(self.tasks[i].n_dims, self.tasks[j].n_dims)
            # The constant part of the log likelihood cancels. Work in log
            # space so products of densities cannot underflow in large tasks.
            ratios = np.concatenate([log_density(data[a], models[b], dims) - log_density(data[a], models[a], dims)
                                     for a, b in ((i, j), (j, i))])

            def loss(rate):
                weight = 0.5 * (count - 1) * rate / count
                return -np.logaddexp(np.log1p(-weight), np.log(weight) + ratios).sum()

            estimate = minimize_scalar(loss, bounds=(0., 1.), method="bounded").x
            rates[i, j] = rates[j, i] = np.clip(estimate + self.generator.normal(0, 0.01), 0, 1)
        return rates
