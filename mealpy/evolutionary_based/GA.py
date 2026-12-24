#!/usr/bin/env python
# Created by "Thieu" at 09:33, 16/03/2020 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class BaseGA(Optimizer):
    """
    The original version of: Genetic Algorithm (GA)

    Parameters
    ----------
    epoch : int
        Maximum number of iterations, in range [1, 100000]. Default is 10000.
    pop_size : int
        Number of population size, in range [5, 10000]. Default is 100.
    pc : float
        Cross-over probability, in range (0.0, 1.0). Default is 0.95.
    pm : float
        Mutation probability, in range (0.0, 1.0). Default is 0.025.
    selection : str, optional
        Selection method, in ["tournament", "random", "roulette"]. Default is "tournament".
    k_way : float, optional
        Set it when use "tournament" selection, in range (0.0, 1.0). Default is 0.2.
    crossover : str, optional
        Crossover method, in ["one_point", "multi_points", "uniform", "arithmetic"]. Default is "uniform".
    mutation_multipoints : bool, optional
        Effect on mutation process. Default is True.
    mutation : str, optional
        Mutation method, can be ["flip", "swap"] for multipoints and ["flip", "swap", "scramble", "inversion"] for one-point. Default is "flip".

    Links
    -----
    1. https://www.tutorialspoint.com/genetic_algorithms/genetic_algorithms_quick_guide.htm
    2. https://www.analyticsvidhya.com/blog/2017/07/introduction-to-genetic-algorithm/

    References
    ~~~~~~~~~~
    1. Whitley, D., 1994. A genetic algorithm tutorial. Statistics and computing, 4(2), pp.65-85.
       https://doi.org/10.1007/BF00175354

    Examples
    ~~~~~~~~
    >>> import numpy as np
    >>> from mealpy import FloatVar, GA
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> problem_dict = {
    >>>     "bounds": FloatVar(lb=(-10.,) * 30, ub=(10.,) * 30, name="delta"),
    >>>     "obj_func": objective_function,
    >>>     "minmax": "min",
    >>> }
    >>>
    >>> model = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05)
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")
    >>> print(f"Solution: {model.g_best.solution}, Fitness: {model.g_best.target.fitness}")
    >>>
    >>> model2 = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, selection="tournament", k_way=0.4, crossover="multi_points")
    >>>
    >>> model3 = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, crossover="one_point", mutation="scramble")
    >>>
    >>> model4 = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, crossover="arithmetic", mutation_multipoints=True, mutation="swap")
    >>>
    >>> model5 = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, selection="roulette", crossover="multi_points")
    >>>
    >>> model6 = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, selection="random", mutation="inversion")
    >>>
    >>> model7 = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, crossover="arithmetic", mutation="flip")
    """

    OPT_INFO = OptInfo(name="Genetic Algorithm", year=1992, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 10000, pop_size: int = 100, pc: float = 0.95, pm: float = 0.025, **kwargs: object) -> None:
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            pc: cross-over probability, default = 0.95
            pm: mutation probability, default = 0.025
            selection (str): Optional, can be ["roulette", "tournament", "random"], default = "tournament"
            k_way (float): Optional, set it when use "tournament" selection, default = 0.2
            crossover (str): Optional, can be ["one_point", "multi_points", "uniform", "arithmetic"], default = "uniform"
            mutation_multipoints (bool): Optional, True or False, effect on mutation process, default = False
            mutation (str): Optional, can be ["flip", "swap"] for multipoints and can be ["flip", "swap", "scramble", "inversion"] for one-point, default="flip"
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.pc = self.validator.check_float("pc", pc, (0, 1.0))
        self.pm = self.validator.check_float("pm", pm, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "pc", "pm"])
        self.sort_flag = False
        self.selection = "tournament"
        self.k_way = 0.2
        self.crossover = "uniform"
        self.mutation = "flip"
        self.mutation_multipoints = True

        if "selection" in kwargs:
            self.selection = self.validator.check_str("selection", kwargs["selection"], ["tournament", "random", "roulette"])
        if "k_way" in kwargs:
            self.k_way = self.validator.check_float("k_way", kwargs["k_way"], (0, 1.0))
        if "crossover" in kwargs:
            self.crossover = self.validator.check_str("crossover", kwargs["crossover"], ["one_point", "multi_points", "uniform", "arithmetic"])
        if "mutation_multipoints" in kwargs:
            self.mutation_multipoints = self.validator.check_bool("mutation_multipoints", kwargs["mutation_multipoints"])
        if self.mutation_multipoints:
            if "mutation" in kwargs:
                self.mutation = self.validator.check_str("mutation", kwargs["mutation"], ["flip", "swap"])
        else:
            if "mutation" in kwargs:
                self.mutation = self.validator.check_str("mutation", kwargs["mutation"], ["flip", "swap", "scramble", "inversion"])

    def get_two_indexes_roulette__(self, list_fitness):
        """
        Select two different parents with the roulette wheel. The second one is selected from the remaining solutions.
        If these all have the same fitness (so nobody has a positive weight), each of them has the same chance.

        Args:
            list_fitness (np.array): list of fitness values.

        Returns:
            tuple: The indexes of dad and mom
        """
        id_c1 = self.get_index_roulette_wheel_selection(list_fitness)
        id_c2 = self.get_index_roulette_wheel_selection(np.delete(list_fitness, id_c1))
        if id_c2 >= id_c1:      # The indexes after dad moved down by one
            id_c2 += 1
        return id_c1, id_c2

    def selection_process__(self, list_fitness):
        """
        Note
        ----
        + https://www.tutorialspoint.com/genetic_algorithms/genetic_algorithms_parent_selection.htm
        + Default selection strategy is Tournament with k% = 0.2.
        + Other strategy like "roulette" and "random" can be selected via Optional parameter "selection"

        Args:
            list_fitness (np.array): list of fitness values.

        Returns:
            list: The position of dad and mom
        """
        if self.selection == "roulette":
            id_c1, id_c2 = self.get_two_indexes_roulette__(list_fitness)
        elif self.selection == "random":
            id_c1, id_c2 = self.generator.choice(range(self.pop_size), 2, replace=False)
        else:   ## tournament
            id_c1, id_c2 = self.get_index_kway_tournament_selection(self.pop, k_way=self.k_way, output=2)
        return self.pop[id_c1].solution.copy(), self.pop[id_c2].solution.copy()

    def selection_process_00__(self, pop_selected):
        """
        Note
        ----
        + https://www.tutorialspoint.com/genetic_algorithms/genetic_algorithms_parent_selection.htm
        + Default selection strategy is Tournament with k% = 0.2.
        + Other strategy like "roulette" and "random" can be selected via Optional parameter "selection"

        Args:
            pop_selected (np.array): a population that will be selected

        Returns:
            list: The position of dad and mom
        """
        if self.selection == "roulette":
            list_fitness = np.array([agent.target.fitness for agent in pop_selected])
            id_c1, id_c2 = self.get_two_indexes_roulette__(list_fitness)
        elif self.selection == "random":
            id_c1, id_c2 = self.generator.choice(range(len(pop_selected)), 2, replace=False)
        else:   ## tournament
            id_c1, id_c2 = self.get_index_kway_tournament_selection(pop_selected, k_way=self.k_way, output=2)
        return pop_selected[id_c1].solution.copy(), pop_selected[id_c2].solution.copy()

    def selection_process_01__(self, pop_dad, pop_mom):
        """
        Note
        ----
        + https://www.tutorialspoint.com/genetic_algorithms/genetic_algorithms_parent_selection.htm
        + Default selection strategy is Tournament with k% = 0.2.
        + Other strategy like "roulette" and "random" can be selected via Optional parameter "selection"

        Returns:
            list: The position of dad and mom
        """
        if self.selection == "roulette":
            list_fit_dad = np.array([agent.target.fitness for agent in pop_dad])
            list_fit_mom = np.array([agent.target.fitness for agent in pop_mom])
            id_c1 = self.get_index_roulette_wheel_selection(list_fit_dad)
            id_c2 = self.get_index_roulette_wheel_selection(list_fit_mom)
        elif self.selection == "random":
            id_c1 = self.generator.choice(range(len(pop_dad)))
            id_c2 = self.generator.choice(range(len(pop_mom)))
        else:   ## tournament
            id_c1 = self.get_index_kway_tournament_selection(pop_dad, k_way=self.k_way, output=1)[0]
            id_c2 = self.get_index_kway_tournament_selection(pop_mom, k_way=self.k_way, output=1)[0]
        return pop_dad[id_c1].solution.copy(), pop_mom[id_c2].solution.copy()

    def crossover_process__(self, dad, mom):
        """
        Note
        ----
        + https://www.tutorialspoint.com/genetic_algorithms/genetic_algorithms_crossover.htm
        + Default crossover strategy is "uniform"
        + Other strategy like "arithmetic", "one_point", "multi_points" can be selected via parameter: crossover
        + "one_point" and "multi_points" cut between two coordinates, so there are n_dims - 1 possible cuts.
            + With 2 dimensions there is only one cut, so "multi_points" does the same as "one_point"
            + With 1 dimension there is no cut, so both return copies of the parents

        Args:
            dad (np.array): The position of dad
            mom (np.array): The position of mom

        Returns:
            list: The position of child 1 and child 2
        """
        n_dims = self.problem.n_dims
        if self.crossover == "arithmetic":
            w1, w2 = self.crossover_arithmetic(dad, mom)
        elif self.crossover in ["one_point", "multi_points"] and n_dims == 1:
            w1, w2 = dad.copy(), mom.copy()
        elif self.crossover == "one_point" or (self.crossover == "multi_points" and n_dims == 2):
            cut = self.generator.integers(1, n_dims)
            w1 = np.concatenate([dad[:cut], mom[cut:]])
            w2 = np.concatenate([mom[:cut], dad[cut:]])
        elif self.crossover == "multi_points":
            idxs = self.generator.choice(range(1, n_dims), 2, replace=False)
            cut1, cut2 = np.min(idxs), np.max(idxs)
            w1 = np.concatenate([dad[:cut1], mom[cut1:cut2], dad[cut2:]])
            w2 = np.concatenate([mom[:cut1], dad[cut1:cut2], mom[cut2:]])
        else:           # uniform
            flip = self.generator.integers(0, 2, n_dims)
            w1 = dad * flip + mom * (1 - flip)
            w2 = mom * flip + dad * (1 - flip)
        return w1, w2

    def mutation_process__(self, child):
        """
        Note
        ----
        + https://www.tutorialspoint.com/genetic_algorithms/genetic_algorithms_mutation.htm
        + There are 2 strategies that effects by the mutation probability: Mutated on single point or the whole vector.
            + Multiple points (whole vector) has 2 strategies selected via parameter: mutation
                + flip --> (default in this case) should set the pm small such as: [0.01 -> 0.2]
                + swap --> should set the pm small such as: [0.01 -> 0.2]
            + Single point has 4 strategies:
                + flip --> should set the pm large such as: [0.5 -> 0.9]
                + swap --> same as flip: pm in range [0.5 -> 0.9]
                + scramble --> should set the pm small enough such as: [0.4 -> 0.6]
                + inversion --> like scramble [0.4 -> 0.6]
        + With 1 dimension, "swap", "scramble" and "inversion" have nothing to change and return the child as it is.

        Args:
            child (np.array): The position of the child

        Returns:
            np.array: The mutated vector of the child
        """
        if self.problem.n_dims == 1 and self.mutation != "flip":
            return child
        if self.mutation_multipoints:
            if self.mutation == "swap":
                for idx in range(self.problem.n_dims):
                    idx_swap = self.generator.choice(list(set(range(0, self.problem.n_dims)) - {idx}))
                    child[idx], child[idx_swap] = child[idx_swap], child[idx]
                    return child
            else:       # "flip"
                mutation_child = self.problem.generate_solution()
                flag_child = self.generator.uniform(0, 1, self.problem.n_dims) < self.pm
                return np.where(flag_child, mutation_child, child)
        else:
            if self.mutation == "swap":
                idx1, idx2 = self.generator.choice(range(0, self.problem.n_dims), 2, replace=False)
                child[idx1], child[idx2] = child[idx2], child[idx1]
                return child
            elif self.mutation == "inversion":
                # Sort the cuts: an unsorted pair makes child[cut1:cut2] empty,
                # so the mutation silently did nothing about half the time.
                cut1, cut2 = sorted(self.generator.choice(range(0, self.problem.n_dims), 2, replace=False))
                temp = child[cut1:cut2]
                temp = temp[::-1]
                child[cut1:cut2] = temp
                return child
            elif self.mutation == "scramble":
                # Sort the cuts: an unsorted pair makes child[cut1:cut2] empty,
                # so the mutation silently did nothing about half the time.
                cut1, cut2 = sorted(self.generator.choice(range(0, self.problem.n_dims), 2, replace=False))
                temp = child[cut1:cut2]
                self.generator.shuffle(temp)
                child[cut1:cut2] = temp
                return child
            else:   # "flip"
                idx = self.generator.integers(0, self.problem.n_dims)
                child[idx] = self.generator.uniform(self.problem.lb[idx], self.problem.ub[idx])
                return child

    def survivor_process__(self, pop, pop_child):
        """
        The current survivor process is select the worst solution out of k-way solutions (tournament selection) and
        compare with child solutions. The better solution will be kept for the next generation.

        Args:
            pop: The old population
            pop_child: The new population

        Returns:
            The new population
        """
        pop_new = []
        for idx in range(0, self.pop_size):
            id_child = self.get_index_kway_tournament_selection(pop, k_way=0.1, output=1, reverse=True)[0]
            pop_new.append(self.get_better_agent(pop_child[idx], pop[id_child], self.problem.minmax))
        return pop_new

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        list_fitness = np.array([agent.target.fitness for agent in self.pop])
        pop_new = []
        for i in range(0, self.pop_size, 2):
            ### Selection
            child1, child2 = self.selection_process__(list_fitness)

            ### Crossover
            if self.generator.random() < self.pc:
                child1, child2 = self.crossover_process__(child1, child2)

            ### Mutation
            child1 = self.mutation_process__(child1)
            child2 = self.mutation_process__(child2)

            child1 = self.correct_solution(child1)
            child2 = self.correct_solution(child2)

            # With an odd population there is only one place left for the last pair.
            for child in [child1, child2][:self.pop_size - i]:
                agent = self.generate_empty_agent(child)
                if self.mode not in self.AVAILABLE_MODES:
                    agent.target = self.get_target(child)
                pop_new.append(agent)
        if self.mode in self.AVAILABLE_MODES:
            pop_new = self.update_target_for_population(pop_new)
        ### Survivor Selection
        self.pop = self.survivor_process__(self.pop, pop_new)


class SingleGA(BaseGA):
    """
    The developed single-point mutation of: Genetic Algorithm (GA)

    Parameters
    ----------
    epoch : int
        Maximum number of iterations, in range [1, 100000]. Default is 10000.
    pop_size : int
        Number of population size, in range [5, 10000]. Default is 100.
    pc : float
        Cross-over probability, in range [0.7, 0.95]. Default is 0.95.
    pm : float
        Mutation probability, in range [0.01, 0.2]. Default is 0.025.
    selection : str
        Selection method, in ["roulette", "tournament", "random"]. Default is "tournament".
    crossover : str
        Crossover method, in ["one_point", "multi_points", "uniform", "arithmetic"]. Default is "uniform".
    mutation : str
        Mutation method, in ["flip", "swap", "scramble", "inversion"] for one-point.
    k_way : float
        Set it when use "tournament" selection. Default is 0.2.

    Examples
    ~~~~~~~~
    >>> import numpy as np
    >>> from mealpy import FloatVar, GA
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> problem_dict = {
    >>>     "bounds": FloatVar(lb=(-10.,) * 30, ub=(10.,) * 30, name="delta"),
    >>>     "obj_func": objective_function,
    >>>     "minmax": "min",
    >>> }
    >>>
    >>> model = GA.SingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, selection = "roulette", crossover = "uniform", mutation = "swap")
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")
    >>> print(f"Solution: {model.g_best.solution}, Fitness: {model.g_best.target.fitness}")
    >>>
    >>> model2 = GA.SingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, selection="tournament", k_way=0.4, crossover="multi_points")
    >>>
    >>> model3 = GA.SingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, crossover="one_point", mutation="scramble")
    >>>
    >>> model4 = GA.SingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, crossover="arithmetic", mutation="swap")
    >>>
    >>> model5 = GA.SingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, selection="roulette", crossover="multi_points")
    >>>
    >>> model6 = GA.SingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, selection="random", mutation="inversion")
    >>>
    >>> model7 = GA.SingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, crossover="arithmetic", mutation="flip")
    """

    OPT_INFO = OptInfo(name="Single Point Mutation Genetic Algorithm (Dev)", difficulty="medium", kind="developed")

    def __init__(self, epoch: int = 10000, pop_size: int = 100, pc: float = 0.95, pm: float = 0.8, selection: str = "roulette",
                 crossover: str = "uniform", mutation: str = "swap", k_way: float = 0.2, **kwargs: object) -> None:
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            pc: cross-over probability, default = 0.95
            pm: mutation probability, default = 0.8
            selection: Optional, can be ["roulette", "tournament", "random"], default = "tournament"
            crossover: Optional, can be ["one_point", "multi_points", "uniform", "arithmetic"], default = "uniform"
            mutation: Optional, can be ["flip", "swap", "scramble", "inversion"], default="flip"
            k_way: Optional, set it when use "tournament" selection, default = 0.2
        """
        super().__init__(epoch, pop_size, pc, pm, **kwargs)
        self.selection = self.validator.check_str("selection", selection, ["tournament", "random", "roulette"])
        self.crossover = self.validator.check_str("crossover", crossover, ["one_point", "multi_points", "uniform", "arithmetic"])
        self.mutation = self.validator.check_str("mutation", mutation, ["flip", "swap", "scramble", "inversion"])
        self.k_way = self.validator.check_float("k_way", k_way, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "pc", "pm", "selection", "crossover", "mutation", "k_way"])
        self.sort_flag = False

    def mutation_process__(self, child):
        """
        + https://www.tutorialspoint.com/genetic_algorithms/genetic_algorithms_mutation.htm
        + The mutation process is effected by parameter: pm
            + flip --> should set the pm large such as: [0.5 -> 0.9]
            + swap --> same as flip: pm in range [0.5 -> 0.9]
            + scramble --> should set the pm small enough such as: [0.4 -> 0.6]
            + inversion --> like scramble [0.4 -> 0.6]
        + With 1 dimension, "swap", "scramble" and "inversion" have nothing to change and return the child as it is.

        Args:
            child (np.array): The position of the child

        Returns:
            np.array: The mutated vector of the child
        """
        # Without crossover the child still points to a selected parent's solution.
        child = child.copy()
        if self.problem.n_dims == 1 and self.mutation != "flip":
            return child
        if self.mutation == "swap":
            idx1, idx2 = self.generator.choice(range(0, self.problem.n_dims), 2, replace=False)
            child[idx1], child[idx2] = child[idx2], child[idx1]
            return child
        elif self.mutation == "inversion":
            # Sort the cuts: an unsorted pair makes child[cut1:cut2] empty,
            # so the mutation silently did nothing about half the time.
            cut1, cut2 = sorted(self.generator.choice(range(0, self.problem.n_dims), 2, replace=False))
            temp = child[cut1:cut2]
            temp = temp[::-1]
            child[cut1:cut2] = temp
            return child
        elif self.mutation == "scramble":
            # Sort the cuts: an unsorted pair makes child[cut1:cut2] empty,
            # so the mutation silently did nothing about half the time.
            cut1, cut2 = sorted(self.generator.choice(range(0, self.problem.n_dims), 2, replace=False))
            temp = child[cut1:cut2]
            self.generator.shuffle(temp)
            child[cut1:cut2] = temp
            return child
        else:   # "flip"
            idx = self.generator.integers(0, self.problem.n_dims)
            child[idx] = self.generator.uniform(self.problem.lb[idx], self.problem.ub[idx])
            return child


class EliteSingleGA(SingleGA):
    """
    The developed elite single-point mutation of: Genetic Algorithm (GA)

    Parameters
    ----------
    epoch : int
        Maximum number of iterations, in range [1, 100000]. Default is 10000.
    pop_size : int
        Population size, which equals elite_group (elite_best + elite_worst) + non_elite_group. Default is 100.
    pc : float
        Cross-over probability, in range [0.7, 0.95]. Default is 0.95.
    pm : float
        Mutation probability, in range [0.01, 0.2]. Default is 0.025.
    selection : str
        Selection method, in ["roulette", "tournament", "random"]. Default is "tournament".
    crossover : str
        Crossover method, in ["one_point", "multi_points", "uniform", "arithmetic"]. Default is "uniform".
    mutation : str
        Mutation method, in ["flip", "swap", "scramble", "inversion"] for one-point.
    k_way : float
        Set it when use "tournament" selection. Default is 0.2.
    elite_best : float or int
        Percentage of the best in elite group (float), or the number of best elite (int). Default is 0.1.
    elite_worst : float or int
        Percentage of the worst in elite group (float), or the number of worst elite (int). Default is 0.3.
    strategy : int
        Selection strategy, can be 0 or 1. If 0, the selection selects parents from (elite_worst + non_elite_group).
        Else, the selection will select dad from elite_worst and mom from non_elite_group.

    Note
    ----
    This implementation is inspired from this article https://www.baeldung.com/cs/elitism-in-evolutionary-algorithms

    Examples
    ~~~~~~~~
    >>> import numpy as np
    >>> from mealpy import FloatVar, GA
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> problem_dict = {
    >>>     "bounds": FloatVar(lb=(-10.,) * 30, ub=(10.,) * 30, name="delta"),
    >>>     "obj_func": objective_function,
    >>>     "minmax": "min",
    >>> }
    >>>
    >>> model = GA.EliteSingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, selection = "roulette", crossover = "uniform",
    >>>                         mutation = "swap", elite_best = 0.1, elite_worst = 0.3, strategy = 0)
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")
    >>> print(f"Solution: {model.g_best.solution}, Fitness: {model.g_best.target.fitness}")
    >>>
    >>> model2 = GA.EliteSingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, selection="tournament", k_way=0.4, crossover="multi_points")
    >>>
    >>> model3 = GA.EliteSingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, crossover="one_point", mutation="scramble")
    >>>
    >>> model4 = GA.EliteSingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, crossover="arithmetic", mutation="swap")
    >>>
    >>> model5 = GA.EliteSingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, selection="roulette", crossover="multi_points")
    >>>
    >>> model6 = GA.EliteSingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, selection="random", mutation="inversion")
    >>>
    >>> model7 = GA.EliteSingleGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, crossover="arithmetic", mutation="flip")
    """

    OPT_INFO = OptInfo(name="Elite Single Point Mutation Genetic Algorithm (Dev)", difficulty="medium", kind="developed")

    def __init__(self, epoch=10000, pop_size=100, pc=0.95, pm=0.8, selection="roulette",
                 crossover="uniform", mutation="swap", k_way=0.2,
                 elite_best=0.1, elite_worst=0.3, strategy=0, **kwargs):
        super().__init__(epoch, pop_size, pc, pm, selection, crossover, mutation, k_way, **kwargs)
        self.elite_best = self.validator.check_is_int_and_float("elite_best", elite_best, [1, int(self.pop_size / 2)-1], (0, 0.5))
        self.n_elite_best = int(self.elite_best * self.pop_size) if self.elite_best < 1 else self.elite_best
        if self.n_elite_best < 1:
            self.n_elite_best = 1

        self.elite_worst = self.validator.check_is_int_and_float("elite_worst", elite_worst, [1, int(self.pop_size / 2)-1], (0, 0.5))
        self.n_elite_worst = int(self.elite_worst * self.pop_size) if self.elite_worst < 1 else self.elite_worst
        if self.n_elite_worst < 1:
            self.n_elite_worst = 1

        self.strategy = self.validator.check_int("strategy", strategy, [0, 1])
        self.set_parameters(["epoch", "pop_size", "pc", "pm", "selection", "crossover", "mutation", "k_way",
                             "elite_best", "elite_worst", "strategy"])
        self.sort_flag = True

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        pop_new = self.pop[:self.n_elite_best]
        if self.strategy == 0:
            pop_old = self.pop[self.n_elite_best:]
            for idx in range(self.n_elite_best, self.pop_size):
                ### Selection
                child1, child2 = self.selection_process_00__(pop_old)
                ### Crossover
                if self.generator.uniform() < self.pc:
                    child1, child2 = self.crossover_process__(child1, child2)
                child = child1 if self.generator.random() <= 0.5 else child2
                ### Mutation
                child = self.mutation_process__(child)
                ### Survivor Selection
                pos_new = self.correct_solution(child)
                agent = self.generate_empty_agent(pos_new)
                pop_new.append(agent)
                if self.mode not in self.AVAILABLE_MODES:
                    pop_new[-1].target = self.get_target(pos_new)
            self.pop = self.update_target_for_population(pop_new)
        else:
            pop_dad = self.pop[self.n_elite_best:self.n_elite_best+self.n_elite_worst]
            pop_mom = self.pop[self.n_elite_best+self.n_elite_worst:]
            for idx in range(self.n_elite_best, self.pop_size):
                ### Selection
                child1, child2 = self.selection_process_01__(pop_dad, pop_mom)
                ### Crossover
                if self.generator.uniform() < self.pc:
                    child1, child2 = self.crossover_process__(child1, child2)
                child = child1 if self.generator.random() <= 0.5 else child2
                ### Mutation
                child = self.mutation_process__(child)
                ### Survivor Selection
                pos_new = self.correct_solution(child)
                agent = self.generate_empty_agent(pos_new)
                pop_new.append(agent)
                if self.mode not in self.AVAILABLE_MODES:
                    pop_new[-1].target = self.get_target(pos_new)
            self.pop = self.update_target_for_population(pop_new)


class MultiGA(BaseGA):
    """
    The developed multipoints-mutation version of: Genetic Algorithm (GA)

    Parameters
    ----------
    epoch : int
        Maximum number of iterations, in range [1, 100000]. Default is 10000.
    pop_size : int
        Number of population size, in range [5, 10000]. Default is 100.
    pc : float
        Cross-over probability, in range [0.7, 0.95]. Default is 0.95.
    pm : float
        Mutation probability, in range [0.01, 0.2]. Default is 0.025.
    selection : str
        Selection method, in ["roulette", "tournament", "random"]. Default is "tournament".
    crossover : str
        Crossover method, in ["one_point", "multi_points", "uniform", "arithmetic"]. Default is "uniform".
    mutation : str
        Mutation method, in ["flip", "swap"] for multipoints.
    k_way : float
        Set it when use "tournament" selection. Default is 0.2.

    Links
    -----
    1. https://www.tutorialspoint.com/genetic_algorithms/genetic_algorithms_quick_guide.htm
    2. https://www.analyticsvidhya.com/blog/2017/07/introduction-to-genetic-algorithm/

    Examples
    ~~~~~~~~
    >>> import numpy as np
    >>> from mealpy import FloatVar, GA
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> problem_dict = {
    >>>     "bounds": FloatVar(lb=(-10.,) * 30, ub=(10.,) * 30, name="delta"),
    >>>     "obj_func": objective_function,
    >>>     "minmax": "min",
    >>> }
    >>>
    >>> model = GA.MultiGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, selection = "roulette", crossover = "uniform", mutation = "swap", k_way=0.2)
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")
    >>> print(f"Solution: {model.g_best.solution}, Fitness: {model.g_best.target.fitness}")
    >>>
    >>> model2 = GA.MultiGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, selection="tournament", k_way=0.4, crossover="multi_points")
    >>>
    >>> model3 = GA.MultiGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, crossover="one_point", mutation="flip")
    >>>
    >>> model4 = GA.MultiGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, crossover="arithmetic", mutation_multipoints=True, mutation="swap")
    >>>
    >>> model5 = GA.MultiGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, selection="roulette", crossover="multi_points")
    >>>
    >>> model6 = GA.MultiGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, selection="random", mutation="swap")
    >>>
    >>> model7 = GA.MultiGA(epoch=1000, pop_size=50, pc=0.9, pm=0.8, crossover="arithmetic", mutation="flip")
    """

    OPT_INFO = OptInfo(name="Multi Point Mutation Genetic Algorithm (Dev)", difficulty="medium", kind="developed")

    def __init__(self, epoch: int = 10000, pop_size: int = 100, pc: float = 0.95, pm: float = 0.025,
                 selection: str = "roulette", crossover: str = "arithmetic", mutation: str = "flip", k_way: float = 0.2, **kwargs: object) -> None:
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            pc: cross-over probability, default = 0.95
            pm: mutation probability, default = 0.025
            selection: Optional, can be ["roulette", "tournament", "random"], default = "tournament"
            crossover: Optional, can be ["one_point", "multi_points", "uniform", "arithmetic"], default = "uniform"
            mutation: Optional, can be ["flip", "swap"] for multipoints
            k_way: Optional, set it when use "tournament" selection, default = 0.2
        """
        super().__init__(epoch, pop_size, pc, pm, **kwargs)
        self.selection = self.validator.check_str("selection", selection, ["tournament", "random", "roulette"])
        self.crossover = self.validator.check_str("crossover", crossover, ["one_point", "multi_points", "uniform", "arithmetic"])
        self.mutation = self.validator.check_str("mutation", mutation, ["flip", "swap"])
        self.k_way = self.validator.check_float("k_way", k_way, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "pc", "pm", "selection", "crossover", "mutation", "k_way"])

    def mutation_process__(self, child):
        """
        + https://www.tutorialspoint.com/genetic_algorithms/genetic_algorithms_mutation.htm
        + Mutated on the whole vector is effected by parameter: pm
            + flip --> (default in this case) should set the pm small such as: [0.01 -> 0.2]
            + swap --> should set the pm small such as: [0.01 -> 0.2]
        + With 1 dimension, "swap" has nothing to change and returns the child as it is.

        Args:
            child (np.array): The position of the child

        Returns:
            np.array: The mutated vector of the child
        """
        if self.problem.n_dims == 1 and self.mutation != "flip":
            return child
        if self.mutation == "swap":
            for idx in range(self.problem.n_dims):
                idx_swap = self.generator.choice(list(set(range(0, self.problem.n_dims)) - {idx}))
                child[idx], child[idx_swap] = child[idx_swap], child[idx]
                return child
        else:       # "flip"
            mutation_child = self.problem.generate_solution()
            flag_child = self.generator.uniform(0, 1, self.problem.n_dims) < self.pm
            return np.where(flag_child, mutation_child, child)


class EliteMultiGA(MultiGA):
    """
    The developed elite multipoints-mutation version of: Genetic Algorithm (GA)

    Parameters
    ----------
    epoch : int
        Maximum number of iterations, in range [1, 100000]. Default is 10000.
    pop_size : int
        Population size, which equals elite_group (elite_best + elite_worst) + non_elite_group. Default is 100.
    pc : float
        Cross-over probability, in range [0.7, 0.95]. Default is 0.95.
    pm : float
        Mutation probability, in range [0.01, 0.2]. Default is 0.025.
    selection : str
        Selection method, in ["roulette", "tournament", "random"]. Default is "tournament".
    k_way : float
        Set it when use "tournament" selection. Default is 0.2.
    crossover : str
        Crossover method, in ["one_point", "multi_points", "uniform", "arithmetic"]. Default is "uniform".
    mutation : str
        Mutation method, in ["flip", "swap"] for multipoints.
    elite_best : float or int
        Percentage of the best in elite group (float), or the number of best elite (int). Default is 0.1.
    elite_worst : float or int
        Percentage of the worst in elite group (float), or the number of worst elite (int). Default is 0.3.
    strategy : int
        Selection strategy, can be 0 or 1. If 0, the selection selects parents from (elite_worst + non_elite_group).
        Else, the selection will select dad from elite_worst and mom from non_elite_group.

    Note
    ----
    This implementation is inspired from this article https://www.baeldung.com/cs/elitism-in-evolutionary-algorithms

    Examples
    ~~~~~~~~
    >>> import numpy as np
    >>> from mealpy import FloatVar, GA
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> problem_dict = {
    >>>     "bounds": FloatVar(lb=(-10.,) * 30, ub=(10.,) * 30, name="delta"),
    >>>     "obj_func": objective_function,
    >>>     "minmax": "min",
    >>> }
    >>>
    >>> model = GA.EliteMultiGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, selection = "roulette", crossover = "uniform", mutation = "swap")
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")
    >>> print(f"Solution: {model.g_best.solution}, Fitness: {model.g_best.target.fitness}")
    """

    OPT_INFO = OptInfo(name="Elite Multi Point Mutation Genetic Algorithm (Dev)", difficulty="medium", kind="developed")

    def __init__(self, epoch=10000, pop_size=100, pc=0.95, pm=0.8, selection="roulette",
                 crossover="uniform", mutation="swap", k_way=0.2,
                 elite_best=0.1, elite_worst=0.3, strategy=0, **kwargs):
        super().__init__(epoch, pop_size, pc, pm, selection, crossover, mutation, k_way, **kwargs)
        self.elite_best = self.validator.check_is_int_and_float("elite_best", elite_best, [1, int(self.pop_size / 2) - 1], (0, 0.5))
        self.n_elite_best = int(self.elite_best * self.pop_size) if self.elite_best < 1 else self.elite_best
        if self.n_elite_best < 1:
            self.n_elite_best = 1

        self.elite_worst = self.validator.check_is_int_and_float("elite_worst", elite_worst, [1, int(self.pop_size / 2) - 1], (0, 0.5))
        self.n_elite_worst = int(self.elite_worst * self.pop_size) if self.elite_worst < 1 else self.elite_worst
        if self.n_elite_worst < 1:
            self.n_elite_worst = 1

        self.strategy = self.validator.check_int("strategy", strategy, [0, 1])
        self.set_parameters(["epoch", "pop_size", "pc", "pm", "selection", "crossover", "mutation", "k_way",
                             "elite_best", "elite_worst", "strategy"])
        self.sort_flag = True

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        pop_new = self.pop[:self.n_elite_best]
        if self.strategy == 0:
            pop_old = self.pop[self.n_elite_best:]
            for idx in range(self.n_elite_best, self.pop_size):
                ### Selection
                child1, child2 = self.selection_process_00__(pop_old)
                ### Crossover
                if self.generator.uniform() < self.pc:
                    child1, child2 = self.crossover_process__(child1, child2)
                child = child1 if self.generator.random() <= 0.5 else child2
                ### Mutation
                child = self.mutation_process__(child)
                ### Survivor Selection
                pos_new = self.correct_solution(child)
                agent = self.generate_empty_agent(pos_new)
                pop_new.append(agent)
                if self.mode not in self.AVAILABLE_MODES:
                    pop_new[-1].target = self.get_target(pos_new)
            self.pop = self.update_target_for_population(pop_new)
        else:
            pop_dad = self.pop[self.n_elite_best:self.n_elite_best+self.n_elite_worst]
            pop_mom = self.pop[self.n_elite_best+self.n_elite_worst:]
            for idx in range(self.n_elite_best, self.pop_size):
                ### Selection
                child1, child2 = self.selection_process_01__(pop_dad, pop_mom)
                ### Crossover
                if self.generator.uniform() < self.pc:
                    child1, child2 = self.crossover_process__(child1, child2)
                child = child1 if self.generator.random() <= 0.5 else child2
                ### Mutation
                child = self.mutation_process__(child)
                ### Survivor Selection
                pos_new = self.correct_solution(child)
                agent = self.generate_empty_agent(pos_new)
                pop_new.append(agent)
                if self.mode not in self.AVAILABLE_MODES:
                    pop_new[-1].target = self.get_target(pos_new)
            self.pop = self.update_target_for_population(pop_new)


class OriginalGA(BaseGA):
    """
    The fully tuned version of: Genetic Algorithm (GA)

    Parameters
    ----------
    epoch : int
        Maximum number of iterations, in range [1, 100000]. Default is 10000.
    pop_size : int
        Number of population size, in range [5, 10000]. Default is 100.
    pc : float
        Cross-over probability, in range [0.7, 0.95]. Default is 0.95.
    pm : float
        Mutation probability, in range [0.01, 0.2]. Default is 0.025.
    selection : str
        Selection method, in ["roulette", "tournament", "random"]. Default is "tournament".
    crossover : str
        Crossover method, in ["one_point", "multi_points", "uniform", "arithmetic"]. Default is "uniform".
    mutation : str
        Mutation method, can be ["flip", "swap"] for multipoints and ["flip", "swap", "scramble", "inversion"] for one-point.
    k_way : float
        Set it when use "tournament" selection. Default is 0.2.
    mutation_multipoints : bool
        Effect on mutation process. Default is True.

    Links
    -----
    1. https://www.tutorialspoint.com/genetic_algorithms/genetic_algorithms_quick_guide.htm
    2. https://www.analyticsvidhya.com/blog/2017/07/introduction-to-genetic-algorithm/

    References
    ----------
    1. Holland, J. H. (1992). Adaptation in natural and artificial systems: an introductory analysis
       with applications to biology, control, and artificial intelligence. MIT press.

    Examples
    ~~~~~~~~
    >>> import numpy as np
    >>> from mealpy import FloatVar, GA
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> problem_dict = {
    >>>     "bounds": FloatVar(lb=(-10.,) * 30, ub=(10.,) * 30, name="delta"),
    >>>     "obj_func": objective_function,
    >>>     "minmax": "min",
    >>> }
    >>>
    >>> model = GA.OriginalGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05)
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")
    >>> print(f"Solution: {model.g_best.solution}, Fitness: {model.g_best.target.fitness}")
    >>>
    >>> model2 = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, selection="tournament", k_way=0.4, crossover="multi_points")
    >>>
    >>> model3 = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, crossover="one_point", mutation="scramble")
    >>>
    >>> model4 = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, crossover="arithmetic", mutation_multipoints=True, mutation="swap")
    >>>
    >>> model5 = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, selection="roulette", crossover="multi_points")
    >>>
    >>> model6 = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, selection="random", mutation="inversion")
    >>>
    >>> model7 = GA.BaseGA(epoch=1000, pop_size=50, pc=0.9, pm=0.05, crossover="arithmetic", mutation="flip")
    """

    OPT_INFO = OptInfo(name="Genetic Algorithm", year=1992, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 10000, pop_size: int = 100, pc: float = 0.95, pm: float = 0.025,
                 selection: str = "tournament", crossover: str = "uniform", mutation: str = "flip",
                 k_way: float = 0.2, mutation_multipoints: bool = True, **kwargs: object) -> None:
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            pc: cross-over probability, default = 0.95
            pm: mutation probability, default = 0.025
            selection (str): Optional, can be ["roulette", "tournament", "random"], default = "tournament"
            crossover (str): Optional, can be ["one_point", "multi_points", "uniform", "arithmetic"], default = "uniform"
            mutation (str): Optional, can be ["flip", "swap"] for multipoints and can be ["flip", "swap", "scramble", "inversion"] for one-point, default="flip"
            k_way (float): Optional, set it when use "tournament" selection, default = 0.2
            mutation_multipoints (bool): Optional, True or False, effect on mutation process, default = False
        """
        super().__init__(epoch, pop_size, pc, pm, **kwargs)
        self.selection = self.validator.check_str("selection", selection, ["tournament", "random", "roulette"])
        self.crossover = self.validator.check_str("crossover", crossover, ["one_point", "multi_points", "uniform", "arithmetic"])
        self.mutation_multipoints = self.validator.check_bool("mutation_multipoints", mutation_multipoints)
        if self.mutation_multipoints:
            self.mutation = self.validator.check_str("mutation", mutation, ["flip", "swap"])
        else:
            self.mutation = self.validator.check_str("mutation", mutation, ["flip", "swap", "scramble", "inversion"])
        self.k_way = self.validator.check_float("k_way", k_way, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "pc", "pm", "selection", "crossover", "mutation", "k_way", "mutation_multipoints"])
        self.sort_flag = False
