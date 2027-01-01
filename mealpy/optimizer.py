#!/usr/bin/env python
# Created by "Thieu" at 08:58, 16/03/2020 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from __future__ import annotations

from copy import copy
from typing import List, Union, Tuple, Dict, ClassVar
import inspect
import random
import numpy as np
from tqdm import tqdm
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.agent import Agent
from mealpy.utils.problem import Problem
from mealpy.utils.history import History
from mealpy.utils.target import Target
from mealpy.utils.termination import Termination
from mealpy.utils.logger import Logger
from mealpy.utils.validator import Validator
from math import gamma as mgama
import concurrent.futures as parallel
from functools import partial
import os
import time


class Optimizer:
    """
    The base class of all algorithms. All methods in this class will be inherited

    Note
    ----
    + The function solve() is the most important method, trained the model
    + The parallel (multithreading or multiprocessing) is used in method: generate_population(), update_target_for_population()
    + The general format of:
        + population = [agent_1, agent_2, ..., agent_N]
        + agent = [solution, target]
        + target = [fitness value, objective_list]
        + objective_list = [obj_1, obj_2, ..., obj_M]
    """

    EPSILON = 10E-10
    SUPPORTED_MODES = ["process", "thread", "swarm", "single"]
    AVAILABLE_MODES = ["process", "thread", "swarm"]
    PARALLEL_MODES = ["process", "thread"]
    SUPPORTED_ARRAYS = [list, tuple, np.ndarray]
    OPT_INFO: ClassVar[OptInfo | None] = None

    def __new__(cls, *args, **kwargs):
        # Capture the outermost call before subclasses transform inputs (PO) or
        # resolve dependent defaults (SHADE). Only explicitly supplied values belong here.
        instance = super().__new__(cls)
        instance._init_args = args
        instance._init_kwargs = kwargs
        return instance

    def __init__(self, **kwargs):
        super(Optimizer, self).__init__()
        self.epoch, self.pop_size = None, None
        self.mode, self.n_workers, self.name = None, None, None
        self.pop, self.g_best, self.g_worst = None, None, None
        self.problem, self.logger, self.history = None, None, None
        self.__set_keyword_arguments(kwargs)
        self.validator = Validator(log_to="console", log_file=None)

        if self.name is None: self.name = self.__class__.__name__
        self.sort_flag = False
        self.nfe_counter = 0
        self.parameters, self.params_name_ordered = {}, None
        self.is_parallelizable = True
        self.generator, self.rng = None, None     # random module for numpy and random (python)

    def __set_keyword_arguments(self, kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def _new_with_parameters(self, parameters: Dict) -> Optimizer:
        """Build a clean optimizer with the same constructor inputs and the given updates."""
        if not set(parameters).issubset(self.parameters):
            raise ValueError(f"Invalid input parameters: {set(parameters)} for {self.get_name()} optimizer. "
                             f"Valid parameters are: {set(self.parameters)}.")

        args = list(self._init_args)
        kwargs = {**self._init_kwargs, **parameters}
        if args:
            # Replace a positional input in its original slot. Forwarding wrappers
            # such as L_SHADE(*args, **kwargs) get their argument names from the parent.
            for cls in type(self).__mro__:
                signature = inspect.signature(cls.__init__)
                names = [p.name for p in signature.parameters.values()
                         if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)][1:]
                if names:
                    break
            for idx, name in enumerate(names[:len(args)]):
                if name in parameters:
                    args[idx] = kwargs.pop(name)
        updated = type(self)(*args, **kwargs)
        # Users may rename an optimizer after construction to label their experiments.
        if "name" not in parameters:
            updated.name = self.name
        return updated

    def set_parameters(self, parameters: Union[List, Tuple, Dict]) -> None:
        """
        Register parameter names (list or tuple) or apply a dictionary of updates.

        A nonempty update runs the constructor with the combined settings. On success
        the optimizer keeps its identity and name but starts with fresh state, including any
        derived attributes. If validation fails the existing optimizer is unchanged.
        """
        if isinstance(parameters, (list, tuple)):
            self.params_name_ordered = tuple(parameters)
            self.parameters = {name: self.__dict__[name] for name in parameters}
        elif isinstance(parameters, dict) and parameters:
            updated = self._new_with_parameters(parameters)
            self.__dict__ = updated.__dict__

    def get_parameters(self) -> Dict:
        """
        Get parameters of optimizer.
        """
        return self.parameters

    def get_attributes(self) -> Dict:
        """
        Get all attributes in optimizer.
        """
        return self.__dict__

    def get_name(self) -> str:
        """
        Get name of the optimizer
        """
        return self.name

    def __str__(self):
        temp = ""
        for key in self.params_name_ordered:
            temp += f"{key}={self.parameters[key]}, "
        temp = temp[:-2]
        return f"{self.__class__.__name__}({temp})"

    def initialize_variables(self):
        """Reset algorithm-specific state for each solve, before creating the population."""

    def before_initialization(self, starting_solutions: Union[List, Tuple, np.ndarray] = None) -> None:
        """
        Args:
            starting_solutions: The starting solutions (not recommended)
        """
        if starting_solutions is None:
            pass
        elif type(starting_solutions) in self.SUPPORTED_ARRAYS and len(starting_solutions) == self.pop_size:
            if type(starting_solutions[0]) in self.SUPPORTED_ARRAYS and len(starting_solutions[0]) == self.problem.n_dims:
                # Some optimizers update positions in place. Keep the caller's rows reusable.
                positions = (copy(solution) for solution in starting_solutions)
                if self.mode in self.AVAILABLE_MODES and type(self).generate_agent is Optimizer.generate_agent:
                    pop = [self.generate_empty_agent(solution) for solution in positions]
                    self.pop = self._evaluate_initial_population(pop)
                else:
                    self.pop = [self.generate_agent(solution) for solution in positions]
            else:
                raise ValueError("Invalid starting_solutions. It should be a list of positions or 2D matrix of positions only.")
        else:
            raise ValueError("Invalid starting_solutions. It should be a list/2D matrix of positions with same length as pop_size.")

    def initialization(self) -> None:
        if self.pop is None:
            self.pop = self.generate_population(self.pop_size)

    def after_initialization(self) -> None:
        # The initial population is sorted or not depended on algorithm's strategy
        pop_temp, best, worst = self.get_special_agents(self.pop, n_best=1, n_worst=1, minmax=self.problem.minmax)
        self.g_best, self.g_worst = best[0], worst[0]
        if self.sort_flag: self.pop = pop_temp
        ## Store initial best and worst solutions
        self.history.store_initial_best_worst(self.g_best, self.g_worst)

    def before_main_loop(self):
        pass

    def evolve(self, epoch: int) -> None:
        pass

    def check_problem(self, problem, seed) -> None:
        if isinstance(problem, Problem):
            problem.set_seed(seed)
            self.problem = problem
        elif type(problem) == dict:
            self.problem = Problem(**dict(problem, seed=seed))
        else:
            raise ValueError("problem needs to be a dict or an instance of Problem class.")
        self.generator = np.random.default_rng(self.problem._optimizer_seed)
        self.rng = random.Random(seed)  # local RNG for random module
        self.logger = Logger(self.problem.log_to, log_file=self.problem.log_file).create_logger(name=f"{self.__module__}.{self.__class__.__name__}")
        self.logger.info(self)
        self.history = History(log_to=self.problem.log_to, log_file=self.problem.log_file)
        self.pop, self.g_best, self.g_worst = None, None, None

    def check_mode_and_workers(self, mode, n_workers):
        self.mode = self.validator.check_str("mode", mode, self.SUPPORTED_MODES)
        self.n_workers = None
        if self.mode in self.PARALLEL_MODES:
            if not self.is_parallelizable:
                self.logger.warning(f"{self.get_name()} doesn't support parallelization. The default mode 'single' is activated.")
                self.mode = "single"
            elif n_workers is not None:
                if self.mode == "process":
                    self.n_workers = self.validator.check_int("n_workers", n_workers, [2, min(61, os.cpu_count() - 1)])
                if self.mode == "thread":
                    self.n_workers = self.validator.check_int("n_workers", n_workers, [2, min(32, os.cpu_count() + 4)])
                self.logger.info(f"The parallel mode '{self.mode}' is selected with {self.n_workers} workers.")
            else:
                self.logger.warning(f"The parallel mode: {self.mode} is selected. But n_workers is not set. The default n_workers = 4 is used.")
                self.n_workers = 4

    def check_termination(self, mode="start", termination=None, epoch=None):
        if mode == "start":
            self.nfe_counter = 0
            self.termination = termination
            if termination is not None:
                if isinstance(termination, Termination):
                    self.termination = termination
                elif type(termination) == dict:
                    # Merge the problem log defaults with the supplied
                    # options once, so a termination dict may override
                    # log_to/log_file instead of colliding with them
                    options = {"log_to": self.problem.log_to, "log_file": self.problem.log_file}
                    options.update(termination)
                    self.termination = Termination(**options)
                else:
                    raise ValueError("Termination needs to be a dict or an instance of Termination class.")
                self.termination.set_start_values(0, self.nfe_counter, time.perf_counter(), 0)
        else:
            finished = False
            if self.termination is not None:
                es = self.history.get_global_repeated_times(self.termination.epsilon)
                finished = self.termination.should_terminate(epoch, self.nfe_counter, time.perf_counter(), es)
                if finished:
                    logger = self.termination.logger if self.termination.log_to is not None else self.logger
                    logger.warning(self.termination.message)
            return finished

    def solve(self, problem: Union[Dict, Problem] = None, mode: str = 'single', n_workers: int = None,
              termination: Union[Dict, Termination] = None, starting_solutions: Union[List, np.ndarray, Tuple] = None,
              seed: int = None) -> Agent:
        """
        Args:
            problem: an instance of Problem class or a dictionary
            mode: Parallel: 'process', 'thread'; Sequential: 'swarm', 'single'.

                * 'process': The parallel mode with multiple cores run the tasks
                * 'thread': The parallel mode with multiple threads run the tasks
                * 'swarm': The sequential mode that no effect on updating phase of other agents
                * 'single': The sequential mode that effect on updating phase of other agents, this is default mode

            n_workers: The number of workers (cores or threads) to do the tasks (effect only on parallel mode)
            termination: The termination dictionary or an instance of Termination class
            starting_solutions: List or 2D matrix (numpy array) of starting positions with length equal pop_size parameter
            seed: seed for random number generation needed to be *explicitly* set to int value

        Returns:
            g_best: g_best, the best found agent, that hold the best solution and the best target. Access by: .g_best.solution, .g_best.target
        """
        self.check_problem(problem, seed)
        self.check_mode_and_workers(mode, n_workers)
        self.check_termination("start", termination, None)
        self.initialize_variables()

        self.before_initialization(starting_solutions)
        self.initialization()
        self.after_initialization()

        self.before_main_loop()

        # Check tqdm
        use_tqdm = self.problem.log_to != "console"
        loop = range(1, self.epoch + 1)
        if use_tqdm:
            desc = f"{self.__module__}.{self.__class__.__name__}"
            loop = tqdm(loop, desc=desc, unit="epoch")

        for epoch in loop:
            time_epoch = time.perf_counter()

            ## Evolve method will be called in child class
            self.evolve(epoch)

            # Update global best solution, the population is sorted or not depended on algorithm's strategy
            pop_temp, self.g_best = self.update_global_best_agent(self.pop)
            if self.sort_flag: self.pop = pop_temp

            time_epoch = time.perf_counter() - time_epoch
            self.track_optimize_step(self.pop, epoch, time_epoch)

            # update tqdm postfix để hiển thị fitness
            if use_tqdm:
                loop.set_postfix({
                    "c_best": f"{self.history.list_current_best[-1].target.fitness:.6f}",
                    "g_best": f"{self.g_best.target.fitness:.6f}"
                })

            if self.check_termination("end", None, epoch):
                break
        self.track_optimize_process()
        return self.g_best

    def track_optimize_step(self, pop: List[Agent] = None, epoch: int = None, runtime: float = None) -> None:
        """
        Save some historical data and print out the detailed information of training process in each epoch

        Args:
            pop: the current population
            epoch: current iteration
            runtime: the runtime for current iteration
        """
        ## Save history data
        if self.problem.save_population:
            self.history.list_population.append(Optimizer.duplicate_pop(pop))
        self.history.list_epoch_time.append(runtime)
        self.history.list_global_best_fit.append(self.history.list_global_best[-1].target.fitness)
        self.history.list_current_best_fit.append(self.history.list_current_best[-1].target.fitness)
        # Save the exploration and exploitation data for later usage
        pos_matrix = np.array([agent.solution for agent in pop])
        div = np.mean(np.abs(np.median(pos_matrix, axis=0) - pos_matrix), axis=0)
        self.history.list_diversity.append(np.mean(div, axis=0))
        ## Print epoch
        self.logger.info(f">>>Problem: {self.problem.name}, Epoch: {epoch}, Current best: {self.history.list_current_best[-1].target.fitness}, "
                         f"Global best: {self.history.list_global_best[-1].target.fitness}, Runtime: {runtime:.5f} seconds")

    def track_optimize_process(self) -> None:
        """
        Save some historical data after training process finished
        """
        self.history.epoch = len(self.history.list_diversity)
        div_max = np.max(self.history.list_diversity)
        # A run without any distinct positions has zero exploration.
        self.history.list_exploration = 100 * (np.array(self.history.list_diversity) / (div_max or 1.0))
        self.history.list_exploitation = 100 - self.history.list_exploration
        self.history.list_global_best = self.history.list_global_best[1:]
        self.history.list_current_best = self.history.list_current_best[1:]
        self.history.list_global_worst = self.history.list_global_worst[1:]
        self.history.list_current_worst = self.history.list_current_worst[1:]

    def generate_empty_agent(self, solution: np.ndarray = None) -> Agent:
        """
        Generate new agent with solution

        Args:
            solution (np.ndarray): The solution
        """
        if solution is None:
            solution = self.problem.generate_solution(encoded=True)
        return Agent(solution=solution)

    def generate_agent(self, solution: np.ndarray = None) -> Agent:
        """
        Generate new agent with full information

        Args:
            solution (np.ndarray): The solution
        """
        agent = self.generate_empty_agent(solution)
        agent.target = self.get_target(agent.solution)
        return self._finalize_agent(agent)

    def _finalize_agent(self, agent: Agent) -> Agent:
        """Set properties that depend on the new agent's target and return the agent."""
        return agent

    def _evaluate_initial_population(self, pop: List[Agent]) -> List[Agent]:
        """Evaluate a batch of new agents before initializing their target-dependent state."""
        pop = self.update_target_for_population(pop)
        return [self._finalize_agent(agent) for agent in pop]

    def generate_population(self, pop_size: int = None) -> List[Agent]:
        """
        Args:
            pop_size (int): number of solutions

        Returns:
            list: population or list of solutions/agents
        """
        if pop_size is None:
            pop_size = self.pop_size
        # Keep custom generate_agent implementations on their own initialization path.
        if self.mode not in self.PARALLEL_MODES or type(self).generate_agent is not Optimizer.generate_agent:
            return [self.generate_agent() for _ in range(pop_size)]

        # Advance both the problem and optimizer RNGs in the parent, in population order.
        pop = [self.generate_empty_agent() for _ in range(pop_size)]
        return self._evaluate_initial_population(pop)

    def amend_solution(self, solution: np.ndarray) -> np.ndarray:
        """
        This function is based on optimizer's strategy.
        In each optimizer, this function can be overridden

        Args:
            solution: The position

        Returns:
            The valid solution based on optimizer's strategy
        """
        return np.clip(solution, self.problem.lb, self.problem.ub)

    def correct_solution(self, solution: np.ndarray) -> np.ndarray:
        """
        This function is based on optimizer's strategy and problem-specific condition
        DO NOT override this function

        Args:
            solution: The position

        Returns:
            The correct solution that can be used to calculate target
        """
        solution = self.amend_solution(solution)
        return self.problem.correct_solution(solution)

    def update_target_for_population(self, pop: List[Agent] = None) -> List[Agent]:
        """
        Update target for the input population

        Args:
            pop: the population of agents

        Returns:
            list: population with updated target value
        """
        pos_list = [agent.solution for agent in pop]
        if self.mode == "thread":
            with parallel.ThreadPoolExecutor(self.n_workers) as executor:
                # Return result as original order, not the future object
                list_results = executor.map(partial(self.get_target, counted=False), pos_list)
                for idx, target in enumerate(list_results):
                    pop[idx].target = target
        elif self.mode == "process":
            with parallel.ProcessPoolExecutor(self.n_workers) as executor:
                # Return result as original order, not the future object
                list_results = executor.map(partial(self.get_target, counted=False), pos_list)
                for idx, target in enumerate(list_results):
                    pop[idx].target = target
        elif self.mode == "swarm":
            for idx, pos in enumerate(pos_list):
                pop[idx].target = self.get_target(pos, counted=False)
        else:
            return pop
        self.nfe_counter += len(pop)
        return pop

    def get_target(self, solution: np.ndarray, counted: bool = True) -> Target:
        """
        Get target value

        Args:
            solution: The real-value solution
            counted: Indicating the number of function evaluations is increasing or not

        Returns:
            The target value
        """
        if counted:
            self.nfe_counter += 1
        return self.problem.get_target(solution)

    def get_cost(self, target: Target) -> float:
        """
        Get the fitness as a value to minimize. Use it in equations that expect a minimization problem.

        Args:
            target: The target of an agent

        Returns:
            The fitness for a minimization problem, the negative fitness for a maximization problem
        """
        return target.fitness if self.problem.minmax == "min" else -target.fitness

    @staticmethod
    def compare_target(target_x: Target, target_y: Target, minmax: str = "min") -> bool:
        return Optimizer.compare_fitness(target_x.fitness, target_y.fitness, minmax)

    @staticmethod
    def compare_fitness(fitness_x: Union[float, int], fitness_y: Union[float, int], minmax: str = "min") -> bool:
        """Strict improvement. An evaluated score always beats NaN, in either direction."""
        if fitness_y != fitness_y:  # NaN
            return bool(fitness_x == fitness_x)
        return bool(fitness_x < fitness_y if minmax == "min" else fitness_x > fitness_y)

    @staticmethod
    def duplicate_pop(pop: List[Agent]) -> List[Agent]:
        return [agent.copy() for agent in pop]

    @staticmethod
    def get_sorted_population(pop: List[Agent], minmax: str = "min") -> Tuple[List[Agent], List]:
        """
        Get sorted population based on type (minmax) of problem

        Args:
            pop: The population
            minmax: The type of the problem

        Returns:
            Sorted population (1st agent is the best, last agent is the worst)
            Sorted index
        """
        list_fits = np.array([agent.target.fitness for agent in pop])
        # NaN values are sorted to the end, so they are the worst for both types of problem
        indices = np.argsort(list_fits if minmax == "min" else -list_fits).tolist()
        pop_new = [pop[idx] for idx in indices]
        return pop_new, indices

    @staticmethod
    def get_best_agent(pop: List[Agent], minmax: str = "min") -> Tuple[Agent, int]:
        """
        Args:
            pop: The population of agents
            minmax: The type of problem

        Returns:
            The best agent
            The index of best agent
        """
        pop, indices = Optimizer.get_sorted_population(pop, minmax)
        return pop[0].copy(), indices[0]

    @staticmethod
    def get_worst_agent(pop: List[Agent], minmax: str = "min") -> Tuple[Agent, int]:
        """
        Args:
            pop: The population of agents
            minmax: The type of problem

        Returns:
            The worst agent
            The index of worst agent (Optional)
        """
        pop, indices = Optimizer.get_sorted_population(pop, minmax)
        return pop[-1].copy(), indices[-1]

    @staticmethod
    def get_special_agents(pop: List['Agent'] = None, n_best: int = 3, n_worst: int = 3, minmax: str = "min",
                           return_index: bool = False) -> Tuple[List['Agent'], Union[List['Agent'], List[int], None], Union[List['Agent'], List[int], None]]:
        """
        Get special agents including sorted population, n1 best agents (or indices), n2 worst agents (or indices).

        Args:
            pop: The original population.
            n_best: Top n1 best agents, default n1=3, good level reduction.
            n_worst: Top n2 worst agents, default n2=3, worst level reduction.
            minmax: The problem type.
            return_index: Return the original index instead of the Agent object.

        Returns:
            The sorted_population, n1 best agents (or indices), and n2 worst agents (or indices).
        """

        sorted_pop, indexes = Optimizer.get_sorted_population(pop, minmax)
        best_res = None
        if n_best is not None:
            if return_index:
                best_res = indexes[:n_best]
            else:
                best_res = [agent.copy() for agent in sorted_pop[:n_best]]

        worst_res = None
        if n_worst is not None:
            if return_index:
                worst_res = indexes[::-1][:n_worst]
            else:
                worst_res = [agent.copy() for agent in sorted_pop[::-1][:n_worst]]
        return sorted_pop, best_res, worst_res


    @staticmethod
    def get_special_fitness(pop: List[Agent] = None, minmax: str = "min") -> Tuple[Union[float, np.ndarray], float, float]:
        """
        Get special target include the total fitness, the best fitness, and the worst fitness

        Args:
            pop: The population
            minmax: The problem type

        Returns:
            The total fitness, the best fitness, and the worst fitness
        """
        total_fitness = np.sum([agent.target.fitness for agent in pop])
        pop, _ = Optimizer.get_sorted_population(pop, minmax)
        return total_fitness, pop[0].target.fitness, pop[-1].target.fitness

    @staticmethod
    def get_better_agent(agent_x: Agent, agent_y: Agent, minmax: str = "min", reverse: bool = False) -> Agent:
        """
        Args:
            agent_x: First agent
            agent_y: Second agent
            minmax: The problem type
            reverse: Reverse the minmax

        Returns:
            The better agent based on fitness
        """
        if reverse:
            choose_x = Optimizer.compare_target(agent_y.target, agent_x.target, minmax)
        else:
            choose_x = Optimizer.compare_target(agent_x.target, agent_y.target, minmax)
        return (agent_x if choose_x else agent_y).copy()

    ### Survivor Selection
    @staticmethod
    def greedy_selection_population(pop_old: List[Agent] = None, pop_new: List[Agent] = None, minmax: str = "min") -> List[Agent]:
        """
        Args:
            pop_old: The current population
            pop_new: The next population
            minmax: The problem type

        Returns:
            The new population with better solutions
        """
        len_old, len_new = len(pop_old), len(pop_new)
        if len_old != len_new:
            raise ValueError("Greedy selection of two population with different length.")
        return [new if Optimizer.compare_target(new.target, old.target, minmax) else old
                for old, new in zip(pop_old, pop_new)]

    @staticmethod
    def get_sorted_and_trimmed_population(pop: List[Agent] = None, pop_size: int = None, minmax: str = "min") -> List[Agent]:
        """
        Args:
            pop: The population
            pop_size: The number of selected agents
            minmax: The problem type

        Returns:
            The sorted and trimmed population with pop_size size
        """
        pop, _ = Optimizer.get_sorted_population(pop, minmax)
        return pop[:pop_size]

    def update_global_best_agent(self, pop: List[Agent], save: bool = True) -> Union[List, Tuple]:
        """
        Update global best and current best solutions in history object.
        Also update global worst and current worst solutions in history object.

        Args:
            pop (list): The population of pop_size individuals
            save (bool): True if you want to add new current/global best to history, False if you just want to update current/global best

        Returns:
            list: Sorted population and the global best solution
        """
        sorted_pop, _ = self.get_sorted_population(pop, self.problem.minmax)
        c_best, c_worst = sorted_pop[0], sorted_pop[-1]
        if save:
            ## Save current best
            self.history.list_current_best.append(c_best)
            better = self.get_better_agent(c_best, self.history.list_global_best[-1], self.problem.minmax)
            self.history.list_global_best.append(better)
            ## Save current worst
            self.history.list_current_worst.append(c_worst)
            worse = self.get_better_agent(c_worst, self.history.list_global_worst[-1], self.problem.minmax, reverse=True)
            self.history.list_global_worst.append(worse)
            return sorted_pop, better
        else:
            ## Handle current best
            local_better = self.get_better_agent(c_best, self.history.list_current_best[-1], self.problem.minmax)
            self.history.list_current_best[-1] = local_better
            global_better = self.get_better_agent(c_best, self.history.list_global_best[-1], self.problem.minmax)
            self.history.list_global_best[-1] = global_better
            ## Handle current worst
            local_worst = self.get_better_agent(c_worst, self.history.list_current_worst[-1], self.problem.minmax, reverse=True)
            self.history.list_current_worst[-1] = local_worst
            global_worst = self.get_better_agent(c_worst, self.history.list_global_worst[-1], self.problem.minmax, reverse=True)
            self.history.list_global_worst[-1] = global_worst
            return sorted_pop, global_better

    @staticmethod
    def sample_indexes_exclude_one(generator, pop_size: int, exclude_idx: int, n_samples: int, replace: bool=False):
        """
        Randomly select 'n_samples' unique indices excluding 'exclude_idx' using the highly optimized Offset Trick.
        Returns a scalar if n_samples == 1, otherwise returns a numpy array.
        """
        # Select n_samples random indices from 0 to (pop_size - 2)
        rand_indices = generator.choice(pop_size - 1, size=n_samples, replace=replace)
        # Shift indices that are greater than or equal to exclude_idx
        rand_indices[rand_indices >= exclude_idx] += 1
        return rand_indices.item() if n_samples == 1 else rand_indices

    @staticmethod
    def sample_indexes_exclude_list(generator, pop_size: int, exclude_list: Union[list, np.ndarray], n_samples: int, replace: bool=False):
        """
        Randomly select 'n_samples' unique indices excluding 'exclude_list'  using Boolean Masking.
        Returns a scalar if n_samples == 1, otherwise returns a numpy array.
        """
        # Create mask and find valid candidates
        mask = np.ones(pop_size, dtype=bool)
        mask[exclude_list] = False
        valid_candidates = np.nonzero(mask)[0]
        # Randomly choose from the valid candidates
        result = generator.choice(valid_candidates, size=n_samples, replace=replace)
        # Return scalar if size is 1, else return the array
        return result.item() if n_samples == 1 else result

    ## Selection techniques
    def get_index_roulette_wheel_selection(self, list_fitness: np.array):
        """
        This method can handle min/max problem, and negative or positive fitness value.

        Args:
            list_fitness (nd.array): 1-D numpy array

        Returns:
            int: Index of selected solution
        """
        if isinstance(list_fitness, (list, tuple, np.ndarray)):
            list_fitness = np.asarray(list_fitness, dtype=float).ravel()
        valid = ~np.isnan(list_fitness)
        if not valid.all():
            if not valid.any():
                return int(self.generator.integers(len(list_fitness)))
            selected = self.get_index_roulette_wheel_selection(list_fitness[valid])
            return int(np.flatnonzero(valid)[selected])
        costs = list_fitness if self.problem.minmax == "min" else -list_fitness
        if np.any(np.isneginf(costs)):
            return int(self.generator.choice(np.flatnonzero(np.isneginf(costs))))
        finite = np.isfinite(costs)
        if not finite.any():
            return int(self.generator.integers(len(costs)))
        final_fitness = np.zeros(len(costs))
        finite_costs = costs[finite]
        # Bound both the largest difference and the sum of all weights.
        scale = np.max(np.abs(finite_costs))
        if scale > np.finfo(float).max / (2 * len(finite_costs)):
            # A power of two preserves differences between nearby large floats.
            shift = (2 * len(finite_costs) - 1).bit_length()
            finite_costs = np.ldexp(finite_costs, -shift)
        final_fitness[finite] = finite_costs.max() - finite_costs
        if not final_fitness.any():
            return int(self.generator.choice(np.flatnonzero(finite)))
        prob = final_fitness / np.sum(final_fitness)
        return int(self.generator.choice(range(0, len(list_fitness)), p=prob))

    def get_index_kway_tournament_selection(self, pop: List = None, k_way: float = 0.2, output: int = 2, reverse: bool = False) -> List:
        """
        Args:
            pop: The population
            k_way (float/int): The percent or number of solutions are randomized pick (at least `output` solutions)
            output (int): The number of outputs
            reverse (bool): set True when finding the worst fitness

        Returns:
            list: List of the selected indexes
        """
        if 0 < k_way < 1:
            k_way = int(k_way * len(pop))
        k_way = max(k_way, output)
        list_id = self.generator.choice(range(len(pop)), k_way, replace=False)
        scores = np.array([self.get_cost(pop[idx].target) for idx in list_id])
        ordered = list_id[np.argsort(scores, kind="stable")]
        return ordered[-output:].tolist() if reverse else ordered[:output].tolist()

    def get_levy_flight_step(self, beta: float = 1.0, multiplier: float = 0.001, 
                             size: Union[List, Tuple, np.ndarray] = None, case: int = 0) -> Union[float, List, np.ndarray]:
        """
        Get the Levy-flight step size

        Args:
            beta (float): Should be in range [0, 2].

                * 0-1: small range --> exploit
                * 1-2: large range --> explore

            multiplier (float): default = 0.001
            size (tuple, list): size of levy-flight steps, for example: (3, 2), 5, (4, )
            case (int): Should be one of these value [0, 1, -1].

                * 0: return multiplier * s * self.generator.uniform()
                * 1: return multiplier * s * self.generator.normal(0, 1)
                * -1: return multiplier * s

        Returns:
            float, list, np.ndarray: The step size of Levy-flight trajectory
        """
        # u and v are two random variables which follow self.generator.normal distribution
        # sigma_u : standard deviation of u
        sigma_u = np.power(mgama(1. + beta) * np.sin(np.pi * beta / 2) / (mgama((1 + beta) / 2.) * beta * np.power(2., (beta - 1) / 2)), 1. / beta)
        # sigma_v : standard deviation of v
        sigma_v = 1
        size = 1 if size is None else size
        u = self.generator.normal(0, sigma_u, size)
        v = self.generator.normal(0, sigma_v, size)
        s = u / np.power(np.abs(v) + self.EPSILON, 1 / beta)
        if case == 0:
            step = multiplier * s * self.generator.uniform()
        elif case == 1:
            step = multiplier * s * self.generator.normal(0, 1)
        else:
            step = multiplier * s
        return step[0] if size == 1 else step

    def generate_opposition_solution(self, agent: Agent = None, g_best: Agent = None) -> np.ndarray:
        """
        Args:
            agent: The current agent
            g_best: the global best agent

        Returns:
            The opposite solution
        """
        pos_new = self.problem.lb + self.problem.ub - g_best.solution + self.generator.uniform() * (g_best.solution - agent.solution)
        return self.correct_solution(pos_new)

    def generate_group_population(self, pop: List[Agent], n_groups: int, m_agents: int = None) -> List:
        """
        Generate a list of group population from pop

        Args:
            pop: The current population
            n_groups: The n groups
            m_agents: Fixed group size. If omitted, distribute all agents as evenly as possible.

        Returns:
            A list of group population
        """
        if m_agents is None:
            size, extra = divmod(len(pop), n_groups)
        else:
            size, extra = m_agents, 0
        pop_group = []
        start = 0
        for idx in range(n_groups):
            end = start + size + (idx < extra)
            pop_group.append([agent.copy() for agent in pop[start:end]])
            start = end
        return pop_group

    ### Crossover
    def crossover_arithmetic(self, dad_pos=None, mom_pos=None):
        """
        Args:
            dad_pos: position of dad
            mom_pos: position of mom

        Returns:
            list: position of 1st and 2nd child
        """
        r = self.generator.uniform()  # w1 = w2 when r =0.5
        w1 = np.multiply(r, dad_pos) + np.multiply((1 - r), mom_pos)
        w2 = np.multiply(r, mom_pos) + np.multiply((1 - r), dad_pos)
        return w1, w2

    #### Improved techniques can be used in any algorithms: 1
    ## Based on this paper: An efficient equilibrium optimizer with mutation strategy for numerical optimization (but still different)
    ## This scheme used after the original and including 4 step:
    ##  s1: sort population, take p1 = 1/2 best population for next round
    ##  s2: do the mutation for p1, using greedy method to select the better solution
    ##  s3: do the search mechanism for p1 (based on global best solution and the updated p1 above), to make p2 population
    ##  s4: construct the new population for next generation
    def improved_ms(self, pop=None, g_best=None):  ## m: mutation, s: search
        pop_len = int(len(pop) / 2)
        ## Sort the updated population based on fitness
        pop = sorted(pop, key=lambda agent: agent.target.fitness)
        pop_s1, pop_s2 = pop[:pop_len], pop[pop_len:]

        ## Mutation scheme
        pop_new = []
        for idx in range(0, pop_len):
            agent = pop_s1[idx].copy()
            pos_new = pop_s1[idx].solution * (1 + self.generator.normal(0, 1, self.problem.n_dims))
            agent.solution = self.correct_solution(pos_new)
            pop_new.append(agent)
        pop_new = self.update_target_for_population(pop_new)
        pop_s1 = self.greedy_selection_population(pop_s1, pop_new, self.problem.minmax)  ## Greedy method --> improved exploitation

        ## Search Mechanism
        pos_s1_list = [agent.solution for agent in pop_s1]
        pos_s1_mean = np.mean(pos_s1_list, axis=0)
        pop_new = []
        for idx in range(0, pop_len):
            agent = pop_s2[idx].copy()
            pos_new = (g_best.solution - pos_s1_mean) - self.generator.random() * \
                      (self.problem.lb + self.generator.random() * (self.problem.ub - self.problem.lb))
            agent.solution = self.correct_solution(pos_new)
            pop_new.append(agent)
        ## Keep the diversity of populatoin and still improved the exploration
        pop_s2 = self.update_target_for_population(pop_new)
        pop_s2 = self.greedy_selection_population(pop_s2, pop_new, self.problem.minmax)

        ## Construct a new population
        pop = pop_s1 + pop_s2
        return pop
