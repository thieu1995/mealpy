#!/usr/bin/env python
# Created by "Thieu" at 22:21, 06/09/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from typing import Union, List, Tuple
import pandas as pd
from pathlib import Path
from mealpy.optimizer import Optimizer
from mealpy.utils.problem import Problem
from mealpy.utils.validator import Validator
from functools import partial
import concurrent.futures as parallel
from copy import copy, deepcopy
import os


class Multitask:
    """
    Multitask utility class.

    This feature enables the execution of multiple algorithms across multiple problems and trials.
    Additionally, it allows for exporting results in various formats such as Pandas DataFrame, JSON, and CSV.

    Args:
        algorithms (list, tuple): Optimizer templates. Each trial starts from a fresh optimizer.
        problems (list, tuple): List of problems to run
        terminations (list, tuple): List of terminations to apply on algorithm/problem
        modes (list, tuple): List of modes to apply on algorithm/problem
        n_workers (int): Number of workers (threads or processes) to apply on algorithm/problem. Only effect when `mode` is `thread` or `process`.

    Examples
    --------
    >>> ## Import libraries
    >>> from opfunu.cec_based.cec2017 import F52017, F102017, F292017
    >>> from mealpy import FloatVar
    >>> from mealpy import BBO, DE
    >>> from mealpy import Multitask

    >>> ## Define your own problems
    >>> f1 = F52017(30, f_bias=0)
    >>> f2 = F102017(30, f_bias=0)
    >>> f3 = F292017(30, f_bias=0)
    >>> p1 = {
    >>>     "bounds": FloatVar(lb=f1.lb, ub=f1.ub),
    >>>     "obj_func": f1.evaluate,
    >>>     "minmax": "min",
    >>>     "name": "F5",
    >>>     "log_to": "console",
    >>> }
    >>> p2 = {
    >>>     "bounds": FloatVar(lb=f2.lb, ub=f2.ub),
    >>>     "obj_func": f2.evaluate,
    >>>     "minmax": "min",
    >>>     "name": "F10",
    >>>     "log_to": "console",
    >>> }
    >>> p3 = {
    >>>     "bounds": FloatVar(lb=f3.lb, ub=f3.ub),
    >>>     "obj_func": f3.evaluate,
    >>>     "minmax": "min",
    >>>     "name": "F29",
    >>>     "log_to": "console",
    >>> }

    >>> ## Define optimizers
    >>> optimizer1 = BBO.DevBBO(epoch=10000, pop_size=50)
    >>> optimizer2 = BBO.OriginalBBO(epoch=10000, pop_size=50)
    >>> optimizer3 = DE.OriginalDE(epoch=10000, pop_size=50)
    >>> optimizer4 = DE.SAP_DE(epoch=10000, pop_size=50)

    >>> ## Define termination if needed
    >>> term = {
    >>>     "max_fe": 30000
    >>> }

    >>> ## Define and run Multitask
    >>> if __name__ == "__main__":
    >>>     multitask = Multitask(algorithms=(optimizer1, optimizer2, optimizer3, optimizer4), problems=(p1, p2, p3), terminations=(term, ), modes=("thread", ), n_workers=4)
    >>>     # default modes = "single", default termination = epoch (as defined in problem dictionary)
    >>>     multitask.execute(n_trials=5, n_jobs=None, save_path="history", save_as="csv", save_convergence=True, verbose=False)
    >>>     # multitask.execute(n_trials=5, save_path="history", save_as="csv", save_convergence=True, verbose=False)
    """

    def __init__(self, algorithms: Union[List, Tuple] = None, problems: Union[List, Tuple] = None,
                 terminations: Union[List, Tuple] = None, modes: Union[List, Tuple] = None, n_workers: int = None, **kwargs: object) -> None:
        self.__set_keyword_arguments(kwargs)
        self.validator = Validator(log_to="console", log_file=None)
        self.algorithms = self.validator.check_list_tuple("algorithms", algorithms, "Optimizer")
        self.problems = self.validator.check_list_tuple("problems", problems, "Problem")
        self.n_algorithms = len(self.algorithms)
        self.m_problems = len(self.problems)
        self.terminations = self.check_input("terminations", terminations, "Termination")
        self.modes = self.check_input("modes", modes, "str (thread, process, single, swarm)")
        self.n_workers = n_workers

    def check_input(self, name=None, values=None, kind=None):
        """Expand settings into one row per optimizer and one column per problem.

        A flat list matching both counts is interpreted per optimizer. Use an
        explicit matrix to specify the settings per problem in that case.
        """
        if values is None:
            return None
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"{name} should be list of {kind} instances.")

        n, m = self.n_algorithms, self.m_problems
        if any(isinstance(value, (list, tuple)) for value in values):
            if len(values) != n or not all(isinstance(row, (list, tuple)) and len(row) == m for row in values):
                raise ValueError(f"{name} should have {n} rows of {m} settings.")
            rows = values
        elif len(values) == 1:
            rows = [values * m] * n
        elif len(values) == n:
            rows = [[value] * m for value in values]
        elif len(values) == m:
            rows = [values] * n
        elif len(values) == n * m:
            rows = [values[i:i + m] for i in range(0, n * m, m)]
        else:
            raise ValueError(f"{name} should contain 1, {n}, {m} or {n * m} settings.")
        return [[deepcopy(value) for value in row] for row in rows]

    def __set_keyword_arguments(self, kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    @staticmethod
    def export_to_dataframe(result: pd.DataFrame, save_path: str):
        result.to_pickle(f"{save_path}.pkl")

    @staticmethod
    def export_to_json(result: pd.DataFrame, save_path: str):
        result.to_json(f"{save_path}.json")

    @staticmethod
    def export_to_csv(result: pd.DataFrame, save_path: str):
        result.to_csv(f"{save_path}.csv", header=True, index=False)

    @staticmethod
    def _copy_problem(problem):
        # solve() sets the seed on the problem and its bounds. Keep objective
        # functions and potentially large user data shared in sequential runs.
        if isinstance(problem, dict):
            problem = problem.copy()
            problem["bounds"] = deepcopy(problem["bounds"])
        elif isinstance(problem, Problem):
            problem = copy(problem)
            problem.set_bounds(deepcopy(problem.bounds))
        return problem

    @staticmethod
    def _get_problem_name(problem):
        if isinstance(problem, dict):
            return problem.get("name", "P")     # The default name in the Problem class
        return problem.get_name() if isinstance(problem, Problem) else str(problem)

    @staticmethod
    def __run__(id_trial, optimizer, problem, termination=None, mode="single", n_workers=None):
        g_best = optimizer.solve(problem, mode=mode, termination=termination, n_workers=n_workers)
        return {
            "id_trial": id_trial,
            "best_fitness": g_best.target.fitness,
            "convergence": optimizer.history.list_global_best_fit
        }

    def _run_trials(self, optimizer, problem, termination, mode, n_trials, n_processors):
        run = partial(self.__run__, mode=mode, n_workers=self.n_workers)
        trials = range(1, n_trials + 1)
        if n_processors is None:
            for idx in trials:
                yield run(idx, optimizer._new_with_parameters({}), self._copy_problem(problem), deepcopy(termination))
        else:
            # Each process task gets its own serialized copy of the clean inputs.
            run = partial(run, optimizer=optimizer._new_with_parameters({}), problem=problem, termination=termination)
            with parallel.ProcessPoolExecutor(n_processors) as executor:
                yield from executor.map(run, trials)

    def execute(self, n_trials: int = 2, n_jobs: int = None, save_path: str = "history",
                save_as: str = "csv", save_convergence: bool = False, verbose: bool = False) -> None:
        """
        Execute the multitask utility to run multiple algorithms across multiple problems.

        This method automatically handles the execution of predefined algorithms on
        predefined problems for a specified number of trials. It supports parallel
        execution and exports both the best fitness results and convergence history.

        Results are saved under the names of the algorithms and problems. The first occurrence
        of a name keeps it, and repeated names receive suffixes such as `_2`.

        Parameters
        ----------
        n_trials : int, default=2
            The number of independent repetitions for each algorithm-problem pair.
        n_jobs : int, optional
            Number of CPU processes used to speed up computation.
            If <= 1 or None, executes sequentially. If >= 2, executes in parallel.
        save_path : str, default='history'
            The directory path where the execution results and convergence logs will be saved.
        save_as : {'csv', 'json', 'dataframe'}, default='csv'
            The format of the exported result files.
        save_convergence : bool, default=False
            If True, saves the convergence (fitness history) during generations for each trial.
        verbose : bool, default=False
            If True, prints detailed logging information during the execution process.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the `save_as` format is not supported (not in 'csv', 'json', 'dataframe').
        """
        n_trials = self.validator.check_int("n_trials", n_trials, [1, 100000])
        n_processors = None
        if n_jobs is not None and n_jobs > 1:
            n_processors = self.validator.check_int("n_jobs", n_jobs, [2, min(61, os.cpu_count() - 1)])

        ## Get export function
        save_as = self.validator.check_str("save_as", save_as, ["csv", "json", "dataframe"])
        export_function = getattr(self, f"export_to_{save_as}")

        # Results are stored by name, so equal names would overwrite each other.
        problem_names = Problem._unique_names([self._get_problem_name(problem) for problem in self.problems])
        optimizer_names = iter(Problem._unique_names([optimizer.get_name() for optimizer in self.algorithms
                                                      if isinstance(optimizer, Optimizer)]))

        for id_optimizer, optimizer in enumerate(self.algorithms):
            if not isinstance(optimizer, Optimizer):
                print(f"Model: {id_optimizer + 1} is not an instance of Optimizer class.")
                continue

            optimizer_name = next(optimizer_names)
            ## Check parent directories
            path_best_fit = f"{save_path}/best_fit"
            path_convergence = f"{save_path}/convergence/{optimizer_name}"
            Path(path_best_fit).mkdir(parents=True, exist_ok=True)
            Path(path_convergence).mkdir(parents=True, exist_ok=True)

            best_fit_optimizer_results = {}
            for id_prob, (problem, problem_name) in enumerate(zip(self.problems, problem_names)):
                term = None
                if self.terminations is not None:
                    term = self.terminations[id_optimizer][id_prob]

                mode = "single"
                if self.modes is not None:
                    mode = self.modes[id_optimizer][id_prob]

                convergence_trials = {}
                best_fit_trials = []
                for result in self._run_trials(optimizer, problem, term, mode, n_trials, n_processors):
                    convergence_trials[f"trial_{result['id_trial']}"] = result['convergence']
                    best_fit_trials.append(result['best_fitness'])
                    if verbose:
                        print(f"Solving problem: {problem_name} using algorithm: {optimizer_name}, on the: {result['id_trial']} trial")

                best_fit_optimizer_results[problem_name] = best_fit_trials
                if save_convergence:
                    max_length = max([len(col) for col in convergence_trials.values()])
                    for kk, vv in convergence_trials.items():
                        convergence_trials[kk] = list(vv) + [float('nan')] * (max_length - len(vv))
                    df1 = pd.DataFrame(convergence_trials)
                    export_function(df1, f"{path_convergence}/{problem_name}_convergence")

            df2 = pd.DataFrame(best_fit_optimizer_results)
            export_function(df2, f"{path_best_fit}/{optimizer_name}_best_fit")
