#!/usr/bin/env python
# Created by "Thieu" at 10:49, 11/09/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from typing import Union, List, Tuple, Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from mealpy.utils.termination import Termination
from mealpy.optimizer import Optimizer
from mealpy.utils.agent import Agent
from mealpy.utils.problem import Problem
from mealpy.utils.validator import Validator
from collections import abc
from functools import partial, reduce
from itertools import product
import concurrent.futures as parallel
import operator
import os
import platform


class ParameterGrid:
    """
    Please check out this class from the scikit-learn library.

    It represents a grid of parameters with a discrete number of values for each parameter.
    This class is useful for iterating over parameter value combinations using the Python
    built-in function iter, and the generated parameter combinations' order is deterministic.

    Parameters
    ----------
    param_grid : dict of str to sequence, or sequence of such
        The parameter grid to explore, as a dictionary mapping estimator parameters to sequences of allowed values.

        An empty dict signifies default parameters.

        A sequence of dicts signifies a sequence of grids to search, and is useful to avoid exploring
        parameter combinations that make no sense or have no effect. See the examples below.

    Examples
    --------
    >>> from mealpy.tuner import ParameterGrid
    >>> param_grid = {'a': [1, 2], 'b': [True, False]}
    >>> list(ParameterGrid(param_grid)) == ([{'a': 1, 'b': True}, {'a': 1, 'b': False}, {'a': 2, 'b': True}, {'a': 2, 'b': False}])
    True

    >>> grid = [{'kernel': ['linear']}, {'kernel': ['rbf'], 'gamma': [1, 10]}]
    >>> list(ParameterGrid(grid)) == [{'kernel': 'linear'}, {'kernel': 'rbf', 'gamma': 1}, {'kernel': 'rbf', 'gamma': 10}]
    True
    >>> ParameterGrid(grid)[1] == {'kernel': 'rbf', 'gamma': 1}
    True
    """

    def __init__(self, param_grid):
        if not isinstance(param_grid, (abc.Mapping, abc.Iterable)):
            raise TypeError(f"Parameter grid should be a dict or a list, got: {param_grid!r} of type {type(param_grid).__name__}")

        if isinstance(param_grid, abc.Mapping):
            # wrap dictionary in a singleton list to support either dict or list of dicts
            param_grid = [param_grid]

        # check if all entries are dictionaries of lists
        for grid in param_grid:
            if not isinstance(grid, dict):
                raise TypeError(f"Parameter grid is not a dict ({grid!r})")
            for key, value in grid.items():
                if isinstance(value, np.ndarray) and value.ndim > 1:
                    raise ValueError(f"Parameter array for {key!r} should be one-dimensional, got: {value!r} with shape {value.shape}")
                if isinstance(value, str) or not isinstance(value, (np.ndarray, abc.Sequence)):
                    raise TypeError(
                        f"Parameter grid for parameter {key!r} needs to be a list or a"
                        f" numpy array, but got {value!r} (of type {type(value).__name__}) instead. Single values "
                        "need to be wrapped in a list with one element.")
                if len(value) == 0:
                    raise ValueError(f"Parameter grid for parameter {key!r} need to be a non-empty sequence, got: {value!r}")
        self.param_grid = param_grid

    def __iter__(self):
        """Iterate over the points in the grid.

        Returns
        -------
        params : iterator over dict of str to any
            Yields dictionaries mapping each estimator parameter to one of its allowed values.
        """
        for p in self.param_grid:
            ## My version: Don't sort the key here. Keep it as it is
            if not p.items():
                yield {}
            else:
                keys, values = zip(*p.items())
                for v in product(*values):
                    params = dict(zip(keys, v))
                    yield params

    def __len__(self):
        """Number of points on the grid."""
        # Product function that can handle iterables (np.product can't).
        product = partial(reduce, operator.mul)
        return sum(product(len(v) for v in p.values()) if p else 1 for p in self.param_grid)

    def __getitem__(self, ind):
        """Get the parameters that would be ``ind``th in iteration

        Parameters
        ----------
        ind : int
            The iteration index. Negative indices count from the end of the entire grid.

        Returns
        -------
        params : dict of str to any
            Equal to list(self)[ind]
        """
        ind = operator.index(ind)
        if ind < 0:
            ind += len(self)
            if ind < 0:
                raise IndexError("ParameterGrid index out of range")

        # This is used to make discrete sampling without replacement memory efficient.
        for sub_grid in self.param_grid:
            # XXX: could memoize information used here
            if not sub_grid:
                if ind == 0:
                    return {}
                else:
                    ind -= 1
                    continue

            # Reverse so most frequent cycling parameter comes first
            # keys, values_lists = zip(*sorted(sub_grid.items())[::-1])
            ## My version: Don't sort the values. Keep the order of the keys as it is
            keys, values_lists = zip(*list(sub_grid.items())[::-1])
            sizes = [len(v_list) for v_list in values_lists]
            total = np.prod(sizes)

            if ind >= total:
                # Try the next grid
                ind -= total
            else:
                out = {}
                for key, v_list, n in zip(keys, values_lists, sizes):
                    ind, offset = divmod(ind, n)
                    out[key] = v_list[offset]
                return {key: out[key] for key in sub_grid}

        raise IndexError("ParameterGrid index out of range")


class Tuner:
    """
    Hyperparameter tuning utility for optimization algorithms.

    Note
    ----
    This class provides an automated mechanism to tune hyper-parameters for optimization
    algorithms, serving as a specialized alternative to scikit-learn's GridSearchCV.
    It supports concurrent execution and result exportation in formats like CSV, JSON, and
    Pandas DataFrame.

    Parameters
    ----------
    algorithm : Optimizer
        Template for the search. Each trial starts from the original constructor
        inputs plus its grid values. The supplied instance is left unchanged.
    param_grid : dict or list of dict
        Dictionary with parameter names (`str`) as keys and lists of parameter settings
        to try as values, or a list of such dictionaries.

    Note
    ----
    The core workflow revolves around calling the `execute()` method to perform the tuning
    process, followed by `resolve()` to extract or re-run the optimal configuration.

    Examples
    --------
    >>> from opfunu.cec_based.cec2017 import F52017
    >>> from mealpy import FloatVar, BBO, Tuner
    >>>
    >>> f1 = F52017(30, f_bias=0)
    >>>
    >>> p1 = {
    >>>     "bounds": FloatVar(lb=f1.lb, ub=f1.ub),
    >>>     "obj_func": f1.evaluate,
    >>>     "minmax": "min",
    >>>     "name": "F5",
    >>>     "log_to": "console",
    >>> }
    >>>
    >>> paras_bbo_grid = {
    >>>     "epoch": [10, 20, 30],
    >>>     "pop_size": [30, 50, 100],
    >>>     "n_elites": [2, 3, 4, 5],
    >>>     "p_m": [0.01, 0.02, 0.05]
    >>> }
    >>> term = {
    >>>     "max_epoch": 200,
    >>>     "max_time": 20,
    >>>     "max_fe": 10000
    >>> }
    >>> if __name__ == "__main__":
    >>>     model = BBO.OriginalBBO()
    >>>     tuner = Tuner(model, paras_bbo_grid)
    >>>     tuner.execute(problem=p1, termination=term, n_trials=5, n_jobs=4, mode="thread", n_workers=6, verbose=True)
    >>>
    >>>     print(tuner.best_row)
    >>>     print(tuner.best_score)
    >>>     print(tuner.best_params)
    >>>     print(type(tuner.best_params))
    >>>
    >>>     print(tuner.best_algorithm)
    >>>     tuner.export_results(save_path="history/results", save_as="csv")
    >>>     tuner.export_figures()
    >>>
    >>>     g_best = tuner.resolve(mode="thread", n_workers=4, termination=term)
    >>>     print(g_best.solution, g_best.target.fitness)
    >>>     print(tuner.algorithm.problem.get_name())
    >>>     print(tuner.best_algorithm.get_name())
    """

    def __init__(self, algorithm: Union[str, Optimizer] = None, param_grid: Union[Dict, List] = None, **kwargs: object) -> None:
        self.__set_keyword_arguments(kwargs)
        self.validator = Validator(log_to="console", log_file=None)
        self._template = self.validator.check_is_instance("algorithm", algorithm, Optimizer)
        self.algorithm = self._template
        self.param_grid = self.validator.check_is_instance("param_grid", param_grid, dict)
        self.results, self._best_row, self._best_params, self._best_score = None, None, None, None

    def __set_keyword_arguments(self, kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    @property
    def best_params(self):
        return self._best_params

    @best_params.setter
    def best_params(self, x):
        self._best_params = x

    @property
    def best_row(self):
        return self._best_row

    @property
    def best_score(self):
        return self._best_score

    @property
    def best_algorithm(self):
        """Return a fresh optimizer configured with the best grid values."""
        return self._template._new_with_parameters(self.best_params or {})

    def export_results(self, save_path=None, file_name="tuning_best_fit.csv"):
        """Export results to various file type

        Args:
            save_path (str): The path to the folder, default None
            file_name (str): The file name (with file type, e.g. dataframe, json, csv; default: "tuning_best_fit.csv") that hold results

        Raises:
            TypeError: Raises TypeError if export type is not supported

        """
        ## Check parent directories
        if save_path is None:
            save_path = f"history/{self.algorithm.get_name()}"
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if type(file_name) is not str:
            raise ValueError("file_name should be a string and contains the extensions, e.g. dataframe, json, csv")
        ext = file_name.split(".")[-1]
        filename = "-".join(file_name.split(".")[:-1])
        if ext == "json":
            self.df_fit.to_json(f"{save_path}/{filename}.json")
        elif ext == "dataframe":
            self.df_fit.to_pickle(f"{save_path}/{filename}.pkl")
        else:
            self.df_fit.to_csv(f"{save_path}/{filename}.csv", header=True, index=False)

    def export_figures(self, save_path=None, file_name="tuning_epoch_fit.csv",
                       color=None, x_label=None, y_label=None, exts=(".png", ".pdf"), verbose=False):
        """Export results to various file type

        Args:
            save_path (str): The path to the folder, default None
            file_name (str): The file name (with file type, e.g. dataframe, json, csv; default: "tuning_epoch_fit.csv") that hold results

        Raises:
            TypeError: Raises TypeError if export type is not supported

        """
        ## Check parent directories
        if save_path is None:
            save_path = f"history/{self.algorithm.get_name()}"
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if type(file_name) is not str:
            raise ValueError("file_name should be a string and contains the extensions, e.g. dataframe, json, csv")
        ext = file_name.split(".")[-1]
        filename = "-".join(file_name.split(".")[:-1])
        if ext == "json":
            self.df_loss.to_json(f"{save_path}/{filename}.json")
        elif ext == "dataframe":
            self.df_loss.to_pickle(f"{save_path}/{filename}.pkl")
        else:
            self.df_loss.to_csv(f"{save_path}/{filename}.csv", header=True, index=False)

        ## Draw and save convergence figures
        para_columns = list(self.param_grid.keys())
        group_trials = self.df_loss.groupby("trial")
        for trial, groups in group_trials:
            save_path_new = f"{save_path}/trial{trial}"
            Path(save_path_new).mkdir(parents=True, exist_ok=True)
            for idx_para, para in enumerate(para_columns):
                selected_paras = para_columns[:idx_para] + para_columns[idx_para + 1:]
                # With a single parameter nothing is held fixed, so the whole trial is one group.
                group_paras = groups.groupby(selected_paras) if selected_paras else [((), groups)]
                for idx_group, group_df in group_paras:
                    if len(group_df) <= 1:
                        continue
                    cols = list(group_df.columns.difference(['trial', ] + selected_paras, sort=False))
                    df_final = group_df[cols]
                    legends = df_final[para].values.tolist()
                    legends = [f"{para} = {item}" for item in legends]
                    # Remove the elites column if it exists
                    df_final = df_final.drop(para, axis=1)
                    # Plot a line chart for each elite parameter
                    title = f'Convergence chart for {para} parameter'
                    if x_label is None:
                        x_label = "Epoch"
                    if y_label is None:
                        y_label = "Global best fitness value"
                    if color is None:
                        df_final.T.plot(kind='line', title=title)
                    else:
                        if len(color) != df_final.values.shape[0]:
                            raise ValueError("color parameter should be a list with length equal to number of lines.")
                        else:
                            df_final.T.plot(kind='line', color=color, title=title)
                    plt.xlabel(x_label)
                    plt.ylabel(y_label)
                    plt.legend(legends)
                    fname = "-".join([f"{x}_{y}" for x, y in zip(selected_paras, idx_group)]) or para
                    for idx, ext in enumerate(exts):
                        plt.savefig(f"{save_path_new}/{fname}{ext}", bbox_inches='tight')
                    if platform.system() != "Linux" and verbose:
                        plt.show()
                    plt.close()

    @staticmethod
    def __run__(id_trial, algorithm, problem, mode, n_workers, termination):
        g_best = algorithm.solve(problem, mode=mode, n_workers=n_workers, termination=termination)
        return id_trial, g_best, algorithm.history.list_global_best_fit

    def _run_trials(self, params, n_cpus, mode, n_workers, termination):
        run = partial(self.__run__, problem=self.problem, mode=mode, n_workers=n_workers, termination=termination)
        if n_cpus is None:
            for idx in range(self.n_trials):
                self.algorithm = self._template._new_with_parameters(params)
                yield run(idx, algorithm=self.algorithm)
        else:
            # Validate in the parent. Each process task gets its own serialized copy.
            self.algorithm = self._template._new_with_parameters(params)
            with parallel.ProcessPoolExecutor(n_cpus) as executor:
                yield from executor.map(partial(run, algorithm=self.algorithm), range(self.n_trials))

    def __generate_dict_from_list(self, my_list):
        keys = np.arange(1, len(my_list)+1)
        return dict(zip(keys, my_list))

    def __generate_dict_result(self, params, trial, loss_list):
        result_dict = dict(params)
        result_dict["trial"] = trial
        result_dict = {**result_dict, **self.__generate_dict_from_list(loss_list)}
        return result_dict

    def execute(self, problem: Union[Dict, Problem] = None, termination: Union[Dict, Termination] = None,
                n_trials: int = 2, n_jobs: int = None, mode: str = "single", n_workers: int = 2, verbose: bool = True) -> None:
        """
        Execute the Tuner utility to evaluate hyperparameter configurations.

        Parameters
        ----------
        problem : dict or Problem, optional
            An instance of the Problem class or a problem configuration dictionary.
        termination : dict or Termination, optional
            An instance of the Termination class or a termination configuration dictionary.
        n_trials : int, default=2
            The number of independent trials to run on the problem for each parameter set.
        n_jobs : int, optional
            Number of processes to speed up the task by running multiple trials concurrently.
            If <= 1 or None, executes sequentially. If >= 2, executes in parallel.
        mode : {'single', 'swarm', 'thread', 'process'}, default='single'
            The execution mode applied to the current problem.
        n_workers : int, default=2
            Number of processes or threads to use if `mode` is 'thread' or 'process'.
        verbose : bool, default=True
            Switch for verbose logging of the tuning process.

        Raises
        ------
        TypeError
            If the `problem` type is neither a dictionary nor an instance of the Problem class.
        """
        self.problem = problem.copy() if isinstance(problem, dict) else problem
        self.n_trials = self.validator.check_int("n_trials", n_trials, [1, 100000])
        n_cpus = None
        if (n_jobs is not None) and (n_jobs > 1):
            n_cpus = self.validator.check_int("n_jobs", n_jobs, [2, min(61, os.cpu_count() - 1)])

        if mode not in ("process", "thread", "single", "swarm"):
            mode = "single"

        list_params_grid = list(ParameterGrid(self.param_grid))
        trial_columns = [f"trial_{id_trial}" for id_trial in range(1, self.n_trials + 1)]
        minmax = self.problem.minmax if isinstance(self.problem, Problem) else self.problem.get("minmax", "min")
        ascending = minmax == "min"

        best_fit_results = []
        loss_results = []
        for params in list_params_grid:
            best_fit_results.append({"params": params})
            for idx, g_best, loss_epoch in self._run_trials(params, n_cpus, mode, n_workers, termination):
                best_fit_results[-1][trial_columns[idx]] = g_best.target.fitness
                loss_results.append(self.__generate_dict_result(params, idx, loss_epoch))
                if verbose:
                    print(f"Algorithm: {self.algorithm.get_name()}, with params: {params}, trial: {idx + 1}, best fitness: {g_best.target.fitness}")

        self.df_fit = pd.DataFrame(best_fit_results)
        self.df_fit["trial_mean"] = self.df_fit[trial_columns].mean(axis=1)
        self.df_fit["trial_std"] = self.df_fit[trial_columns].std(axis=1)
        self.df_fit["rank_mean"] = self.df_fit["trial_mean"].rank(ascending=ascending)
        # Rank 1 is the best in both columns, and a smaller spread is better for "min" and "max" alike.
        self.df_fit["rank_std"] = self.df_fit["trial_std"].rank()
        self.df_fit["rank_mean_std"] = self.df_fit[["rank_mean", "rank_std"]].apply(tuple, axis=1).rank(method='dense')
        self._best_row = self.df_fit[self.df_fit["rank_mean_std"] == self.df_fit["rank_mean_std"].min()]
        self._best_params = self._best_row["params"].values[0]
        self._best_score = self._best_row["trial_mean"].values[0]
        self.df_loss = pd.DataFrame(loss_results)

    def resolve(self, mode: str = 'single', starting_solutions: Union[List, Tuple, np.ndarray] = None,
                n_workers: int = None, termination: Union[Dict, Termination] = None) -> Agent:
        """
        Resolve the problem using the optimal hyperparameters found during tuning.

        Parameters
        ----------
        mode : {'single', 'swarm', 'thread', 'process'}, default='single'
            The execution mode for the solver:
            * 'process': Parallel mode using multiple CPU cores.
            * 'thread': Parallel mode using multiple threads.
            * 'swarm': Sequential mode that has no effect on the updating phase of other agents.
            * 'single': Sequential mode that affects the updating phase of other agents.
        starting_solutions : list, tuple, or np.ndarray, optional
            A 1D list or 2D matrix of starting positions with a length equal to the
            algorithm's `pop_size` parameter.
        n_workers : int, optional
            The number of parallel workers (cores or threads) to perform the tasks.
            Effective only when `mode` is 'thread' or 'process'.
        termination : dict or Termination, optional
            A termination configuration dictionary or an instance of the Termination class.

        Returns
        -------
        g_best : Agent
            The best agent found after resolving the problem.
        """
        self.algorithm = self.best_algorithm
        return self.algorithm.solve(problem=self.problem, mode=mode, n_workers=n_workers,
                                    starting_solutions=starting_solutions, termination=termination)
