#!/usr/bin/env python
# Created by "Thieu" at 17:28, 13/10/2021 ----------%
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numbers
from copy import deepcopy
import numpy as np
from typing import Union, List, Tuple, Dict
from mealpy.utils.space import (BaseVar, IntegerVar, FloatVar, StringVar, BinaryVar, BoolVar,
                                PermutationVar, CategoricalVar, SequenceVar, TransferBinaryVar, TransferBoolVar)
from mealpy.utils.logger import Logger
from mealpy.utils.target import Target


class Problem:
    SUPPORTED_VARS = (IntegerVar, FloatVar, StringVar, BinaryVar, BoolVar,
                      PermutationVar, CategoricalVar, SequenceVar, TransferBinaryVar, TransferBoolVar)
    SUPPORTED_ARRAYS = (list, tuple, np.ndarray)

    def __init__(self, bounds: Union[List, Tuple, np.ndarray, BaseVar], minmax: str = "min", **kwargs) -> None:
        self._bounds, self.lb, self.ub = None, None, None
        self.minmax = minmax
        self.seed = None
        self._n_objs, self.obj_weights = None, None
        self.n_dims, self.save_population = None, False
        self.name, self.log_to, self.log_file = "P", "console", "history.txt"
        self.__set_keyword_arguments(kwargs)
        self.set_bounds(bounds)
        self.logger = Logger(self.log_to, log_file=self.log_file).create_logger(name=f"{__name__}.{__class__.__name__}",
                                    format_str='%(asctime)s, %(levelname)s, %(name)s [line: %(lineno)d]: %(message)s')

    @property
    def bounds(self):
        return self._bounds

    @property
    def n_objs(self):
        if self._n_objs is None:
            x = self.generate_solution(encoded=True)
            result = self.obj_func(x)
            if isinstance(result, self.SUPPORTED_ARRAYS):
                self._n_objs = len(np.asarray(result).ravel())
            elif isinstance(result, numbers.Number):
                self._n_objs = 1
            else:
                raise ValueError("`obj_func` must return a number, list, tuple or numpy array.")
            if self.obj_weights is None:
                if self._n_objs > 1:
                    self.logger.warning(
                        f"[Warning] Multi-objective problem detected (n_objs={self._n_objs}), "
                        f"but `obj_weights` not provided. Defaulting to equal weights."
                    )
                self.obj_weights = np.ones(self._n_objs)
            elif len(np.array(self.obj_weights).ravel()) != self._n_objs:
                raise ValueError(f"`obj_weights` length {len(self.obj_weights)} does not match number of objectives {self._n_objs}.")
        return self._n_objs

    def __set_keyword_arguments(self, kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def set_bounds(self, bounds):
        if isinstance(bounds, BaseVar):
            bounds = [bounds]
        elif type(bounds) not in self.SUPPORTED_ARRAYS:
            raise TypeError(f"Invalid bounds. It should be type of {self.SUPPORTED_ARRAYS} or an instance of {self.SUPPORTED_VARS}")
        if not all(isinstance(bound, BaseVar) for bound in bounds):
            raise ValueError(f"Invalid bounds. All variables in bounds should be an instance of {self.SUPPORTED_VARS}")
        # Each occurrence needs its own generator, even when the caller reuses a variable.
        self._bounds = [deepcopy(bound) for bound in bounds]
        for bound, name in zip(self._bounds, self._unique_bound_names(self._bounds)):
            bound.name = name
        self.lb = np.concatenate([bound.lb for bound in self._bounds])
        self.ub = np.concatenate([bound.ub for bound in self._bounds])
        self.n_dims = len(self.lb)
        self._seed_bounds()

    def set_seed(self, seed: int = None) -> None:
        self.seed = seed
        self._seed_bounds()

    def _seed_bounds(self):
        # Preserve the original first variable's stream. Child 0 belongs to the optimizer.
        streams = np.random.SeedSequence(self.seed).spawn(len(self._bounds))
        self._optimizer_seed = streams[0]
        self._bounds[0].seed = self.seed
        for bound, stream in zip(self._bounds[1:], streams[1:]):
            bound.seed = None if self.seed is None else int(stream.generate_state(1, dtype=np.uint64)[0])

    def obj_func(self, x: np.ndarray) -> Union[List, Tuple, np.ndarray, int, float]:
        """Objective function

        Args:
            x (numpy.ndarray): Solution.

        Returns:
            float: Function value of `x`.
        """
        raise NotImplementedError

    def get_name(self) -> str:
        """
        Returns:
            string: The name of the problem
        """
        return self.name

    def get_class_name(self) -> str:
        """Get class name."""
        return self.__class__.__name__

    @staticmethod
    def _validate_solution_length(x, expected, kind):
        # Slicing a short solution would silently drop variables, and extra
        # values would be ignored, so require an exact one-dimensional match.
        shape = np.shape(x)
        if len(shape) != 1 or shape[0] != expected:
            raise ValueError(f"Expected {expected} values for {kind}, got shape {shape}.")
        return x

    @staticmethod
    def encode_solution_with_bounds(x, bounds):
        bounds = tuple(bounds)
        if isinstance(x, (str, bytes, dict)):
            raise ValueError(f"Expected {len(bounds)} values for encoded solution, got {type(x).__name__}.")
        try:
            values = tuple(x)
        except TypeError:
            raise ValueError(f"Expected {len(bounds)} values for encoded solution, got {type(x).__name__}.") from None
        if len(values) != len(bounds):
            raise ValueError(f"Expected {len(bounds)} values for encoded solution, got {len(values)}.")
        x_new = []
        for value, var in zip(values, bounds):
            encoded = np.atleast_1d(var.encode(value))
            Problem._validate_solution_length(encoded, var.n_vars, f"variable {var.name!r}")
            x_new.extend(encoded)
        return np.array(x_new)

    @staticmethod
    def _unique_bound_names(bounds):
        return Problem._unique_names([var.name for var in bounds])

    @staticmethod
    def _unique_names(names):
        """Keep the first occurrence of each name and add suffixes such as `_2` to the others."""
        names = list(names)
        reserved = set(names)
        if len(reserved) == len(names):
            return names

        used = set()
        next_suffix = {}
        for idx, name in enumerate(names):
            if name in used:
                suffix = next_suffix.get(name, 2)
                candidate = f"{name}_{suffix}"
                while candidate in reserved or candidate in used:
                    suffix += 1
                    candidate = f"{name}_{suffix}"
                names[idx] = candidate
                next_suffix[name] = suffix + 1
            used.add(names[idx])
        return names

    @staticmethod
    def decode_solution_with_bounds(x, bounds):
        # Materialize once so caller-provided iterators are decoded in full.
        bounds = tuple(bounds)
        x = Problem._validate_solution_length(x, sum(var.n_vars for var in bounds), "decoding")
        x_new, n_vars = {}, 0
        for name, var in zip(Problem._unique_bound_names(bounds), bounds):
            temp = var.decode(x[n_vars:n_vars + var.n_vars])
            if var.n_vars == 1:
                x_new[name] = temp[0]
            else:
                x_new[name] = temp
            n_vars += var.n_vars
        return x_new

    @staticmethod
    def correct_solution_with_bounds(x: Union[List, Tuple, np.ndarray], bounds: List) -> np.ndarray:
        bounds = tuple(bounds)
        x = Problem._validate_solution_length(x, sum(var.n_vars for var in bounds), "correction")
        x_new, n_vars = [], 0
        for var in bounds:
            x_new += list(var.correct(x[n_vars:n_vars+var.n_vars]))
            n_vars += var.n_vars
        return np.array(x_new)

    @staticmethod
    def generate_solution_with_bounds(bounds: Union[List, Tuple, np.ndarray], encoded: bool = True) -> Union[List, np.ndarray]:
        bounds = tuple(bounds)
        x = [var.generate() for var in bounds]
        if encoded:
            return Problem.encode_solution_with_bounds(x, bounds)
        return x

    def encode_solution(self, x: Union[List, tuple, np.ndarray]) -> np.ndarray:
        """
        Encode the real-world solution to optimized solution (real-value solution)

        Args:
            x (Union[List, tuple, np.ndarray]): One entry per variable in bounds order.
                Each entry must encode to exactly the number of dimensions of that variable.

        Returns:
            The real-value solution
        """
        return self.encode_solution_with_bounds(x, self.bounds)

    def decode_solution(self, x: np.ndarray) -> Dict:
        """
        Decode the encoded solution to real-world solution

        The first occurrence of a variable name keeps its name. Repeated names receive
        suffixes such as `_2`, skipping names already supplied in the bounds.

        Args:
            x (np.ndarray): The real-value solution

        Returns:
            The real-world (decoded) solution
        """
        return self.decode_solution_with_bounds(x, self.bounds)

    def correct_solution(self, x: np.ndarray) -> np.ndarray:
        """
        Correct the solution to valid bounds

        Args:
            x (np.ndarray): The real-value solution

        Returns:
            The corrected solution
        """
        return self.correct_solution_with_bounds(x, self.bounds)

    def generate_solution(self, encoded: bool = True) -> Union[List, np.ndarray]:
        """
        Generate the solution.

        Args:
            encoded (bool): Encode the solution or not

        Returns:
            the encoded/non-encoded solution for the problem
        """
        return self.generate_solution_with_bounds(self.bounds, encoded)

    def get_target(self, solution: np.ndarray) -> Target:
        """
        Args:
            solution: The real-value solution

        Returns:
            The target object
        """
        objs = self.obj_func(solution)
        return Target(objectives=objs, weights=self.obj_weights)
