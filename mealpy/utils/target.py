#!/usr/bin/env python
# Created by "Thieu" at 15:51, 05/10/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from typing import Union, List, Tuple
import numbers
import numpy as np


class Target:
    SUPPORTED_ARRAY = [tuple, list, np.ndarray]

    def __init__(self, objectives: Union[List, Tuple, np.ndarray, int, float] = None,
                 weights: Union[List, Tuple, np.ndarray, numbers.Number] = None) -> None:
        """
        Initialize the Target with a list of objectives and a fitness value.

        Parameters:
            objectives: The list of objective values.
            weights: The weights for calculating fitness value
        """
        self._objectives, self._weights, self._fitness = None, None, None
        self.set_objectives(objectives)
        self.calculate_fitness(weights)

    def copy(self) -> 'Target':
        return Target(self.objectives, self.weights)

    @property
    def objectives(self):
        """Returns the list of objective values."""
        return self._objectives

    def set_objectives(self, objs):
        if objs is None:
            raise ValueError(f"Invalid objectives. It should be a list, tuple, np.ndarray, int or float.")
        else:
            if type(objs) not in self.SUPPORTED_ARRAY:
                if isinstance(objs, numbers.Number):
                    objs = [objs]
                else:
                    raise ValueError(f"Invalid objectives. It should be a list, tuple, np.ndarray, int or float.")
            objs = np.array(objs).flatten()
        self._objectives = objs

    @property
    def weights(self):
        """Returns the list of weight values."""
        return self._weights

    def set_weights(self, weights):
        self._weights = self._normalize_weights(weights)

    def _normalize_weights(self, weights):
        n_objectives = len(self.objectives)
        if weights is None:
            return np.ones(n_objectives)
        if isinstance(weights, np.ndarray) and weights.ndim == 0:
            weights = weights.item()
        if isinstance(weights, numbers.Number):
            return np.full(n_objectives, weights)
        if type(weights) in self.SUPPORTED_ARRAY:
            weights = np.array(weights).flatten()
            if weights.size != n_objectives:
                raise ValueError(f"`weights` length {weights.size} does not match number of objectives {n_objectives}.")
            return weights
        raise ValueError("Invalid weights. Expected None, a number, a list, a tuple, or a NumPy array.")

    @property
    def fitness(self):
        """Returns the fitness value."""
        return self._fitness

    def calculate_fitness(self, weights: Union[List, Tuple, np.ndarray, numbers.Number, None]) -> None:
        """
        Update the stored weights and scalar fitness together.
        None assigns weight 1 to every objective. A scalar is broadcast to all objectives.
        Array-like weights are flattened and must supply one weight per objective.
        """
        normalized = self._normalize_weights(weights)
        fitness = np.dot(normalized, self.objectives)
        self._weights = normalized
        self._fitness = fitness

    def __str__(self):
        return f"Objectives: {self.objectives}, Fitness: {self.fitness}"
