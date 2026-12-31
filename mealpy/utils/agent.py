#!/usr/bin/env python
# Created by "Thieu" at 04:18, 28/09/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from mealpy.utils.target import Target


def copy_state(value):
    """
    Copy a mutable piece of an agent's state so that a copied agent cannot rewrite the original one.

    Args:
        value: A solution, a Target, a kwargs value or any other attribute of an agent.
    """
    if isinstance(value, Target):
        return value.copy()
    if isinstance(value, (np.ndarray, list, dict, set)):
        return value.copy()
    return value


class Agent:
    ID = 0

    def __init__(self, solution: np.ndarray = None, target: Target = None, **kwargs) -> None:
        self.solution = solution
        self.target = target
        self.set_kwargs(kwargs)
        self.kwargs = kwargs
        self.id = self.increase()

    @classmethod
    def increase(cls) -> int:
        cls.ID += 1
        return cls.ID

    def set_kwargs(self, kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def copy(self) -> 'Agent':
        # Copy mutable state: several optimizers mutate a copied agent's
        # solution, velocity or local target in place, which must not rewrite
        # the original agent -- e.g. HBO ended up reporting a fitness that
        # did not belong to its returned solution.
        solution = copy_state(self.solution)
        target = copy_state(self.target)
        # Copy the other attributes once, then reuse the same copy for the
        # matching kwargs key so a copied attribute and its kwargs entry are
        # the same object, and stay in sync with each other.
        state = {attr: copy_state(value) for attr, value in vars(self).items()
                 if attr not in ['target', 'solution', 'id', 'kwargs']}
        kwargs = {key: state[key] for key in self.kwargs}
        agent = Agent(solution, target, **kwargs)
        for attr, value in state.items():
            setattr(agent, attr, value)
        return agent

    def update_agent(self, solution: np.ndarray, target: Target) -> None:
        self.solution = solution
        self.target = target

    def update(self, **kwargs) -> None:
        for attr, value in kwargs.items():
            setattr(self, attr, value)

    def sync_if_duplicate(self, other: "Agent") -> bool:
        """
        Copy a known target only for identical, initialized positions.

        Returns:
            bool: True if duplicate (and target updated), False otherwise.
        """
        if self.solution is not None and self == other and other.target is not None:
            self.target = other.target.copy()
            return True
        return False

    def _compare_fitness(self, other: "Agent", minmax: str = "min") -> int:
        """
        Compare fitness between self and other.

        Returns:
            -1 if self is better
             0 if equal
             1 if other is better
        """
        if np.isnan(self.target.fitness):
            return 0 if np.isnan(other.target.fitness) else 1
        if np.isnan(other.target.fitness):
            return -1
        if self.target.fitness == other.target.fitness:
            return 0
        if minmax == "min":
            return -1 if self.target.fitness < other.target.fitness else 1
        else:
            return -1 if self.target.fitness > other.target.fitness else 1

    def get_better_solution(self, other: "Agent", minmax: str = "min") -> "Agent":
        """
        Return better solution

        Args:
            other: The compared agent
            minmax: The problem
        """
        return self if self._compare_fitness(other, minmax) <= 0 else other

    def is_better_than(self, other: "Agent", minmax: str = "min") -> bool:
        """
        Compare the current agent with other agent. Return True if current agent is better and False otherwise

        Args:
            other: The compared agent
            minmax: The problem
        """
        return self._compare_fitness(other, minmax) == -1

    def __repr__(self):     # represent
        return f"id: {self.id}, target: {self.target}, solution: {self.solution}"

    def __eq__(self, other):
        """Compare exact positions. Uninitialized agents are distinct until assigned a solution."""
        if not isinstance(other, Agent):
            return NotImplemented
        if self is other:
            return True
        if self.solution is None or other.solution is None:
            return False
        return np.array_equal(self.solution, other.solution)

    def __hash__(self):
        """Hash the current position. Keep it unchanged while using an agent as a key."""
        if self.solution is None:
            return object.__hash__(self)
        solution = np.asarray(self.solution)
        return hash((solution.shape, tuple(solution.flat)))
