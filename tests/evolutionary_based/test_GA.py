#!/usr/bin/env python
# Created by "Thieu" at 11:10, 17/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import pytest

from mealpy import FloatVar, GA, Optimizer


@pytest.fixture(scope="module")  # scope: Call only 1 time at the beginning
def problem():
    def objective_function(solution):
        return np.sum(solution ** 2)

    problem = {
        "obj_func": objective_function,
        "bounds": FloatVar(lb=[-10, -15, -4, -2, -8], ub=[10, 15, 12, 8, 20]),
        "minmax": "min",
    }
    return problem


def test_GA_results(problem):
    models = [
        GA.BaseGA(epoch=10, pop_size=50, pc=0.9, pm=0.01),
    ]
    for model in models:
        g_best = model.solve(problem)
        assert isinstance(model, Optimizer)
        assert isinstance(g_best.solution, np.ndarray)
        assert len(g_best.solution) == len(model.problem.lb)


class _ReversedCutsGenerator:
    """Generator stub whose two cut points come out in descending order."""

    def choice(self, *args, **kwargs):
        return np.array([8, 2])

    def shuffle(self, x):
        x[:] = x[::-1]


def test_ga_inversion_and_scramble_sort_cut_points():
    # With unsorted cuts, child[8:2] is empty and the mutation silently
    # did nothing. The segment between the cuts must be mutated instead.
    problem = {
        "obj_func": lambda solution: np.sum(solution ** 2),
        "bounds": FloatVar(lb=[-10] * 10, ub=[10] * 10),
        "minmax": "min",
        "log_to": None,
    }
    for mutation in ["inversion", "scramble"]:
        model = GA.SingleGA(epoch=1, pop_size=10, mutation=mutation, seed=0)
        model.solve(problem)
        model.generator = _ReversedCutsGenerator()
        child = np.arange(10, dtype=float)
        mutated = model.mutation_process__(child.copy())
        expected = child.copy()
        expected[2:8] = expected[2:8][::-1]
        assert np.array_equal(mutated, expected)


def test_original_ga_improves_the_initial_population():
    problem = {
        "obj_func": lambda solution: np.sum(solution ** 2),
        "bounds": FloatVar(lb=[-10] * 10, ub=[10] * 10),
        "minmax": "min",
        "log_to": None,
    }
    model = GA.OriginalGA(epoch=50, pop_size=20)
    g_best = model.solve(problem, seed=1)
    assert model.nfe_counter > 20
    assert g_best.target.fitness < model.history.list_global_best_fit[0]


@pytest.mark.parametrize("model_class", [GA.BaseGA, GA.OriginalGA, GA.SingleGA, GA.EliteSingleGA, GA.MultiGA, GA.EliteMultiGA])
def test_ga_mutation_keeps_the_parents(model_class):
    # The solution of an agent must still have the fitness that was calculated for it.
    def objective_function(solution):
        return np.sum((solution - np.arange(6)) ** 2)

    problem = {
        "obj_func": objective_function,
        "bounds": FloatVar(lb=[-10] * 6, ub=[10] * 6),
        "minmax": "min",
        "log_to": None,
    }
    model = model_class(epoch=10, pop_size=20, pc=0.5, mutation="swap")
    g_best = model.solve(problem, seed=1)
    for agent in [g_best] + model.pop:
        assert objective_function(agent.solution) == pytest.approx(agent.target.fitness)
