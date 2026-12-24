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


def _sphere_problem(n_dims, **kwargs):
    bounds = FloatVar(lb=[-10] * n_dims, ub=[10] * n_dims)
    return dict(obj_func=lambda solution: np.sum(solution ** 2), bounds=bounds, minmax="min", log_to=None, **kwargs)


def _assert_valid(agents, n_dims):
    for agent in agents:
        assert agent.solution.shape == (n_dims,)
        assert np.all(np.abs(agent.solution) <= 10)
        assert agent.target.fitness == pytest.approx(np.sum(agent.solution ** 2))


@pytest.mark.parametrize("mode", ["single", "swarm"])
@pytest.mark.parametrize("selection", ["tournament", "roulette", "random"])
@pytest.mark.parametrize("pop_size", [5, 6, 9, 10, 11, 21])
def test_original_ga_small_and_odd_populations(pop_size, selection, mode):
    epoch = 4
    model = GA.OriginalGA(epoch=epoch, pop_size=pop_size, selection=selection)
    model.solve(_sphere_problem(5, save_population=True), mode=mode, seed=1)
    assert len(model.pop) == pop_size
    assert [len(pop) for pop in model.history.list_population] == [pop_size] * len(model.history.list_population)
    assert model.nfe_counter == pop_size * (epoch + 1)
    _assert_valid(model.pop, 5)


@pytest.mark.parametrize("strategy", [0, 1])
@pytest.mark.parametrize("model_class", [GA.EliteSingleGA, GA.EliteMultiGA])
def test_elite_ga_tournament_with_a_small_population(model_class, strategy):
    model = model_class(epoch=3, pop_size=5, selection="tournament", strategy=strategy)
    model.solve(_sphere_problem(5), seed=1)
    assert len(model.pop) == 5
    _assert_valid(model.pop, 5)


@pytest.mark.parametrize("model_class", [GA.BaseGA, GA.OriginalGA, GA.SingleGA, GA.MultiGA, GA.EliteSingleGA, GA.EliteMultiGA])
def test_ga_roulette_with_one_positive_weight(model_class, monkeypatch):
    # Only the all-zero solution has a positive weight, so sampling again never finds a second parent.
    epoch, pop_size = 3, 20
    model = model_class(epoch=epoch, pop_size=pop_size, selection="roulette")
    n_zeros = getattr(model, "n_elite_best", 0) + 1     # The best elites are not in the selection pool
    starts = np.ones((pop_size, 5))
    starts[:n_zeros] = 0
    calls = []
    select = model.get_index_roulette_wheel_selection

    def limited_select(list_fitness):
        calls.append(1)
        assert len(calls) <= 2 * pop_size * epoch, "The selection samples again and again."
        return select(list_fitness)

    monkeypatch.setattr(model, "get_index_roulette_wheel_selection", limited_select)
    model.solve(_sphere_problem(5), starting_solutions=starts, seed=1)
    assert len(model.pop) == pop_size


@pytest.mark.parametrize("best", [0, 7, 19])
def test_ga_roulette_falls_back_to_the_other_solutions(best):
    model = GA.BaseGA(epoch=1, pop_size=20, selection="roulette")
    model.check_problem(_sphere_problem(1), seed=1)
    fitness = np.ones(20)
    fitness[best] = 0
    seconds = set()
    for _ in range(500):
        first, second = model.get_two_indexes_roulette__(fitness)
        assert first == best
        seconds.add(second)
    assert seconds == set(range(20)) - {best}


@pytest.mark.parametrize("n_dims", [1, 2, 3, 4])
@pytest.mark.parametrize("crossover", ["one_point", "multi_points"])
def test_ga_crossover_with_few_dimensions(crossover, n_dims):
    model = GA.OriginalGA(epoch=3, pop_size=6, crossover=crossover)
    model.pc = 1.0      # Always use the crossover
    model.solve(_sphere_problem(n_dims), seed=1)
    _assert_valid(model.pop, n_dims)

    dad, mom = np.zeros(n_dims), np.ones(n_dims)
    children = set()
    for _ in range(100):
        child1, child2 = model.crossover_process__(dad, mom)
        assert np.array_equal(child1 + child2, dad + mom)
        assert not np.shares_memory(child1, dad) and not np.shares_memory(child2, mom)
        children.add(tuple(child1))
    expected = {
        "one_point": {1: {(0,)}, 2: {(0, 1)}, 3: {(0, 1, 1), (0, 0, 1)}, 4: {(0, 1, 1, 1), (0, 0, 1, 1), (0, 0, 0, 1)}},
        "multi_points": {1: {(0,)}, 2: {(0, 1)}, 3: {(0, 1, 0)}, 4: {(0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 1, 0)}},
    }
    assert children == expected[crossover][n_dims]


@pytest.mark.parametrize("n_dims", [1, 2, 3])
@pytest.mark.parametrize("model_class, kwargs", [
    (GA.OriginalGA, {"mutation_multipoints": True, "mutation": "swap"}),
    (GA.OriginalGA, {"mutation_multipoints": False, "mutation": "swap"}),
    (GA.OriginalGA, {"mutation_multipoints": False, "mutation": "inversion"}),
    (GA.OriginalGA, {"mutation_multipoints": False, "mutation": "scramble"}),
    (GA.SingleGA, {"mutation": "swap"}),
    (GA.SingleGA, {"mutation": "inversion"}),
    (GA.SingleGA, {"mutation": "scramble"}),
    (GA.MultiGA, {"mutation": "swap"}),
])
def test_ga_mutation_with_few_dimensions(model_class, kwargs, n_dims):
    model = model_class(epoch=3, pop_size=6, **kwargs)
    model.solve(_sphere_problem(n_dims), seed=1)
    _assert_valid(model.pop, n_dims)
    child = np.arange(n_dims, dtype=float)
    assert np.array_equal(np.sort(model.mutation_process__(child.copy())), child)


@pytest.mark.parametrize("n_dims", [1, 6])
@pytest.mark.parametrize("model_class, kwargs", [
    (GA.BaseGA, {"mutation": "swap"}),
    (GA.BaseGA, {"mutation_multipoints": False, "mutation": "swap"}),
    (GA.BaseGA, {"mutation_multipoints": False, "mutation": "flip"}),
    (GA.OriginalGA, {"mutation": "swap"}),
    (GA.SingleGA, {"mutation": "swap"}),
    (GA.MultiGA, {"mutation": "swap"}),
    (GA.EliteSingleGA, {"mutation": "swap", "strategy": 0}),
    (GA.EliteSingleGA, {"mutation": "swap", "strategy": 1}),
    (GA.EliteMultiGA, {"mutation": "swap", "strategy": 0}),
    (GA.EliteMultiGA, {"mutation": "swap", "strategy": 1}),
])
def test_ga_without_crossover_keeps_all_parents(model_class, kwargs, n_dims):
    model = model_class(epoch=1, pop_size=20, **kwargs)
    model.solve(_sphere_problem(n_dims), seed=1)
    model.pc = 0.0      # Never use the crossover, so the mutation gets the selected parents
    parents = list(model.pop)
    before = [(agent.solution.copy(), agent.target.fitness) for agent in parents]
    model.evolve(2)
    # Look at every parent, also at those that are not in the new population.
    for agent, (solution, fitness) in zip(parents, before):
        assert np.array_equal(agent.solution, solution)
        assert agent.target.fitness == fitness
