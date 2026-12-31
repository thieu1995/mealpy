#!/usr/bin/env python
# --------------------------------------------------%

import numpy as np

from mealpy.utils.agent import Agent
from mealpy.utils.target import Target


def test_agent_copy_does_not_share_solution():
    agent = Agent(solution=np.array([1.0, 2.0]), target=Target([5.0]),
                  velocity=np.array([0.1, 0.2]))
    copied = agent.copy()
    copied.solution[0] = 99.0
    copied.velocity[0] = 99.0
    assert agent.solution[0] == 1.0
    assert agent.velocity[0] == 0.1
    assert copied.target.fitness == agent.target.fitness


def test_agent_copy_does_not_share_list_solution():
    agent = Agent(solution=[1.0, 2.0], target=Target([5.0]))
    copied = agent.copy()
    copied.solution[0] = 99.0
    assert agent.solution[0] == 1.0


def test_agent_copy_does_not_share_local_target():
    # PSO stores a mutable local_target/local_solution on the agent.
    agent = Agent(solution=np.array([1.0, 2.0]), target=Target([5.0]))
    agent.local_solution = np.array([1.0, 2.0])
    agent.local_target = Target([5.0])
    copied = agent.copy()
    copied.local_target.objectives[0] = 99.0
    copied.local_solution[0] = 99.0
    assert agent.local_target.objectives[0] == 5.0
    assert agent.local_solution[0] == 1.0


def test_agent_copy_kwargs_match_current_attributes():
    agent = Agent(solution=np.array([1.0, 2.0]), target=Target([5.0]),
                  velocity=np.array([0.1, 0.2]))
    # Reassignment after __init__ must be reflected in the copy, and the
    # attribute and kwargs entry must be one and the same copied array.
    agent.velocity = np.array([0.3, 0.4])
    copied = agent.copy()
    assert copied.velocity is copied.kwargs["velocity"]
    np.testing.assert_array_equal(copied.velocity, [0.3, 0.4])
    copied.velocity[0] = 99.0
    assert copied.kwargs["velocity"][0] == 99.0
    assert agent.velocity[0] == 0.3
    assert agent.kwargs["velocity"][0] == 0.1


def test_save_population_snapshot_is_isolated_from_live_agents():
    from mealpy import PSO, FloatVar

    problem = {
        "obj_func": lambda solution: float(np.sum(solution ** 2)),
        "bounds": FloatVar(lb=[-5.0] * 3, ub=[5.0] * 3),
        "minmax": "min",
        "log_to": None,
        "save_population": True,
    }
    model = PSO.OriginalPSO(epoch=2, pop_size=10)
    model.solve(problem, seed=42)
    saved = [agent for pop in model.history.list_population for agent in pop]
    assert saved
    snapshot = [(agent.solution.copy(), agent.target.fitness) for agent in saved]
    for agent in model.pop:
        agent.solution[:] = 99.0
    for agent, (solution, fitness) in zip(saved, snapshot):
        np.testing.assert_array_equal(agent.solution, solution)
        assert agent.target.fitness == fitness
        assert agent.target.fitness == np.sum(agent.solution ** 2)


def test_agent_copy_without_target():
    agent = Agent(solution=np.array([1.0, 2.0]))
    copied = agent.copy()
    copied.solution[0] = 99.0
    assert agent.solution[0] == 1.0
    assert copied.target is None


def test_returned_fitness_belongs_to_returned_solution():
    # HBO mutated copied agents in place, FOA evaluated the pre-transform
    # position, and OriginalSBO updated targets without moving solutions;
    # all three returned a fitness that did not match the solution.
    from mealpy import FOA, HBO, SBO, FloatVar

    problem = {
        "obj_func": lambda solution: float(np.sum(solution ** 2)),
        "bounds": FloatVar(lb=[-5.0] * 3, ub=[5.0] * 3),
        "minmax": "min",
        "log_to": None,
    }
    for model in [
        HBO.OriginalHBO(epoch=3, pop_size=10),
        FOA.OriginalFOA(epoch=3, pop_size=10),
        FOA.WhaleFOA(epoch=3, pop_size=10),
        SBO.OriginalSBO(epoch=3, pop_size=10),
    ]:
        g_best = model.solve(problem, seed=42)
        assert g_best.target.fitness == np.sum(g_best.solution ** 2)


def test_in_place_mutation_keeps_fitness_paired_with_solution():
    # OriginalAAA and OriginalTHRO edited a stored agent's solution in
    # place, and BeesA/SingleGA could edit a parent's array, leaving a
    # fitness that belonged to a different solution. Not every seed
    # showed it, so use seeds that previously returned a wrong g_best
    # (AAA: 61/100 wrong, THRO: 11/100 wrong at epoch=6, pop_size=20).
    from mealpy import AAA, BeesA, GA, THRO, FloatVar

    problem = {
        "obj_func": lambda solution: float(np.sum(solution ** 2)),
        "bounds": FloatVar(lb=[-5.0] * 4, ub=[5.0] * 4),
        "minmax": "min",
        "log_to": None,
    }
    cases = [
        (AAA.OriginalAAA, (1, 2, 3)),
        (THRO.OriginalTHRO, (6, 11, 25)),
        (BeesA.OriginalBeesA, (1, 2)),
        (BeesA.ProbBeesA, (1, 2)),
        (GA.SingleGA, (1, 2)),
    ]
    for optimizer, seeds in cases:
        for seed in seeds:
            model = optimizer(epoch=6, pop_size=20)
            g_best = model.solve(problem, seed=seed)
            for agent in [g_best, *model.pop]:
                assert abs(agent.target.fitness - np.sum(agent.solution ** 2)) < 1e-9


def test_only_identical_positions_can_share_fitness():
    source = Agent(solution=np.array([1.0]), target=Target(5.))
    for solution in ([1.0000009], [1., 1.], [[1.]], None):
        agent = Agent(solution=solution, target=Target(8.))
        assert agent != source
        assert len({agent, source}) == 2
        assert not agent.sync_if_duplicate(source)
        assert agent.target.fitness == 8.
    same = Agent(solution=[1.])
    assert len({same, source}) == 1
    assert same.sync_if_duplicate(source)
    assert same.target.fitness == 5.
    assert same.target is not source.target
    assert not same.sync_if_duplicate(Agent(solution=[1.]))
    assert same.target.fitness == 5.


def test_uninitialized_agents_are_distinct():
    first, second = Agent(), Agent(target=Target(7.))
    assert first == first
    assert len({first, second}) == 2
    assert not first.sync_if_duplicate(second)


def test_agent_prefers_an_evaluated_solution_over_nan():
    valid, invalid = Agent(target=Target(0.)), Agent(target=Target(np.nan))
    for direction in ("min", "max"):
        assert valid.is_better_than(invalid, direction)
        assert not invalid.is_better_than(valid, direction)
        assert valid.get_better_solution(invalid, direction) is valid
        assert invalid.get_better_solution(valid, direction) is valid
