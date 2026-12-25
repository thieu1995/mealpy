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


def test_agent_equality_requires_same_shape():
    # np.allclose broadcasts, so a 2-D solution used to compare equal to a
    # 1-element one (and sync_if_duplicate would copy its target across).
    agent = Agent(solution=np.array([1.0, 1.0]))
    assert agent != Agent(solution=np.array([1.0]))
    assert agent != Agent(solution=np.array([[1.0], [1.0]]))
    assert agent == Agent(solution=np.array([1.0, 1.0]))
    assert agent.sync_if_duplicate(Agent(solution=np.array([1.0]))) is False


def test_agent_equality_and_hash_without_solution():
    # Agent() defaults solution to None; comparing or hashing such agents
    # used to raise TypeError from inside numpy.
    assert Agent() == Agent()
    assert Agent() != Agent(solution=np.array([1.0]))
    assert hash(Agent()) == hash(Agent())
    assert len({Agent(), Agent()}) == 1


def test_agent_hash_matches_equality_for_same_shape():
    agent = Agent(solution=np.array([1.0, 2.0]))
    same = Agent(solution=np.array([1.0, 2.0]))
    assert agent == same
    assert hash(agent) == hash(same)
    assert len({agent, same}) == 1
    # A 2-D solution used to be unhashable (tuple of ndarrays).
    grid = Agent(solution=np.array([[1.0], [2.0]]))
    assert hash(grid) == hash(Agent(solution=np.array([[1.0], [2.0]])))
    assert grid != agent
