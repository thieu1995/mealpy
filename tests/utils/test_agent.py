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
