import numpy as np
import pytest

from mealpy import ACO, OFA, PermutationVar


def test_aco_directed_cycle_deposits():
    problem = dict(bounds=PermutationVar(tuple("abcd")), cost_matrix=np.ones((4, 4)),
                   obj_func=lambda x: 2., log_to=None)
    model = ACO.OriginalACO(epoch=1, pop_size=7)
    model.solve(problem, seed=3, mode="swarm")
    expected = np.full((4, 4), 0.500001)
    for ant in model.pop:
        np.testing.assert_array_equal(np.sort(ant.solution), np.arange(4))
        expected[ant.solution, np.roll(ant.solution, -1)] += 0.5
    np.testing.assert_allclose(model.pheromone, expected)
    assert model.nfe_counter == 14


def test_aco_negative_objective_and_cost_validation():
    model = ACO.OriginalACO(epoch=3, pop_size=4)
    problem = dict(bounds=PermutationVar(tuple(range(5))), obj_func=lambda x: x[0] - 3., minmax="max", log_to=None)
    model.solve(problem, seed=1)
    assert np.all(model.pheromone > 0)
    with pytest.raises(ValueError, match="cost_matrix"):
        model.solve(dict(problem, cost_matrix=np.zeros((4, 4))))


@pytest.mark.parametrize("direction", ["min", "max"])
def test_ofa_rank_order_budget_and_reuse(sphere_problem, direction):
    sphere_problem["minmax"] = direction
    model = OFA.OriginalOFA(epoch=10, pop_size=5)
    solution = model.solve(sphere_problem, seed=12, termination={"max_fe": 25})
    assert model.nfe_counter == 25
    costs = [a.target.fitness for a in model.pop]
    assert costs == sorted(costs, reverse=direction == "max")
    repeated = model.solve(sphere_problem, seed=12, mode="swarm", termination={"max_fe": 25})
    np.testing.assert_array_equal(solution.solution, repeated.solution)
