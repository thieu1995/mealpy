"""Adaptation, population schedules and restarts in the bound-constrained track."""

import numpy as np
import pytest

from mealpy import AGSK, FloatVar, J2020


def test_junior_neighbors_at_interior_and_extreme_ranks():
    # The best and worst ranks take both neighbors from the same side.
    better, worse = AGSK.OriginalAGSK._junior_neighbors(5)
    np.testing.assert_array_equal(better, [1, 0, 1, 2, 2])
    np.testing.assert_array_equal(worse, [2, 2, 3, 4, 3])


def test_agsk_gain_floor_and_no_success():
    share = AGSK.OriginalAGSK._gain_shares
    np.testing.assert_allclose(share([0, 2, 3], [0., 0., 0.]), [0.25] * 4)
    np.testing.assert_allclose(share([0, 1, 1], [1., 1., 2.]), [0.25, 0.65, 0.05, 0.05])


def test_agsk_nonlinear_reduction_and_knowledge_inheritance(sphere_problem):
    model = AGSK.OriginalAGSK(epoch=4, pop_size=40)
    sphere_problem.update(obj_func=lambda x: 1., save_population=True)
    model.solve(sphere_problem, seed=45)
    # N(t) = 40 - 28 * t ** (1 - t), rounded to the nearest integer.
    populations = model.history.list_population
    assert [len(pop) for pop in populations] == [30, 20, 14, 12]
    assert model.nfe_counter == 40 + 40 + 30 + 20 + 14
    expected = 0.25 + (np.array([0.85, 0.05, 0.05, 0.05]) - 0.25) * 0.95 ** 3
    np.testing.assert_allclose(model.probabilities, expected)
    for agent in model.pop:
        assert 0 < agent.knowledge_rate <= 20
        assert any(np.array_equal(agent.solution, a.solution) and agent.knowledge_rate == a.knowledge_rate for a in populations[0])


def test_j2020_split_equal_evaluation_counts_and_migration(sphere_problem):
    model = J2020.OriginalJ2020(epoch=1, pop_size=40)
    starts = np.random.default_rng(22).uniform(1., 2., (40, 5))
    starts[3] = 0.
    model.solve(sphere_problem, seed=38, starting_solutions=starts)
    assert (model.big_size, model.small_size) == (35, 5)
    assert model.nfe_counter == 40 + 2 * 35
    assert min(a.target.fitness for a in model.pop[35:]) == 0.
    assert not np.shares_memory(model.pop[3].solution, model.pop[35].solution)
    for index in range(model.pop_size):
        donors = model._donors(index, index < 35)
        assert len({*donors, index}) == 4
        if index >= 35:
            assert min(donors) >= 35


def test_j2020_crowding_competes_with_nearest_member(monkeypatch):
    model = J2020.OriginalJ2020(epoch=1, pop_size=8)
    starts = np.array([[-2.], [-1.], [1.5], [3.], [0.1], [0.3], [0.4], [0.5]])
    problem = dict(bounds=FloatVar(lb=[-5.], ub=[5.]), obj_func=lambda x: x @ x, log_to=None)
    monkeypatch.setattr(model, "_trial", lambda index, big: model.generate_agent(np.array([1.4])))
    model.solve(problem, seed=9, starting_solutions=starts)
    np.testing.assert_allclose([a.solution[0] for a in model.pop[:4]], [-2., -1., 1.4, 3.])


def test_j2020_dual_restart_respects_budget_and_preserves_elite(sphere_problem):
    model = J2020.OriginalJ2020(epoch=3, pop_size=40)
    sphere_problem["obj_func"] = lambda x: 1.
    best = model.solve(sphere_problem, seed=17, termination={"max_fe": 112})
    assert model.restarts == [1, 1]
    assert model.nfe_counter == 112
    assert best.target.fitness == 1.
    assert all(np.isfinite(a.target.fitness) for a in model.pop)
    with pytest.raises(ValueError, match="pop_size"):
        J2020.OriginalJ2020(pop_size=7)
