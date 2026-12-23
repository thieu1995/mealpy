"""Regression tests for optimizer updates on continuous and discrete positions."""

import numpy as np
import pytest

from mealpy import AOO, BFO, EVO, NRO, TS, FloatVar, PermutationVar


def cost(solution):
    return float(1 + np.sum((solution - np.arange(len(solution))) ** 2))


def make_problem(bounds, objective=cost, minmax="min"):
    return dict(bounds=bounds, obj_func=objective, minmax=minmax, log_to=None, save_population=True)


def assert_consistent(model, objective=cost):
    for agent in [model.g_best, *model.pop]:
        assert np.all(np.isfinite(agent.solution))
        assert agent.target.fitness == pytest.approx(objective(agent.solution))


@pytest.mark.parametrize("mode", ["single", "swarm"])
def test_abfo_refills_population_when_every_agent_has_the_same_solution(mode):
    problem = make_problem(PermutationVar((0, 1)))
    model = BFO.ABFO(epoch=3, pop_size=10)
    starts = np.tile([0., 1.], (model.pop_size, 1))
    model.solve(problem, mode=mode, seed=43, starting_solutions=starts)

    assert len(model.pop) == model.pop_size
    assert all(len(pop) == model.pop_size for pop in model.history.list_population)
    assert_consistent(model)
    for agent in model.pop:
        assert agent.local_target.fitness == pytest.approx(cost(agent.local_solution))


def constant_zero(solution):
    return 0.0


def test_abfo_handles_zero_adaptation_and_zero_total_fitness():
    model = BFO.ABFO(epoch=3, pop_size=10, N_adapt=0)
    with np.errstate(divide="raise", invalid="raise"):
        model.solve(make_problem(FloatVar(lb=[-2.] * 3, ub=[2.] * 3), constant_zero), seed=43)
    assert len(model.pop) == model.pop_size
    assert_consistent(model, constant_zero)


@pytest.mark.parametrize("n_dims", [1, 3])
def test_aoo_samples_a_levy_vector_per_agent(n_dims):
    model = AOO.OriginalAOO(epoch=3, pop_size=20)
    model.solve(make_problem(FloatVar(lb=[-5.] * n_dims, ub=[5.] * n_dims)), seed=43)
    assert model.nfe_counter == model.pop_size * (model.epoch + 1)
    assert_consistent(model)


def test_aoo_supports_negative_upper_bounds():
    model = AOO.OriginalAOO(epoch=3, pop_size=20)
    bounds = FloatVar(lb=[-5., -4.], ub=[-1., -2.])
    model.solve(make_problem(bounds), seed=43)
    assert_consistent(model)
    for agent in model.pop:
        assert np.all((agent.solution >= bounds.lb) & (agent.solution <= bounds.ub))


@pytest.mark.parametrize("mode", ["single", "swarm"])
@pytest.mark.parametrize("optimizer", [EVO.OriginalEVO, NRO.OriginalNRO])
def test_optimizer_updates_keep_permutations_valid(optimizer, mode):
    model = optimizer(epoch=4, pop_size=20)
    bounds = PermutationVar(tuple(range(6)))
    model.solve(make_problem(bounds), mode=mode, seed=43)
    assert_consistent(model)
    for agent in [model.g_best, *model.pop]:
        np.testing.assert_array_equal(np.sort(agent.solution), np.arange(6))


def test_evo_handles_equal_fitness_in_maximization():
    model = EVO.OriginalEVO(epoch=2, pop_size=10)
    with np.errstate(divide="raise", invalid="raise"):
        model.solve(make_problem(FloatVar(lb=[-2.] * 3, ub=[2.] * 3), constant_zero, minmax="max"), seed=43)
    assert_consistent(model, constant_zero)


@pytest.mark.parametrize("n_dims", [1, 3])
def test_nro_levy_steps_match_position_dimensions(n_dims):
    model = NRO.OriginalNRO(epoch=3, pop_size=10)
    bounds = FloatVar(lb=[-1.] * n_dims, ub=[1.] * n_dims)
    starts = np.zeros((model.pop_size, n_dims))
    model.solve(make_problem(bounds), starting_solutions=starts, seed=43)
    assert model.nfe_counter == model.pop_size * (1 + 3 * model.epoch)
    assert_consistent(model)


@pytest.mark.parametrize("mode", ["single", "swarm"])
def test_tabu_search_keeps_current_solution_when_every_move_is_filtered(mode):
    model = TS.OriginalTS(epoch=4, pop_size=2, perturbation_scale=1e-8)
    starts = np.array([[0., 1., 2.], [2., 1., 0.]])
    best = model.solve(make_problem(PermutationVar((0, 1, 2))), mode=mode, seed=43, starting_solutions=starts)
    np.testing.assert_array_equal(best.solution, starts[0])
    assert model.nfe_counter == model.pop_size
    assert len(model.history.list_global_best) == model.epoch
    assert np.all(np.isfinite(model.history.list_exploration))
    assert_consistent(model)


def test_tabu_search_can_move_after_an_epoch_without_candidates():
    model = TS.OriginalTS(epoch=2, pop_size=2, neighbour_size=2)
    starts = np.array([[0., 1., 2.], [2., 1., 0.]])
    candidates = iter([starts[0], starts[0], [1., 0., 2.], starts[0]])

    # Force the first neighborhood to contain only the current position.
    model.correct_solution = lambda _: np.asarray(next(candidates))
    model.solve(make_problem(PermutationVar((0, 1, 2))), seed=43, starting_solutions=starts)
    assert model.nfe_counter == model.pop_size + 1
    np.testing.assert_array_equal(model.x, [1., 0., 2.])
    assert_consistent(model)
