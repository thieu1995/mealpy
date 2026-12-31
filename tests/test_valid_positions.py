"""The objective function has to get finite positions inside the bounds, for every kind of fitness value."""

from functools import partial

import numpy as np
import pytest

from mealpy import (
    AAA, BSO, CEO, EHO, FDA, GWO, HCO, HO, ICA, INFO, KLA, KOA, SA, SMO, TWO, VCS, WCA, BeesA, FloatVar, LSHADEcnEpSin,
    ASO, BFO, BSA, COA, HGSO, IMODE, MA, RIME, SquirrelSA,
)
from mealpy.utils.agent import Agent


OBJECTIVES = dict(
    sphere=lambda x: np.sum((x - 1.3) ** 2),
    both_signs=lambda x: np.sum((x - 1.3) ** 2) - 60,
    optimum_at_bounds=lambda x: np.sum(x),
    steps=lambda x: np.round(np.sum((x - 1.3) ** 2) / 10),
    zero=lambda x: 0.0,
)


def solve(optimizer, objective, n_dims=6, epoch=40, pop_size=42):
    """Return the model, the best agent and all positions that were evaluated."""
    positions = []

    def evaluate(solution):
        positions.append(np.array(solution, dtype=float))
        return float(objective(np.nan_to_num(solution)))

    problem = dict(bounds=FloatVar(lb=(-5.,) * n_dims, ub=(10.,) * n_dims), obj_func=evaluate, log_to=None)
    model = optimizer(epoch=epoch, pop_size=pop_size)
    best = model.solve(problem, seed=5)
    return model, best, np.array(positions)


def assert_valid(positions):
    assert np.all(np.isfinite(positions))
    assert positions.min() >= -5 and positions.max() <= 10


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("optimizer", [
    BSO.ImprovedBSO, BSO.OriginalBSO, CEO.OriginalCEO, EHO.OriginalEHO, FDA.OriginalFDA, HCO.OriginalHCO, HO.OriginalHO,
    ICA.OriginalICA, INFO.OriginalINFO, KLA.OriginalKLA, KOA.OriginalKOA, SMO.DevSMO, SquirrelSA.OriginalSquirrelSA,
    TWO.EnhancedTWO, VCS.DevVCS, VCS.OriginalVCS, WCA.OriginalWCA,
], ids=lambda optimizer: optimizer.__name__)
def test_evaluated_positions_are_valid(optimizer, objective):
    _, best, positions = solve(optimizer, OBJECTIVES[objective])
    assert_valid(positions)
    assert best.target.fitness == pytest.approx(OBJECTIVES[objective](best.solution))


@pytest.mark.parametrize("optimizer", [
    partial(SA.GaussianSA, scale=2.0), partial(SA.OriginalSA, step_size=2.0),
], ids=["GaussianSA", "OriginalSA"])
def test_simulated_annealing_stays_inside_the_bounds(optimizer):
    _, best, positions = solve(optimizer, OBJECTIVES["optimum_at_bounds"], epoch=200)
    assert_valid(positions)
    assert best.target.fitness >= -30


@pytest.mark.parametrize("n_dims", [1, 2])
@pytest.mark.parametrize("optimizer", [
    AAA.OriginalAAA, BeesA.CleverBookBeesA, GWO.CG_GWO, LSHADEcnEpSin.OriginalLSHADEcnEpSin,
], ids=lambda optimizer: optimizer.__name__)
def test_problems_with_one_or_two_variables(optimizer, n_dims):
    _, best, positions = solve(optimizer, OBJECTIVES["sphere"], n_dims=n_dims)
    assert_valid(positions)
    assert best.target.fitness < 0.1


def test_ica_keeps_the_number_of_countries():
    model, _, positions = solve(ICA.OriginalICA, OBJECTIVES["sphere"], epoch=60)
    colonies = [colony for empire in model.empires.values() for colony in empire]
    assert len(model.pop_empires) == len(model.empires)
    assert len(model.pop_empires) + len(colonies) == len({id(agent) for agent in colonies + model.pop_empires}) == 42
    # Every country moves once in an epoch, and about 5% of the colonies have a revolution
    assert len(positions) < 1.15 * 61 * 42


@pytest.mark.parametrize("pop_size", [10, 42, 100, 200])
def test_vcs_weights_add_up_to_one(pop_size):
    model = VCS.OriginalVCS(epoch=5, pop_size=pop_size)
    model.check_problem(dict(bounds=FloatVar(lb=(-5.,) * 3, ub=(10.,) * 3), obj_func=np.sum, log_to=None), seed=5)
    pop = [Agent(solution=np.full(3, 7.0), target=model.get_target(np.full(3, 7.0))) for _ in range(pop_size)]
    np.testing.assert_allclose(model.calculate_xmean__(pop), 7.0)


def test_bees_change_every_variable():
    model, parent, _ = solve(BeesA.CleverBookBeesA, OBJECTIVES["sphere"], n_dims=3, epoch=1)
    changed = [model.search_neighborhood(parent, 1).solution != parent.solution for _ in range(60)]
    assert np.all(np.any(changed, axis=0))


@pytest.mark.parametrize("optimizer", [EHO.OriginalEHO, BSO.OriginalBSO, BSO.ImprovedBSO])
@pytest.mark.parametrize("mode", ["single", "swarm"])
def test_uneven_groups_keep_all_agents_and_initial_optimum(optimizer, mode):
    model = optimizer(epoch=4, pop_size=42)
    initial = np.ones((42, 6))
    initial[-1] = 0.
    problem = dict(bounds=FloatVar(lb=(-5.,) * 6, ub=(5.,) * 6), minmax="min", log_to=None,
                   obj_func=lambda x: x @ x)
    best = model.solve(problem, starting_solutions=initial, seed=5, mode=mode)
    assert best.target.fitness == 0.
    assert len(model.pop) == 42
    assert sorted(map(len, model.pop_group)) == [8, 8, 8, 9, 9]
    for agent in model.pop:
        assert agent.target.fitness == pytest.approx(agent.solution @ agent.solution)


def test_equal_team_scores_produce_equal_finite_weights():
    model, _, _ = solve(TWO.EnhancedTWO, lambda x: 0., epoch=2)
    with np.errstate(invalid="raise", divide="raise"):
        teams = model.update_weight__(model.pop)
    np.testing.assert_allclose([agent.weight for agent in teams], 0.1 + 1 / model.pop_size)


@pytest.mark.parametrize("epochs, cycles", [(1, 1), (24, 1), (25, 1), (50, 2)])
def test_hbo_has_a_finite_cycle_length_for_short_runs(epochs, cycles):
    from mealpy import HBO

    model = HBO.OriginalHBO(epoch=epochs, pop_size=10)
    with np.errstate(divide="raise", invalid="raise"):
        model.initialize_variables()
    assert model.cycles == cycles
    assert model.it_per_cycle == epochs / cycles


@pytest.mark.parametrize("optimizer", [MA.OriginalMA, TWO.OppoTWO, BFO.OriginalBFO, HGSO.OriginalHGSO, COA.OriginalCOA,
                                       partial(COA.OriginalCOA, n_coyotes=2)])
@pytest.mark.parametrize("mode", ["single", "swarm"])
def test_odd_population_survives_reproduction_and_regrouping(optimizer, mode):
    model = optimizer(epoch=3, pop_size=21)
    problem = dict(bounds=FloatVar(lb=(-2.,) * 5, ub=(5.,) * 5), obj_func=lambda x: x @ x, log_to=None)
    model.solve(problem, seed=42, mode=mode)
    assert len(model.pop) == len({id(a) for a in model.pop}) == 21
    for a in model.pop:
        assert a.target.fitness == pytest.approx(a.solution @ a.solution)


@pytest.mark.parametrize("optimizer", [ASO.OriginalASO, RIME.OriginalRIME, IMODE.OriginalIMODE])
def test_zero_scores_at_coincident_points(optimizer):
    model = optimizer(epoch=3, pop_size=20)
    problem = dict(bounds=FloatVar(lb=-1., ub=1.), obj_func=lambda x: 0., log_to=None)
    with np.errstate(invalid="raise", divide="raise"):
        best = model.solve(problem, seed=42, starting_solutions=np.zeros((20, 1)))
    assert np.isfinite(best.solution).all()


def test_bird_local_memory_follows_surviving_positions():
    model, _, _ = solve(BSA.OriginalBSA, lambda x: x @ x, epoch=12, pop_size=41)
    for bird in model.pop:
        np.testing.assert_array_equal(bird.local_solution, bird.solution)
        assert bird.local_target.fitness == bird.target.fitness


def test_imode_credits_the_mutation_it_sampled(monkeypatch):
    model = IMODE.OriginalIMODE(epoch=4, pop_size=20)
    select = model._select_operator_indices
    choices = []

    def record():
        choices.append(select())
        return choices[-1]

    monkeypatch.setattr(model, "_select_operator_indices", record)
    problem = dict(bounds=FloatVar(lb=(-1.,) * 3, ub=(1.,) * 3), obj_func=lambda x: x @ x, log_to=None)
    model.solve(problem, seed=42)
    assert len(choices) == model.epoch
    mutant = np.full((20, 3), 7.)
    for _ in range(10):
        trial = model._crossover(mutant, np.zeros(20))
        assert np.all((trial == 7.).sum(axis=1) == 1)
        np.testing.assert_array_equal(model._crossover(mutant, np.ones(20)), mutant)
