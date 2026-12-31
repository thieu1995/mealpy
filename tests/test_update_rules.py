"""Regression tests for equations that moved the agents in a wrong way."""

import numpy as np
import pytest

from mealpy import BA, BFO, CEM, COA, CSO, EP, FA, FFA, SHO, FloatVar


# The coordinates differ, so that no optimizer profits from a search along the diagonal.
OPTIMUM = np.array([-3., 8., 1., 5., -1., 3.])


def solve(optimizer, seed=43, **parameters):
    """Return the model, the best agent and all positions that were evaluated."""
    positions = []

    def objective(solution):
        positions.append(np.array(solution))
        return float(np.sum((solution - OPTIMUM) ** 2))

    problem = dict(bounds=FloatVar(lb=(-5.,) * 6, ub=(10.,) * 6), obj_func=objective, log_to=None)
    starting_solutions = parameters.pop("starting_solutions", None)
    model = optimizer(**parameters)
    best = model.solve(problem, starting_solutions=starting_solutions, seed=seed)
    return model, best, np.array(positions)


@pytest.mark.parametrize("optimizer, limit", [
    (BA.AdaptiveBA, 2.0), (CEM.OriginalCEM, 1e-3), (CSO.OriginalCSO, 2.0), (EP.OriginalEP, 2.0), (FFA.OriginalFFA, 2.0),
    (SHO.OriginalSHO, 2.0),
], ids=lambda value: getattr(value, "__name__", None))
def test_optimum_with_different_coordinates(optimizer, limit):
    _, best, _ = solve(optimizer, epoch=50, pop_size=50)
    assert best.target.fitness < limit


def test_bfo_keeps_a_step_size_below_one():
    assert BFO.OriginalBFO(epoch=5, pop_size=20, Ci=0.01).step_size == pytest.approx(0.01)


def test_coa_tendency_of_a_pack_at_one_position():
    # The social tendency of coyotes that share a position is this position, so none of them moves.
    model, _, positions = solve(COA.OriginalCOA, epoch=1, pop_size=20, starting_solutions=np.tile(OPTIMUM, (20, 1)))
    unchanged = np.sum(np.all(np.isclose(positions, OPTIMUM), axis=1))
    assert unchanged >= 2 * model.pop_size


@pytest.mark.parametrize("optimizer", [EP.OriginalEP, EP.LevyEP], ids=lambda optimizer: optimizer.__name__)
def test_ep_counts_the_wins_of_one_generation(optimizer):
    model, _, _ = solve(optimizer, epoch=50, pop_size=50)
    n_bouts = 2 * model.pop_size * model.n_bout_size
    assert 0 < sum(agent.win for agent in model.pop) <= n_bouts


def test_fa_selects_from_the_sparks_of_all_fireworks():
    model, _, positions = solve(FA.OriginalFA, epoch=1, pop_size=20)
    costs = np.sort(np.sum((positions - OPTIMUM) ** 2, axis=1))
    np.testing.assert_allclose([agent.target.fitness for agent in model.pop], costs[:20])


@pytest.mark.parametrize("smp, strategy", [(2, 1), (5, 0)])
@pytest.mark.parametrize("spc", [True, False])
def test_cso_seeking_moves_in_one_dimension(smp, strategy, spc):
    positions = []

    def objective(x):
        positions.append(float(x[0]))
        return x[0] ** 2

    model = CSO.OriginalCSO(epoch=3, pop_size=20, mixture_ratio=1e-6, smp=smp, spc=spc,
                            selected_strategy=strategy)
    problem = dict(bounds=FloatVar(lb=-5., ub=5.), obj_func=objective, log_to=None)
    model.solve(problem, starting_solutions=np.ones((20, 1)), seed=5)
    assert any(abs(value) < 1 for value in positions)
    assert all(abs(value) <= 5 for value in positions)
