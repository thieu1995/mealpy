"""Maximizing ``-f`` has to be the same search as minimizing ``f``."""

import numpy as np
import pytest

from mealpy import (
    AAA, ASO, BA, BFO, CCO, CFOA, CLCO, COA, CRO, DE, DMOA, DO, EEFO, ESO, ESOA, FBIO, FDA, FFA, FNO, GA, GMO, GRSA,
    HGSO, IMODE, KLA, MRFO, MVO, NGO, NRO, ORCA, PO, POA, PSO, QIO, QSA, SARO, SBO, SMO, SRSR, SSA, TOA, TWO, WHO,
    ALO, ArchOA, BSA, ChameleonSA, FDO, FloatVar, GTO, GWO, HCO, INFO, RIME, WaOA,
)


MIRRORED = [
    ALO.OriginalALO, ALO.DevALO, BSA.OriginalBSA, FDO.OriginalFDO, GTO.OriginalGTO, GTO.Matlab101GTO,
    GTO.Matlab102GTO, GWO.CG_GWO, HCO.OriginalHCO, HGSO.OriginalHGSO, INFO.OriginalINFO, RIME.OriginalRIME,
    AAA.OriginalAAA, ASO.OriginalASO, ArchOA.OriginalArchOA, BA.DevBA, BFO.OriginalBFO, CCO.OriginalCCO,
    CFOA.OriginalCFOA, CLCO.OriginalCLCO, COA.OriginalCOA, CRO.OriginalCRO, ChameleonSA.IChameleonSA,
    ChameleonSA.OriginalChameleonSA, DMOA.DevDMOA, DMOA.OriginalDMOA, DO.OriginalDO, EEFO.OriginalEEFO,
    ESO.OriginalESO, ESOA.OriginalESOA, FBIO.DevFBIO, FBIO.OriginalFBIO, FDA.OriginalFDA, FFA.OriginalFFA,
    FNO.OriginalFNO, GA.EliteMultiGA, GA.EliteSingleGA, GMO.OriginalGMO, GRSA.OriginalGRSA, IMODE.OriginalIMODE,
    KLA.OriginalKLA, MRFO.WMQIMRFO, MVO.OriginalMVO, NGO.OriginalNGO, NRO.OriginalNRO, ORCA.OriginalOrcaOA,
    PO.OriginalPO, POA.OriginalPOA, PSO.C_PSO, QIO.OriginalQIO, QSA.OriginalQSA, SARO.DevSARO, SBO.OriginalSBO,
    SMO.DevSMO, SRSR.OriginalSRSR, SSA.DevSSA, SSA.OriginalSSA, TOA.OriginalTOA, TWO.EnhancedTWO, TWO.LevyTWO,
    TWO.OppoTWO, TWO.OriginalTWO, WHO.OriginalWHO, WaOA.OriginalWaOA,
]


def cost(solution):
    return 3.0 + float(np.sum((solution - 1.3) ** 2))


def solve(optimizer, minmax, objective=cost, epoch=10):
    sign = 1.0 if minmax == "min" else -1.0
    problem = dict(bounds=FloatVar(lb=(-5.,) * 6, ub=(10.,) * 6), minmax=minmax, log_to=None,
                   obj_func=lambda solution: sign * objective(solution))
    model = optimizer(epoch=epoch, pop_size=30)
    return model, model.solve(problem, seed=43)


@pytest.mark.parametrize("optimizer", MIRRORED, ids=lambda optimizer: optimizer.__name__)
def test_maximization_mirrors_minimization(optimizer):
    _, lowest = solve(optimizer, "min")
    _, highest = solve(optimizer, "max")
    assert highest.target.fitness == pytest.approx(-lowest.target.fitness)
    np.testing.assert_allclose(highest.solution, lowest.solution, atol=1e-6)


@pytest.mark.parametrize("minmax", ["min", "max"])
def test_hgso_replaces_the_worst_agents(minmax):
    _, best = solve(HGSO.OriginalHGSO, minmax, epoch=40)
    assert cost(best.solution) < 4.0


@pytest.mark.parametrize("minmax", ["min", "max"])
def test_coa_never_replaces_a_better_coyote(minmax):
    model, _ = solve(COA.OriginalCOA, minmax, epoch=20)
    costs = [cost(agent.solution) for agent in model.history.list_current_best]
    assert np.all(np.diff(costs) <= 0)


@pytest.mark.parametrize("minmax", ["min", "max"])
@pytest.mark.parametrize("optimizer", [DE.OriginalDE, GA.BaseGA, PSO.OriginalPSO], ids=lambda optimizer: optimizer.__name__)
def test_nan_is_never_the_best_fitness(optimizer, minmax):
    _, best = solve(optimizer, minmax, objective=lambda solution: float("nan") if solution[0] > 5 else cost(solution))
    assert np.isfinite(best.target.fitness)


@pytest.mark.parametrize("minmax", ["min", "max"])
def test_pso_recovers_from_initial_nan_scores(minmax):
    model = PSO.OriginalPSO(epoch=10, pop_size=20)
    problem = dict(bounds=FloatVar(lb=(-1.,) * 2, ub=(1.,) * 2), minmax=minmax, log_to=None,
                   obj_func=lambda x: x[0] if x[0] > 0 else np.nan)
    best = model.solve(problem, starting_solutions=np.full((20, 2), -0.01), seed=42)
    assert np.isfinite(best.target.fitness)
    assert best.target.fitness == best.solution[0]


@pytest.mark.parametrize("minmax", ["min", "max"])
def test_selection_treats_nan_as_worst_and_ties_as_equal(minmax):
    from mealpy.utils.agent import Agent
    from mealpy.utils.target import Target

    model = PSO.OriginalPSO(epoch=1, pop_size=5)
    good, bad = Agent(target=Target(2.)), Agent(target=Target(np.nan))
    assert not model.compare_target(good.target, good.target, minmax)
    assert not model.compare_target(bad.target, bad.target, minmax)
    for x, y in [(good, bad), (bad, good)]:
        assert model.greedy_selection_population([x], [y], minmax)[0] is good
        assert model.get_better_agent(x, y, minmax).target.fitness == 2.
        assert np.isnan(model.get_better_agent(x, y, minmax, reverse=True).target.fitness)


@pytest.mark.parametrize("normalize", [AAA.OriginalAAA.calculate_energy, AAA.OriginalAAA.calculate_friction])
def test_aaa_normalization_helpers_keep_the_minmax_argument(normalize):
    sizes = np.array([1., 2., 4.])
    np.testing.assert_allclose(normalize(sizes, minmax="max"), 1. - normalize(sizes))


def test_roulette_handles_penalties_and_mirrored_objectives():
    model = ALO.OriginalALO(epoch=1, pop_size=10)
    from mealpy import Problem
    model.problem = Problem(bounds=FloatVar(), minmax="min")
    scores = np.array([-1., -3., -4., np.inf, np.nan])
    model.generator = np.random.default_rng(45)
    draws = [model.get_index_roulette_wheel_selection(scores) for _ in range(40)]
    assert set(draws) == {1, 2}
    model.problem.minmax = "max"
    model.generator = np.random.default_rng(45)
    assert draws == [model.get_index_roulette_wheel_selection(-scores) for _ in range(40)]


@pytest.mark.parametrize("scores", [[-1., 0., 1.], [0., 0., 1.]])
@pytest.mark.parametrize("direction", ["min", "max"])
def test_roulette_with_large_finite_scores(scores, direction):
    from mealpy import Problem
    model = ALO.OriginalALO(epoch=1, pop_size=10)
    model.problem = Problem(bounds=FloatVar(), minmax=direction)
    scores = np.array(scores) * (1 if direction == "min" else -1)

    def draw(values):
        model.generator = np.random.default_rng(45)
        return [model.get_index_roulette_wheel_selection(values) for _ in range(40)]

    with np.errstate(over="raise", invalid="raise"):
        assert draw(scores * np.finfo(float).max) == draw(scores)


def test_roulette_preserves_differences_between_nearby_large_scores():
    from mealpy import Problem
    model = ALO.OriginalALO(epoch=1, pop_size=10)
    model.problem = Problem(bounds=FloatVar(), minmax="min")
    high = 7e307
    step = np.spacing(high)

    def draw(values):
        model.generator = np.random.default_rng(45)
        return [model.get_index_roulette_wheel_selection(values) for _ in range(40)]

    assert draw([high - 2 * step, high - step, high]) == draw([0, 1, 2])
