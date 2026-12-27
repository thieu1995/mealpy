"""Maximizing ``-f`` has to be the same search as minimizing ``f``."""

import numpy as np
import pytest

from mealpy import (
    AAA, ASO, BA, BFO, CCO, CFOA, CLCO, COA, CRO, DE, DMOA, DO, EEFO, ESO, ESOA, FBIO, FDA, FFA, FNO, GA, GMO, GRSA,
    HGSO, IMODE, KLA, MRFO, MVO, NGO, NRO, ORCA, PO, POA, PSO, QIO, QSA, SARO, SBO, SMO, SRSR, SSA, TOA, TWO, WHO,
    ArchOA, ChameleonSA, FloatVar, WaOA,
)


MIRRORED = [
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
