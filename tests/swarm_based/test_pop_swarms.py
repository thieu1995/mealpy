"""Swarm topology and cooperative context vectors."""

import numpy as np
from mealpy import CCPSO2, CPSO, IPSO, SPSOL


def test_incremental_growth(sphere_problem):
    model = IPSO.OriginalIPSO(epoch=5, capacity=4)
    model.solve(sphere_problem, seed=42)
    assert model.nfe_counter == 1 + 2 + 3 + 4 + 4 + 4
    assert len(model.pop) == len(model.personal) == len(model.velocity) == 4


def test_ring_personal_bests(sphere_problem):
    model = SPSOL.OriginalSPSOL(epoch=5, pop_size=8)
    model.solve(sphere_problem, seed=13)
    assert all(model._cost(a) <= model._cost(b) for a, b in zip(model.personal, model.pop))
    assert np.all(np.abs(model.velocity) <= model.limit)


def test_cooperative_contexts(sphere_problem):
    model = CPSO.OriginalCPSO(epoch=3, pop_size=7)
    model.solve(sphere_problem, seed=31)
    assert model.nfe_counter == 7 + 3 * 7 * 5
    model = CCPSO2.OriginalCCPSO2(epoch=3, pop_size=7)
    model.solve(sphere_problem, seed=31)
    np.testing.assert_array_equal(np.sort(np.concatenate(model.groups)), np.arange(5))
    assert np.isfinite(model.costs).all()
