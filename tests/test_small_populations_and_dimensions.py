"""Regression tests for small search spaces and population partitions."""

import numpy as np
import pytest

from mealpy import CRO, FloatVar, GSKA, NMRA, SSpiderO
from mealpy.utils.agent import Agent


def sphere(x):
    return float(np.sum(x ** 2))


def problem(n_dims):
    return dict(bounds=FloatVar(lb=(-10.,) * n_dims, ub=(10.,) * n_dims), obj_func=sphere, log_to=None)


@pytest.mark.parametrize("cls", [CRO.OriginalCRO, CRO.OCRO])
def test_coral_one_dimensional_crossover(cls):
    model = cls(pop_size=20)
    model.check_problem(problem(1), seed=43)
    parents = np.array([[-3.], [7.]])
    child = model.multi_point_cross__(*parents)
    assert child.shape == (1,)
    assert child[0] in parents[:, 0]
    assert not np.shares_memory(child, parents)


@pytest.mark.parametrize("n_dims", [1, 2, 3, 6])
def test_nmra_transfers_nonempty_segment(n_dims):
    model = NMRA.ImprovedNMRA(pop_size=10)
    model.check_problem(problem(n_dims), seed=43)
    best = Agent(solution=np.zeros(n_dims))
    partner = Agent(solution=np.ones(n_dims))
    child = model.crossover_random__([partner] * model.pop_size, best)
    assert np.count_nonzero(child == 1) == max(1, n_dims // 3)
    assert not np.shares_memory(child, best.solution)
    assert not np.shares_memory(child, partner.solution)
    np.testing.assert_array_equal(best.solution, np.zeros(n_dims))


@pytest.mark.parametrize("n_dims", [1, 2, 3, 4, 7])
def test_spider_segment_crossover(n_dims):
    model = SSpiderO.OriginalSSpiderO()
    model.check_problem(problem(n_dims), seed=43)
    mom, dad = np.arange(n_dims), -np.arange(n_dims) - 1
    first, second = model.crossover__(mom, dad, id=1)
    assert np.count_nonzero(first == dad) == max(1, n_dims // 2)
    np.testing.assert_array_equal(second, np.where(first == dad, mom, dad))
    assert np.all((first == mom) | (first == dad))


@pytest.mark.parametrize("cls", [CRO.OriginalCRO, CRO.OCRO, NMRA.ImprovedNMRA])
def test_one_dimensional_solve(cls):
    options = dict(restart_count=2) if cls is CRO.OCRO else {}
    model = cls(epoch=6, pop_size=30, **options)
    best = model.solve(problem(1), seed=43)
    assert best.solution.shape == (1,)
    assert best.target.fitness == pytest.approx(sphere(best.solution))


@pytest.mark.parametrize("cls", [GSKA.DevGSKA, GSKA.OriginalGSKA])
@pytest.mark.parametrize("pb", [0.5, 0.6])
def test_gska_rejects_empty_middle_fraction(cls, pb):
    with pytest.raises(ValueError, match="pb"):
        cls(pop_size=30, pb=pb)
    model = cls(pop_size=10)
    with pytest.raises(ValueError, match="pb"):
        model.set_parameters({"pb": pb})
    assert model.pb == 0.1


@pytest.mark.parametrize("cls", [GSKA.DevGSKA, GSKA.OriginalGSKA])
@pytest.mark.parametrize("pop_size, pb", [(5, 0.1), (10, 0.1), (10, 0.01), (10, 0.49), (30, 0.1)])
def test_gska_small_rank_groups(cls, pop_size, pb):
    model = cls(epoch=10, pop_size=pop_size, pb=pb)
    first = model.solve(problem(3), seed=43)
    second = model.solve(problem(3), seed=43)
    np.testing.assert_array_equal(first.solution, second.solution)
    assert len(model.pop) == pop_size
    assert model.nfe_counter == pop_size * (model.epoch + 1)


@pytest.mark.parametrize("pop_size", [5, 6, 10, 11, 30])
def test_gska_groups_partition_all_other_ranks(pop_size):
    for pb in (0.01, 0.1, 0.25, 0.4, 0.49):
        for idx in range(pop_size):
            best, middle, worst = GSKA._rank_groups(pop_size, pb, idx)
            assert best and middle and worst
            assert max(best) < min(middle) <= max(middle) < min(worst)
            assert sorted(best + middle + worst) == [i for i in range(pop_size) if i != idx]
