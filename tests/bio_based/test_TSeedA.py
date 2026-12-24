import pytest

from mealpy import TSeedA


@pytest.mark.parametrize("epoch", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_epoch(epoch):
    with pytest.raises(ValueError):
        TSeedA.OriginalTSeedA(epoch=epoch, pop_size=50, st=0.1)


@pytest.mark.parametrize("pop_size", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_pop_size(pop_size):
    with pytest.raises(ValueError):
        TSeedA.OriginalTSeedA(epoch=10, pop_size=pop_size, st=0.1)


@pytest.mark.parametrize("st", [None, "hello", -1.0, [10], (0, 9), 1.1, -0.01])
def test_rejects_invalid_st(st):
    with pytest.raises(ValueError):
        TSeedA.OriginalTSeedA(epoch=10, pop_size=50, st=st)
