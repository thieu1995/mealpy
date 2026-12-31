"""Public API, deterministic runs and evaluation accounting across continuous methods."""

import numpy as np
import pytest
import mealpy


METHODS = (
    "CoordinateSearch HookeJeeves GeneralizedPS Powell PRS RHC ARHC "
    "SRS GaussianSmoothing BernoulliSmoothing DSCEM DCEM MRAS LaMCTS "
    "UMDA EMNA AEMNA REMNA RPEDA CoDE TDE "
    "LEP GENITOR G3PCX GL25 ASGA RES SAES "
    "SSAES DSAES CSAES SAMAES MAES FMAES SEPCMAES "
    "CCMAES2009 CCMAES2016 OPOC2006 OPOC2009 OPOA2010 OPOA2015 R1ES "
    "RMES FCMAES MMES LMCMAES LMCMA LMMAES DDCMA "
    "SGES ONES ENES SNES XNES R1NES VDCMA "
    "VKDCMA COEA COSYNE COCMA HCC SPSOL IPSO "
    "CPSO CCPSO2 CoranaSA ESA NSA "
).split()


def problem(direction, calls):
    def objective(x):
        assert np.all((-4. <= x) & (x <= 4.))
        calls.append(x.copy())
        return np.sum((x - 0.25) ** 2)

    return dict(bounds=mealpy.FloatVar(lb=[-4.] * 5, ub=[4.] * 5), minmax=direction, obj_func=objective, log_to=None)


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("direction", ["min", "max"])
def test_method(name, direction):
    cls = getattr(getattr(mealpy, name), "Original" + name)
    assert mealpy.get_optimizer_by_class(cls.__name__) is cls
    model = cls(epoch=6)
    params = model.get_parameters().copy()
    for mode in ("single", "swarm"):
        calls = []
        best = model.solve(problem(direction, calls), seed=57, mode=mode)
        assert len(calls) == model.nfe_counter > model.pop_size
        values = np.sum((np.array(calls) - 0.25) ** 2, axis=1)
        assert best.target.fitness == pytest.approx((min if direction == "min" else max)(values))
        assert params == model.get_parameters()
        for a in [best] + model.pop:
            assert a.target.fitness == pytest.approx(np.sum((a.solution - 0.25) ** 2))
        if mode == "single":
            trace = np.array(calls)
        else:
            np.testing.assert_allclose(calls, trace, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name", METHODS)
def test_partial_budget_and_starting_points(name):
    cls = mealpy.get_optimizer_by_class("Original" + name)
    model = cls(epoch=15)
    starts = np.random.default_rng(44).uniform(-2., 2., size=(model.pop_size, 5))
    calls = []
    budget = max(10, model.pop_size + 3)
    model.solve(problem("min", calls), starting_solutions=starts.copy(), seed=43, termination={"max_fe": budget})
    np.testing.assert_array_equal(calls[:model.pop_size], starts)
    assert model.nfe_counter == len(calls) == budget
    with pytest.raises(ValueError):
        model.set_parameters({"epoch": 0})
