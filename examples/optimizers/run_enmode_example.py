"""Maximize rectangle area subject to perimeter and width limits."""

from mealpy import EnMODE, FloatVar


def area(x):
    return x[0] * x[1]


def limits(x):
    return [2 * (x[0] + x[1]) - 20., x[0] - 4.]


problem = dict(bounds=FloatVar(lb=[0., 0.], ub=[10., 10.]), obj_func=area, minmax="max", constraints=limits)
model = EnMODE.OriginalEnMODE(epoch=100, pop_size=40, window=10)
best = model.solve(problem, seed=42)
print("Width and height", best.solution, "Area", best.target.fitness)
print("Residuals", best.residuals, "Total violation", best.violation)
