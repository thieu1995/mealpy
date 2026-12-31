"""Minimize material cost subject to minimum area and maximum width."""

from mealpy import FloatVar, FROFI


def perimeter(x):
    return 2 * (x[0] + x[1])


def constraints(x):
    return [6 - x[0] * x[1], x[0] - 2]


problem = dict(bounds=FloatVar(lb=[0.1, 0.1], ub=[6., 6.]), obj_func=perimeter, constraints=constraints)

model = FROFI.OriginalFROFI(epoch=60, pop_size=30)
best = model.solve(problem, seed=42)
print("Dimensions", best.solution, "Perimeter", best.target.fitness)
print("Total violation", best.violation)
