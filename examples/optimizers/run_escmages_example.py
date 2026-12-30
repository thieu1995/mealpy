"""Find the point on a unit semicircle closest to (2, 1)."""

from mealpy import EsCMAgES, FloatVar


def squared_distance(x):
    return (x[0] - 2) ** 2 + (x[1] - 1) ** 2


def upper_half(x):
    return -x[1]


def circle(x):
    return x @ x - 1.


problem = dict(bounds=FloatVar(lb=[-1., -1.], ub=[1., 1.]), obj_func=squared_distance,
               constraints=upper_half, equality_constraints=circle)
model = EsCMAgES.OriginalEsCMAgES(epoch=50, pop_size=12, relaxation=25)
best = model.solve(problem, seed=42)
print("Point", best.solution, "Squared distance", best.target.fitness)
print("Total violation", best.violation, "Repair probes", model.constraint_evaluations)
