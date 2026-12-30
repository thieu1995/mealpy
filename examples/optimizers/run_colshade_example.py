"""Split a fixed load across two machines while minimizing energy cost."""

from mealpy import COLSHADE, FloatVar


def energy(load):
    return load[0] ** 2 + 2 * load[1] ** 2


def balance(load):
    return load.sum() - 6.


problem = dict(bounds=FloatVar(lb=[0., 0.], ub=[6., 6.]), obj_func=energy, equality_constraints=balance)
model = COLSHADE.OriginalCOLSHADE(epoch=150, pop_size=36, epsilon=1e-4)
best = model.solve(problem, seed=42)
print("Loads", best.solution, "Energy", best.target.fitness)
print("Balance error", best.h[0], "Total violation", best.violation)
