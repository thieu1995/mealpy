"""Project the origin onto a half-space using an analytic Jacobian."""

import numpy as np
from mealpy import FloatVar, SQP


def norm_squared(x):
    return x @ x


def constraints(x):
    return [1 - np.sum(x)]


problem = dict(bounds=FloatVar(lb=[-5., -5.], ub=[5., 5.]), obj_func=norm_squared,
               constraints=constraints, gradient=lambda x: 2 * x, jacobian=lambda x: [[-1., -1.]])

model = SQP.OriginalSQP(epoch=10)
best = model.solve(problem, seed=42)
print("Closest point", best.solution, "Total violation", best.violation)
