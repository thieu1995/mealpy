"""Learn a matrix of mating probabilities across three tasks."""

import numpy as np
from mealpy import FloatVar, MFEA


def sphere(x):
    return np.sum(x ** 2)


def peak(x):
    return 1 - np.sum((x - 0.2) ** 2)


problems = [
    dict(bounds=FloatVar(lb=[-2.] * 3, ub=[2.] * 3), obj_func=sphere),
    dict(bounds=FloatVar(lb=[-1.] * 5, ub=[1.] * 5), obj_func=peak, minmax="max"),
    dict(bounds=FloatVar(lb=[-1.] * 2, ub=[1.] * 2), obj_func=sphere),
]

model = MFEA.OriginalMFEAII(epoch=30, pop_size=20)
answers = model.solve(problems, seed=42)
for task, answer in enumerate(answers):
    print("Task", task, "Solution", answer.solution, "Fitness", answer.target.fitness)
print("Learned mating probabilities", model.rmp_matrix)
