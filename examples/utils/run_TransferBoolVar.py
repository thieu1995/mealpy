#!/usr/bin/env python
# Created by "Thieu" at 15:07, 05/11/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
from mealpy import TransferBoolVar, Problem

print(f"Supported transfer functions: {TransferBoolVar.SUPPORTED_TF_FUNCS}")

# ## 1. Show error
# bounds = [
#     TransferBoolVar(n_vars=-2, name="delta", tf_func="vstf_01"),
# ]

## 2. One variable
# bounds = [
#     TransferBoolVar(n_vars=1, name="delta", tf_func="vstf_01"),
# ]

# ## 3. Multiple variables
bounds = [
    TransferBoolVar(n_vars=11, name="delta", tf_func="sstf_02"),
]


problem = Problem(bounds, obj_func=lambda sol: np.sum(sol**2))
print(f"Problem: {problem}")
print(f"Bounds: {problem.bounds}")

## Generate encoded solution (the real-value solution)
x = problem.generate_solution()
print(x)

x = problem.generate_solution(encoded=False)    # Real world (actual solution - decoded solution) for the problem
x1 = problem.encode_solution(x)                 # Optimizer solution (encoded solution) for the problem
print(f"Real value solution: {x}")
print(f"Encoded solution: {x1}")
print(f"Decoded solution: {problem.decode_solution(x1)}")

# A continuous optimizer proposes a position. Sample its mask once and reuse it.
position = np.linspace(-8., 8., problem.n_dims)
mask = problem.correct_solution(position)
decoded = problem.decode_solution(mask)
np.testing.assert_array_equal(decoded["delta"], mask)
print(f"Sampled mask: {mask}")
print(f"Decoded mask: {decoded}")

## An empty selection is possible with TransferBoolVar.
bounds = [
    TransferBoolVar(n_vars=2, name="delta", tf_func="sstf_02"),
]
problem = Problem(bounds, obj_func=lambda sol: np.sum(sol**2))
print(problem.generate_solution(encoded=False))
## Use TransferBinaryVar(all_zeros=False) when at least one feature is required.
