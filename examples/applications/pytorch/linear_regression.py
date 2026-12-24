#!/usr/bin/env python
# Created by "Thieu" at 13:47, 23/11/2021 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Use MEALPY to tune a PyTorch linear regressor on a validation split.

The synthetic observations follow y = 2.1x. The search chooses the
gradient optimizer, learning rate, and number of PyTorch training epochs
for a one-input, one-output linear model. A candidate is decoded and used
to train a fresh model, with the same initial random seed for comparability.

The objective minimizes mean squared error on interleaved validation points.
After selecting parameters, the example fits a model with those parameters
and reports mean squared error on separate test points. These measurements
describe prediction error, with smaller values indicating a closer fit.

Background tutorial
https://www.deeplearningwizard.com/deep_learning/practical_pytorch/pytorch_linear_regression/
"""

import torch

from mealpy import BBO, FloatVar, IntegerVar, Problem, StringVar


def train_regressor(params, training):
    X_train, y_train = training
    torch.manual_seed(42)
    model = torch.nn.Linear(1, 1)
    optimizer = getattr(torch.optim, params["optimizer"])(model.parameters(), lr=params["learning_rate"])
    for _ in range(params["epochs"]):
        optimizer.zero_grad()
        torch.nn.functional.mse_loss(model(X_train), y_train).backward()
        optimizer.step()
    return model


def mse(model, dataset):
    features, targets = dataset
    with torch.no_grad():
        return torch.nn.functional.mse_loss(model(features), targets).item()


class RegressionTuningProblem(Problem):
    def __init__(self, training, validation):
        self.training = training
        self.validation = validation
        bounds = [
            StringVar(valid_sets=("SGD", "Adam", "RMSprop", "Adamax", "Adagrad"), name="optimizer"),
            FloatVar(lb=0.001, ub=0.15, name="learning_rate"),
            IntegerVar(lb=10, ub=40, name="epochs"),
        ]
        super().__init__(bounds=bounds, minmax="min", log_to=None)

    def obj_func(self, solution):
        params = self.decode_solution(solution)
        return mse(train_regressor(params, self.training), self.validation)


def main():
    X = torch.linspace(-1, 1, 30).reshape(-1, 1)
    y = 2.1 * X
    training = X[::3], y[::3]
    validation = X[1::3], y[1::3]
    test = X[2::3], y[2::3]

    problem = RegressionTuningProblem(training, validation)
    best = BBO.OriginalBBO(epoch=8, pop_size=10).solve(problem, seed=42)
    params = problem.decode_solution(best.solution)
    model = train_regressor(params, training)
    print(f"Best parameters = {params}")
    print(f"Validation MSE = {best.target.fitness:.6g}")
    print(f"Test MSE = {mse(model, test):.6g}")


if __name__ == "__main__":
    main()
