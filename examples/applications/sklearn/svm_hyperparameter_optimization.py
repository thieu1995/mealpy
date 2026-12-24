#!/usr/bin/env python
# Created by "Thieu" at 15:19, 17/07/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Tune an SVM on training folds, then evaluate once on a held-out test set.

Each candidate represents SVC settings. C controls regularization,
kernel names are categorical strings, degree is an integer for the
polynomial kernel, and gamma accepts either a named rule or a number.
decode_solution maps the encoded search vector to the arguments of SVC.

The objective maximizes mean accuracy across stratified training folds.
The pipeline fits a fresh scaler within each fold using only its training
data. After optimization, the selected settings are fitted on the full
training split and evaluated once on the separate test split.
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from mealpy import CategoricalVar, FloatVar, IntegerVar, Problem, SMA, StringVar


def classifier(params):
    return make_pipeline(StandardScaler(), SVC(**params))


class SvmOptimizationProblem(Problem):
    def __init__(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train
        self.folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        bounds = [
            FloatVar(lb=0.01, ub=20.0, name="C"),
            StringVar(valid_sets=("linear", "poly", "rbf", "sigmoid"), name="kernel"),
            IntegerVar(lb=1, ub=5, name="degree"),
            CategoricalVar(valid_sets=("scale", "auto", 0.01, 0.1, 1.0), name="gamma"),
        ]
        super().__init__(bounds=bounds, minmax="max", log_to=None)

    def obj_func(self, solution):
        model = classifier(self.decode_solution(solution))
        return cross_val_score(model, self.X_train, self.y_train, cv=self.folds).mean()


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    problem = SvmOptimizationProblem(X_train, y_train)
    optimizer = SMA.OriginalSMA(epoch=15, pop_size=15)
    best = optimizer.solve(problem, seed=42)
    params = problem.decode_solution(best.solution)
    model = classifier(params).fit(X_train, y_train)
    print(f"Best parameters = {params}")
    print(f"Mean validation accuracy = {best.target.fitness:.2%}")
    print(f"Test accuracy = {model.score(X_test, y_test):.2%}")


if __name__ == "__main__":
    main()
