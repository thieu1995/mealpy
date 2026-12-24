#!/usr/bin/env python
# Created by "Thieu" at 17:00, 27/11/2021 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Train a baseline SVM on the scikit-learn breast cancer dataset.

A support vector classifier separates the two classes in scikit-learn's
built-in breast cancer dataset. This baseline fixes C and the RBF kernel.
The stratified split keeps the class proportions similar in training and
test data. StandardScaler is fitted inside the pipeline on the training
features, and the same transformation is then applied to the held-out
features before measuring accuracy.

The companion svm_hyperparameter_optimization.py shows how to search for
C and the kernel with MEALPY. A string variable can encode kernel names
and decode them before constructing SVC.

Background example
https://vitalflux.com/classification-model-svm-classifier-python-example/
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    classifier = make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf"))
    classifier.fit(X_train, y_train)
    print(f"Test accuracy = {classifier.score(X_test, y_test):.2%}")


if __name__ == "__main__":
    main()
