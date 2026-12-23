"""Select features with PSO and a linear SVM. Requires scikit-learn.

Run with `python examples/applications/sklearn/feature_selection.py` after installing MEALPY.
Each bit selects one column. The objective rewards validation accuracy and
charges 0.005 per selected feature. The test split is reserved for reporting.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from mealpy import PSO, Problem, TransferBinaryVar, TransferBoolVar


def accuracy(mask, x_train, y_train, x_eval, y_eval):
    classifier = make_pipeline(StandardScaler(), SVC(kernel="linear"))
    classifier.fit(x_train[:, mask], y_train)
    return classifier.score(x_eval[:, mask], y_eval)


class FeatureSelection(Problem):
    def __init__(self, bounds, x_train, y_train, x_val, y_val):
        self.split = x_train, y_train, x_val, y_val
        super().__init__(bounds=bounds, minmax="max", log_to=None)

    def selected_features(self, solution):
        # A binary mask must be converted to bool before indexing NumPy columns.
        return self.decode_solution(solution)["features"].astype(bool)

    def obj_func(self, solution):
        mask = self.selected_features(solution)
        if not mask.any():  # TransferBoolVar can generate an empty subset.
            return -1.0
        return accuracy(mask, *self.split) - 0.005 * mask.sum()


def main():
    data = load_breast_cancer()
    # Use the ten mean measurements to keep this example small.
    x, y = data.data[:, :10], data.target
    names = data.feature_names[:10]
    x_dev, x_test, y_dev, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)
    x_train, x_val, y_train, y_val = train_test_split(x_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42)

    for bounds in (
        TransferBinaryVar(n_vars=len(names), name="features", tf_func="sstf_02", all_zeros=False),
        TransferBoolVar(n_vars=len(names), name="features", tf_func="sstf_02"),
    ):
        problem = FeatureSelection(bounds, x_train, y_train, x_val, y_val)
        model = PSO.OriginalPSO(epoch=20, pop_size=20)
        best = model.solve(problem, seed=0)

        # Decoding reads the same mask that the objective evaluated.
        mask = problem.selected_features(best.solution)
        np.testing.assert_array_equal(mask, best.solution)
        np.testing.assert_allclose(problem.obj_func(best.solution), best.target.fitness)
        test_accuracy = accuracy(mask, x_dev, y_dev, x_test, y_test)
        print(f"{type(bounds).__name__} selected {names[mask].tolist()}")
        print(f"Penalized validation score = {best.target.fitness:.4f}, test accuracy = {test_accuracy:.2%}")


if __name__ == "__main__":
    main()
