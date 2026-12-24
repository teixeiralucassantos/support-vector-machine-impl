import random

import pytest

from support_vector_machine_impl import LinearSVM


class TestFitValidation:
    def test_rejects_an_empty_dataset(self):
        with pytest.raises(ValueError):
            LinearSVM().fit([], [])

    def test_rejects_mismatched_x_and_y_lengths(self):
        with pytest.raises(ValueError):
            LinearSVM().fit([[1], [2]], [1])

    def test_rejects_labels_that_are_not_plus_or_minus_one(self):
        with pytest.raises(ValueError):
            LinearSVM().fit([[1], [2]], [0, 1])


class TestLinearSeparability:
    def test_classifies_a_simple_one_dimensional_dataset(self):
        X = [[-3], [-2], [-1], [1], [2], [3]]
        y = [-1, -1, -1, 1, 1, 1]
        svm = LinearSVM(learning_rate=0.01, epochs=2000).fit(X, y)
        assert svm.predict(X) == y

    def test_classifies_two_dimensional_clusters(self):
        X = [[0, 0], [1, 0], [0, 1], [1, 1], [10, 10], [11, 10], [10, 11], [11, 11]]
        y = [-1, -1, -1, -1, 1, 1, 1, 1]
        svm = LinearSVM(learning_rate=0.001, epochs=3000).fit(X, y)
        assert svm.predict(X) == y

    def test_the_boundary_sits_near_the_midpoint_of_symmetric_data(self):
        """The margin-maximization property in action: for data
        symmetric around the origin, the max-margin boundary
        should land very close to the origin, not off to one
        side as an arbitrary separating line might."""
        X = [[-3], [-2], [-1], [1], [2], [3]]
        y = [-1, -1, -1, 1, 1, 1]
        svm = LinearSVM(learning_rate=0.01, epochs=3000).fit(X, y)
        boundary = -svm.bias / svm.weights[0]
        assert abs(boundary) < 0.5


class TestRandomStressOnSeparableClusters:
    def test_classifies_many_random_well_separated_clusters_correctly(self):
        rng = random.Random(0)
        for _trial in range(15):
            cx, cy = rng.uniform(-50, 50), rng.uniform(-50, 50)
            dx, dy = rng.uniform(-50, 50), rng.uniform(-50, 50)
            while (dx - cx) ** 2 + (dy - cy) ** 2 < 900:
                dx, dy = rng.uniform(-50, 50), rng.uniform(-50, 50)

            X_train, y_train = [], []
            for _ in range(20):
                X_train.append([cx + rng.uniform(-3, 3), cy + rng.uniform(-3, 3)])
                y_train.append(-1)
                X_train.append([dx + rng.uniform(-3, 3), dy + rng.uniform(-3, 3)])
                y_train.append(1)

            svm = LinearSVM(learning_rate=0.001, epochs=1500).fit(X_train, y_train)
            assert svm.predict(X_train) == y_train
