"""Linear support vector machine - built from scratch - a binary
linear classifier trained by minimizing the hinge loss plus an L2
regularization term, which (unlike the perceptron) pushes the
decision boundary toward the position that *maximizes the margin*
between the two classes, not merely toward any boundary that
separates them.

## The objective and its subgradient

The objective, averaged over the training set, is
`(lambda/2) * ||w||^2 + mean(max(0, 1 - y*(w.x + b)))` - the first
term rewards a small `w` (equivalently, a wide margin, since the
margin width is `2/||w||`), the second term, the hinge loss,
penalizes any example that isn't at least a full margin away from
the boundary on its correct side (`y*(w.x+b) >= 1`). The hinge
loss isn't differentiable at its kink, so gradient descent here
uses its *subgradient*: for each example, if `y*(w.x+b) < 1` (the
margin is violated), the example contributes `-y*x` to the weight
gradient and `-y` to the bias gradient; if the margin is already
satisfied, the example contributes nothing beyond the
regularization term.

## Why this differs from the perceptron

The perceptron only updates on an outright misclassification and
stops touching a weight vector the moment every example is on the
correct side, landing on *some* separating hyperplane with no
preference among the many that might exist. The margin term here
keeps pulling `w` smaller - and thus the margin wider - even after
every example already sits correctly, as long as any example is
still inside the margin (not just on the wrong side of the
boundary), which is what drives the solution toward the
maximum-margin separator.
"""

from __future__ import annotations

__all__ = ["LinearSVM"]


class LinearSVM:
    def __init__(self, learning_rate: float = 0.01, lambda_param: float = 0.01, epochs: int = 1000):
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.epochs = epochs
        self.weights: list = []
        self.bias: float = 0.0

    def fit(self, X: list, y: list) -> "LinearSVM":
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows")
        if not X:
            raise ValueError("cannot fit on an empty dataset")
        if any(label not in (1, -1) for label in y):
            raise ValueError("labels must be +1 or -1")

        n_samples = len(X)
        n_features = len(X[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0

        for _epoch in range(self.epochs):
            grad_w = [0.0] * n_features
            grad_b = 0.0

            for row, label in zip(X, y):
                margin = label * (sum(w * xi for w, xi in zip(self.weights, row)) + self.bias)
                if margin < 1:
                    for j in range(n_features):
                        grad_w[j] += -label * row[j]
                    grad_b += -label

            for j in range(n_features):
                grad_w[j] = self.lambda_param * self.weights[j] + grad_w[j] / n_samples
            grad_b /= n_samples

            for j in range(n_features):
                self.weights[j] -= self.learning_rate * grad_w[j]
            self.bias -= self.learning_rate * grad_b

        return self

    def decision_function(self, row: list) -> float:
        return sum(w * xi for w, xi in zip(self.weights, row)) + self.bias

    def predict(self, X: list) -> list:
        return [1 if self.decision_function(row) >= 0 else -1 for row in X]
