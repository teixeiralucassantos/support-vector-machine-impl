# support-vector-machine-impl

A linear support vector machine - built entirely from scratch -
trained by minimizing the hinge loss plus an L2 regularization
term, which pushes the decision boundary toward the position that
*maximizes the margin* between the two classes, unlike the
perceptron, which stops at any separating boundary.

## Decisions worth knowing

- **The objective and its subgradient**: `(lambda/2)*||w||^2 +
  mean(max(0, 1 - y*(w.x+b)))` - the regularization term rewards a
  small `w` (equivalently a wide margin, since margin width is
  `2/||w||`); the hinge loss penalizes any example not at least a
  full margin away on its correct side. Since hinge loss isn't
  differentiable at its kink, training uses its subgradient: a
  margin-violating example (`y*(w.x+b) < 1`) contributes `-y*x` to
  the weight gradient and `-y` to the bias gradient; a
  margin-satisfying example contributes nothing beyond
  regularization.
- **Why this differs from the perceptron**: the perceptron stops
  updating the moment every example is correctly classified. The
  margin term here keeps shrinking `w` (widening the margin) as
  long as any example sits inside the margin, even if already on
  the correct side - what drives the solution toward the specific,
  maximum-margin separator rather than just any one.

## Usage

```python
from support_vector_machine_impl import LinearSVM

model = LinearSVM(learning_rate=0.001, epochs=3000).fit(X_train, y_train)  # y in {+1, -1}
model.predict(X_test)
```

## Tests

`pytest` (7 tests, including a boundary-centering check that
verifies the margin-maximization property directly) plus an
end-to-end demo: a tumor-classification scenario and a 15-trial
randomized cluster-classification cross-check.

- `test_the_boundary_sits_near_the_midpoint_of_symmetric_data` is
  the strongest available correctness check specific to this
  project - on data symmetric around the origin, the max-margin
  boundary should land very close to the origin itself, not off to
  one side as an arbitrary separating line could.

## Known limitations

- No automatic feature centering or scaling, and the learning
  rate/epoch budget that converges reliably for one dataset's
  scale may not for another whose clusters sit far from the
  origin - the same practical sensitivity documented in this
  mission's other gradient-based learners (gradient descent linear
  regression, particle swarm optimization). The caller should
  center and scale features for consistent convergence.
- Linear decision boundary only - no kernel trick, so it cannot
  separate classes that aren't linearly separable (the perceptron's
  XOR limitation applies here too).
