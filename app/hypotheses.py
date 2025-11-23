"""Discrete hypothesis definitions for simple threshold classifiers."""

from __future__ import annotations

import numpy as np


def build_threshold_hypotheses(thresholds: list[float] | None = None) -> np.ndarray:
    """Return an array of threshold values representing hypotheses.

    Args:
        thresholds: Optional custom thresholds. If None, a default small grid is used.

    Returns:
        1D numpy array of threshold values.
    """

    if thresholds is None:
        thresholds = [0.2, 0.35, 0.5, 0.65, 0.8]
    return np.array(thresholds, dtype=float)


def predict_with_hypothesis(theta: float, x: np.ndarray) -> np.ndarray:
    """Predict labels for inputs using a threshold hypothesis.

    Args:
        theta: Threshold value for the rule y = 1 if x > theta else 0.
        x: Input feature array of shape (n_samples, 1) or (n_samples,).

    Returns:
        Binary label predictions as integers 0 or 1.
    """

    x = np.asarray(x).reshape(-1)
    return (x > theta).astype(int)


def likelihood_of_dataset(theta: float, X: np.ndarray, y: np.ndarray, noise_level: float = 0.1) -> float:
    """Compute a simple likelihood for data under a hypothesis.

    A Bernoulli likelihood with a noise term: predictions are correct with
    probability (1 - noise_level) and wrong otherwise.

    Args:
        theta: Threshold for the hypothesis.
        X: Feature matrix.
        y: Observed labels.
        noise_level: Probability that a label is flipped relative to the rule.

    Returns:
        Likelihood value in [0, 1].
    """

    preds = predict_with_hypothesis(theta, X)
    # Probability of each label under the noisy classifier.
    prob_correct = 1.0 - noise_level
    prob_wrong = noise_level
    likelihoods = np.where(preds == y, prob_correct, prob_wrong)
    # Multiply probabilities; add epsilon to avoid underflow for tiny datasets.
    epsilon = 1e-12
    return float(np.prod(likelihoods) + epsilon)

