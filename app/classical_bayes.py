"""Classical Bayesian baseline for the discrete hypothesis space."""

from __future__ import annotations

import numpy as np

from .hypotheses import likelihood_of_dataset, predict_with_hypothesis
from .qbc_circuit import normalize_probabilities


def compute_classical_posterior(
    X_train: np.ndarray, y_train: np.ndarray, hypotheses: np.ndarray, prior_probs: np.ndarray, noise_level: float = 0.1
) -> np.ndarray:
    """Exact discrete posterior using Bayes' rule."""

    likelihoods = [likelihood_of_dataset(theta, X_train, y_train, noise_level) for theta in hypotheses]
    unnormalized = np.array(likelihoods) * prior_probs
    return normalize_probabilities(unnormalized)


def predictive_distribution_classical(x: np.ndarray, posterior_probs: np.ndarray, hypotheses: np.ndarray) -> np.ndarray:
    """Predictive probability p(y=1|x,D) by averaging over hypotheses."""

    prob = 0.0
    for theta, weight in zip(hypotheses, posterior_probs):
        prob += weight * predict_with_hypothesis(theta, x)
    return np.asarray(prob, dtype=float)


def classical_predict_labels(X: np.ndarray, posterior_probs: np.ndarray, hypotheses: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Predict class labels by thresholding predictive probabilities."""

    preds = predictive_distribution_classical(X, posterior_probs, hypotheses)
    return (preds >= threshold).astype(int)

