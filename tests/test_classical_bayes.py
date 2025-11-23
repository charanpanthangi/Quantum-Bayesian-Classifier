"""Tests for classical Bayesian baseline."""

import numpy as np

from app.classical_bayes import compute_classical_posterior, predictive_distribution_classical


def test_posterior_normalization():
    X = np.array([[0.1], [0.9]])
    y = np.array([0, 1])
    hypotheses = np.array([0.3, 0.6])
    prior = np.array([0.5, 0.5])
    posterior = compute_classical_posterior(X, y, hypotheses, prior)
    assert np.isclose(np.sum(posterior), 1.0)


def test_predictive_distribution_range():
    hypotheses = np.array([0.3, 0.6])
    posterior = np.array([0.4, 0.6])
    x = np.array([0.2, 0.8])
    preds = predictive_distribution_classical(x, posterior, hypotheses)
    assert np.all((preds >= 0) & (preds <= 1))

