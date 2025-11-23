"""Tests for hypothesis utilities."""

import numpy as np

from app.hypotheses import build_threshold_hypotheses, likelihood_of_dataset, predict_with_hypothesis


def test_build_threshold_hypotheses_defaults():
    thresholds = build_threshold_hypotheses()
    assert len(thresholds) >= 3
    assert np.all(np.diff(thresholds) > 0)


def test_predict_with_hypothesis_outputs_binary():
    theta = 0.5
    x = np.array([0.1, 0.7])
    preds = predict_with_hypothesis(theta, x)
    assert preds.tolist() == [0, 1]


def test_likelihood_reasonable_range():
    X = np.array([[0.2], [0.8]])
    y = np.array([0, 1])
    likelihood = likelihood_of_dataset(0.5, X, y, noise_level=0.1)
    assert 0 <= likelihood <= 1

