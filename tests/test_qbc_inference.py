"""Tests for variational inference logic."""

import numpy as np

from app.qbc_inference import compute_classical_target_posterior, qbc_cost, train_qbc_posterior


def test_compute_target_posterior_sums_to_one():
    X_train = np.array([[0.1], [0.9]])
    y_train = np.array([0, 1])
    hypotheses = np.array([0.3, 0.6])
    prior = np.array([0.5, 0.5])
    posterior = compute_classical_target_posterior(X_train, y_train, hypotheses, prior)
    assert np.isclose(np.sum(posterior), 1.0)


def test_cost_decreases_over_training():
    target = np.array([0.6, 0.4])
    result = train_qbc_posterior(target_probs=target, num_layers=1, n_steps=5, lr=0.5, num_hypotheses=2)
    assert len(result.losses) == 5
    assert result.losses[-1] <= result.losses[0]

