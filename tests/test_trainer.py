"""Integration-style test for the trainer pipeline."""

from app.trainer import run_experiment


def test_run_experiment_executes():
    result = run_experiment(n_points=12, n_steps=5, num_layers=1, generate_plots=False)
    assert result.posterior_classical.shape[0] == result.posterior_quantum.shape[0]
    assert "accuracy_classical" in result.metrics
    assert len(result.training.losses) == 5

