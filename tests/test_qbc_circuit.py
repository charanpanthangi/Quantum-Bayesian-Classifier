"""Tests for quantum circuit helpers."""

import numpy as np

from app.qbc_circuit import build_qbc_ansatz, map_basis_to_hypotheses, sample_hypotheses, statevector_probabilities


def test_ansatz_parameter_count_and_qubits():
    circuit = build_qbc_ansatz(num_qubits=3, num_layers=1)
    assert circuit.num_qubits == 3
    # Two parameters per qubit per layer
    assert len(circuit.parameters) == 6


def test_statevector_probability_length():
    circuit = build_qbc_ansatz(num_qubits=2, num_layers=1)
    params = np.zeros(len(circuit.parameters))
    probs = statevector_probabilities(params, circuit)
    assert len(probs) == 4
    assert np.isclose(np.sum(probs), 1.0)


def test_sampling_returns_valid_indices():
    circuit = build_qbc_ansatz(num_qubits=2, num_layers=1)
    params = np.zeros(len(circuit.parameters))
    counts = sample_hypotheses(params, circuit, n_shots=50)
    assert all(0 <= idx < 4 for idx in counts.keys())


def test_map_basis_to_hypotheses_normalizes():
    probs = np.array([0.2, 0.2, 0.1, 0.5])
    mapped = map_basis_to_hypotheses(probs, num_hypotheses=3)
    assert len(mapped) == 3
    assert np.isclose(np.sum(mapped), 1.0)

