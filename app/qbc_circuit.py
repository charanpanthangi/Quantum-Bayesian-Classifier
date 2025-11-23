"""Quantum circuit helpers for representing posterior distributions over hypotheses."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector


def build_qbc_ansatz(num_qubits: int, num_layers: int = 2) -> QuantumCircuit:
    """Build a simple parameterized quantum circuit with rotation and entanglement layers.

    Args:
        num_qubits: Number of qubits required to index hypotheses.
        num_layers: Number of rotation-entanglement blocks.

    Returns:
        QuantumCircuit with free parameters arranged in alternating RY/RZ layers and CZ entanglement.
    """

    circuit = QuantumCircuit(num_qubits, name="qbc_ansatz")
    # Each layer uses an RY and RZ gate on every qubit followed by a chain of CZ gates.
    for layer in range(num_layers):
        ry_params = ParameterVector(f"ry_{layer}", num_qubits)
        rz_params = ParameterVector(f"rz_{layer}", num_qubits)
        for qubit in range(num_qubits):
            circuit.ry(ry_params[qubit], qubit)
            circuit.rz(rz_params[qubit], qubit)
        # Entangle neighboring qubits to spread probability mass.
        for control, target in zip(range(num_qubits - 1), range(1, num_qubits)):
            circuit.cz(control, target)
    return circuit


def _count_parameters(circuit: QuantumCircuit) -> int:
    """Count the number of tunable parameters used by the ansatz."""

    return sum(1 for instr, _, _ in circuit.data if instr.num_params)


def qbc_statevector(params: np.ndarray, base_circuit: QuantumCircuit) -> np.ndarray:
    """Return the statevector for the ansatz with parameters bound.

    Args:
        params: Flat array of rotation angles matching the number of parameters.
        base_circuit: Parameterized ansatz circuit.

    Returns:
        Complex numpy array representing the final statevector amplitudes.
    """

    # Bind parameters in insertion order.
    bound_circuit = base_circuit.assign_parameters(params, inplace=False)
    state = Statevector.from_instruction(bound_circuit)
    return np.asarray(state.data)


def sample_hypotheses(params: np.ndarray, base_circuit: QuantumCircuit, n_shots: int = 256) -> Dict[int, int]:
    """Sample hypothesis indices by measuring the circuit.

    Args:
        params: Rotation parameters for the circuit.
        base_circuit: Parameterized ansatz.
        n_shots: Number of measurement samples.

    Returns:
        Dictionary mapping hypothesis indices to counts observed.
    """

    num_qubits = base_circuit.num_qubits
    circuit = base_circuit.assign_parameters(params, inplace=False)
    # Add measurements at the end for sampling.
    circuit = circuit.copy()
    circuit.measure_all()

    # Use the statevector to simulate sampling for speed and determinism.
    state = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
    probabilities = np.abs(state.data) ** 2
    # Draw samples from the probability distribution.
    outcomes = np.random.choice(2 ** num_qubits, size=n_shots, p=probabilities)
    counts: Dict[int, int] = {}
    for outcome in outcomes:
        counts[int(outcome)] = counts.get(int(outcome), 0) + 1
    return counts


def normalize_probabilities(probs: List[float]) -> np.ndarray:
    """Normalize a list or array of probabilities to sum to one."""

    probs = np.asarray(probs, dtype=float)
    total = float(np.sum(probs))
    if total == 0:
        return np.ones_like(probs) / len(probs)
    return probs / total


def statevector_probabilities(params: np.ndarray, base_circuit: QuantumCircuit) -> np.ndarray:
    """Compute probability distribution over computational basis states."""

    state = qbc_statevector(params, base_circuit)
    return np.abs(state) ** 2


def map_basis_to_hypotheses(probs: np.ndarray, num_hypotheses: int) -> np.ndarray:
    """Map computational basis probabilities to the hypothesis subset.

    Args:
        probs: Probability for each computational basis state.
        num_hypotheses: Number of hypotheses encoded; only first entries are used.

    Returns:
        Probability vector of length num_hypotheses.
    """

    trimmed = probs[:num_hypotheses]
    return normalize_probabilities(trimmed)


__all__ = [
    "build_qbc_ansatz",
    "qbc_statevector",
    "sample_hypotheses",
    "normalize_probabilities",
    "statevector_probabilities",
    "map_basis_to_hypotheses",
]

