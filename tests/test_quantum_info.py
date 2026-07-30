"""Fidelity, expectation values, partial trace, entropy: known values."""

import math

import numpy as np
import pytest

from qcircsim import (
    DensityMatrix,
    QuantumCircuit,
    Statevector,
    entanglement_entropy,
    expectation,
    partial_trace,
    pauli_operator,
    purity,
    random_statevector,
    state_fidelity,
)

SQ2 = 1 / math.sqrt(2)


def bell_state():
    qc = QuantumCircuit(2)
    return qc.h(0).cx(0, 1).statevector()


def test_fidelity_pure_states():
    zero = Statevector.from_label("0")
    one = Statevector.from_label("1")
    plus = Statevector([SQ2, SQ2])
    assert state_fidelity(zero, zero) == pytest.approx(1.0)
    assert state_fidelity(zero, one) == pytest.approx(0.0)
    assert state_fidelity(zero, plus) == pytest.approx(0.5)
    # global phase is irrelevant
    assert state_fidelity(zero, np.array([1j, 0])) == pytest.approx(1.0)


def test_fidelity_pure_vs_mixed():
    zero = Statevector.from_label("0")
    mixed = DensityMatrix(np.eye(2) / 2)
    assert state_fidelity(zero, mixed) == pytest.approx(0.5)
    assert state_fidelity(mixed, zero) == pytest.approx(0.5)


def test_fidelity_mixed_mixed():
    mixed = DensityMatrix(np.eye(2) / 2)
    assert state_fidelity(mixed, mixed) == pytest.approx(1.0)
    rho = DensityMatrix([[0.9, 0], [0, 0.1]])
    sigma = DensityMatrix([[0.2, 0], [0, 0.8]])
    # for commuting states: F = (sum_i sqrt(p_i q_i))^2
    expected = (math.sqrt(0.9 * 0.2) + math.sqrt(0.1 * 0.8)) ** 2
    assert state_fidelity(rho, sigma) == pytest.approx(expected)


def test_fidelity_bell_pure_dm_consistency():
    state = bell_state()
    assert state_fidelity(state, state.to_density_matrix()) == pytest.approx(1.0)


def test_expectation_single_qubit():
    zero = Statevector.from_label("0")
    plus = Statevector([SQ2, SQ2])
    assert expectation(zero, "Z") == pytest.approx(1.0)
    assert expectation(zero, "X") == pytest.approx(0.0)
    assert expectation(plus, "X") == pytest.approx(1.0)
    assert expectation(plus, "Z") == pytest.approx(0.0)


def test_expectation_bell_correlations():
    state = bell_state()
    assert expectation(state, "ZZ") == pytest.approx(1.0)
    assert expectation(state, "XX") == pytest.approx(1.0)
    assert expectation(state, "YY") == pytest.approx(-1.0)
    assert expectation(state, "ZI") == pytest.approx(0.0)
    # also via the density matrix
    assert expectation(state.to_density_matrix(), "ZZ") == pytest.approx(1.0)


def test_expectation_hamiltonian_terms():
    state = bell_state()
    hamiltonian = [(0.5, "ZZ"), (-0.25, "XX"), (2.0, "IZ")]
    assert expectation(state, hamiltonian) == pytest.approx(0.5 - 0.25)


def test_expectation_matrix_operator():
    zero = Statevector.from_label("0")
    number_operator = np.diag([0, 1])
    assert expectation(zero, number_operator) == pytest.approx(0.0)


def test_expectation_via_circuit_method():
    qc = QuantumCircuit(2)
    qc.h(0).cx(0, 1)
    assert qc.expectation("ZZ") == pytest.approx(1.0)


def test_pauli_operator_matrix():
    assert np.allclose(
        pauli_operator("ZX"),
        np.kron(np.diag([1, -1]), [[0, 1], [1, 0]]),
    )
    with pytest.raises(ValueError, match="Pauli"):
        pauli_operator("ZQ")


def test_partial_trace_bell():
    reduced = partial_trace(bell_state(), [0])
    assert np.allclose(reduced.data, np.eye(2) / 2)
    assert reduced.purity() == pytest.approx(0.5)


def test_partial_trace_product_state():
    qc = QuantumCircuit(2)
    qc.x(1)
    reduced = partial_trace(qc.statevector(), [1])
    assert np.allclose(reduced.data, [[0, 0], [0, 1]])


def test_partial_trace_ordering():
    # keep=[1, 0] swaps the qubit order of the reduced state
    qc = QuantumCircuit(3)
    qc.x(0)
    reduced = partial_trace(qc.statevector(), [2, 0])
    # qubit 2 is |0>, qubit 0 is |1> -> reduced state |01>
    assert np.isclose(reduced.data[1, 1].real, 1.0)


def test_entanglement_entropy():
    assert entanglement_entropy(bell_state(), [0]) == pytest.approx(1.0)
    product = QuantumCircuit(2).h(0).statevector()
    assert entanglement_entropy(product, [0]) == pytest.approx(0.0, abs=1e-9)


def test_purity():
    assert purity(bell_state()) == pytest.approx(1.0)
    assert purity(DensityMatrix(np.eye(4) / 4)) == pytest.approx(0.25)


def test_random_statevector():
    state = random_statevector(3, seed=1)
    assert np.isclose(np.linalg.norm(state.data), 1.0)
    again = random_statevector(3, seed=1)
    assert np.allclose(state.data, again.data)
    different = random_statevector(3, seed=2)
    assert not np.allclose(state.data, different.data)
