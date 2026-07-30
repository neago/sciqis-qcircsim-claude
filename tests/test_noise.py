"""Noise channels and noisy simulation: analytic checks and consistency
between the exact density-matrix engine and Monte Carlo trajectories."""

import math

import numpy as np
import pytest

from qcircsim import (
    Channel,
    NoiseModel,
    QuantumCircuit,
    amplitude_damping,
    bit_flip,
    depolarizing,
    phase_damping,
    phase_flip,
    state_fidelity,
)

ALL_CHANNELS = [
    depolarizing(0.13), bit_flip(0.3), phase_flip(0.25),
    amplitude_damping(0.4), phase_damping(0.6),
]


@pytest.mark.parametrize("channel", ALL_CHANNELS, ids=lambda c: c.name)
def test_trace_preservation(channel):
    completeness = sum(k.conj().T @ k for k in channel.kraus)
    assert np.allclose(completeness, np.eye(2))


def test_invalid_channels_rejected():
    with pytest.raises(ValueError, match="trace-preserving"):
        Channel([np.eye(2) * 0.5])
    with pytest.raises(ValueError):
        depolarizing(1.5)


def test_bit_flip_deterministic():
    noise = NoiseModel().add(bit_flip(1.0))
    qc = QuantumCircuit(1)
    qc.id(0)
    rho = qc.density_matrix(noise=noise)
    assert np.allclose(rho.data, [[0, 0], [0, 1]])   # |0> flipped to |1>


def test_bit_flip_probabilities():
    noise = NoiseModel().add(bit_flip(0.3))
    qc = QuantumCircuit(1)
    qc.x(0)   # |1>, then flipped back with probability 0.3
    rho = qc.density_matrix(noise=noise)
    assert np.allclose(rho.probabilities(), [0.3, 0.7])


def test_amplitude_damping_analytic():
    gamma = 0.35
    noise = NoiseModel().add(amplitude_damping(gamma))
    qc = QuantumCircuit(1)
    qc.x(0)
    rho = qc.density_matrix(noise=noise)
    assert np.allclose(rho.data, [[gamma, 0], [0, 1 - gamma]])


def test_phase_damping_kills_coherence():
    gamma = 0.5
    noise = NoiseModel().add(phase_damping(gamma), gates=["h"])
    qc = QuantumCircuit(1)
    qc.h(0)
    rho = qc.density_matrix(noise=noise)
    coherence = abs(rho.data[0, 1])
    assert coherence == pytest.approx(0.5 * math.sqrt(1 - gamma))


def test_depolarized_bell_fidelity_analytic():
    """One depolarizing channel (strength p) on half a Bell pair gives
    fidelity 1 - 3p/4 with the ideal Bell state."""
    p = 0.2
    noise = NoiseModel().add(depolarizing(p), gates=["id"])
    qc = QuantumCircuit(2)
    qc.h(0).cx(0, 1).id(0)     # id carries the noise; unitarily trivial
    rho = qc.density_matrix(noise=noise)
    ideal = QuantumCircuit(2).h(0).cx(0, 1).statevector()
    assert state_fidelity(ideal, rho) == pytest.approx(1 - 3 * p / 4)
    assert rho.purity() < 1.0


def test_noiseless_density_matrix_is_pure_projection():
    qc = QuantumCircuit(3)
    qc.h(0).cx(0, 1).cx(1, 2).t(2)
    state = qc.statevector()
    rho = qc.density_matrix()
    assert np.allclose(rho.data, np.outer(state.data, state.data.conj()),
                       atol=1e-10)


def test_noise_model_gate_and_qubit_filters():
    noise = NoiseModel().add(bit_flip(1.0), gates=["x"], qubits=[1])
    qc = QuantumCircuit(2)
    qc.x(0).x(1)   # only the x on qubit 1 gets the (deterministic) flip
    rho = qc.density_matrix(noise=noise)
    assert rho.probabilities_dict() == pytest.approx({"10": 1.0})


def test_noise_on_two_qubit_gates_hits_both_qubits():
    noise = NoiseModel().add(bit_flip(1.0), gates=["cx"])
    qc = QuantumCircuit(2)
    qc.x(0).cx(0, 1)   # |11> then both qubits flipped -> |00>
    rho = qc.density_matrix(noise=noise)
    assert rho.probabilities_dict() == pytest.approx({"00": 1.0})


def test_trajectories_match_density_matrix():
    """Monte Carlo sampling with noise must agree with the exact density
    matrix within statistical error."""
    noise = NoiseModel().add(depolarizing(0.15))
    qc = QuantumCircuit(2)
    qc.h(0).cx(0, 1).ry(0.7, 1)
    exact = qc.density_matrix(noise=noise).probabilities()

    qc.measure_all()
    shots = 8000
    result = qc.run(shots=shots, seed=42, noise=noise)
    for index, probability in enumerate(exact):
        key = format(index, "02b")
        observed = result.counts.get(key, 0) / shots
        sigma = math.sqrt(probability * (1 - probability) / shots)
        assert abs(observed - probability) < 5 * sigma + 1e-9


def test_noisy_run_with_mid_circuit_measurement():
    noise = NoiseModel().add(bit_flip(1.0), gates=["id"])
    qc = QuantumCircuit(2)
    qc.id(0)                    # deterministically flips qubit 0 to |1>
    qc.measure(0, 0)
    qc.x(1, condition=(0, 1))
    qc.measure(1, 1)
    assert qc.run(shots=30, seed=0, noise=noise).counts == {"11": 30}


def test_mixed_state_fidelity_uhlmann_vs_trajectory_purity():
    noise = NoiseModel().add(depolarizing(0.4))
    qc = QuantumCircuit(1)
    qc.h(0)
    rho = qc.density_matrix(noise=noise)
    # depolarizing(p) shrinks the Bloch vector by (1 - p)
    plus = QuantumCircuit(1).h(0).statevector()
    expected_fidelity = (1 + (1 - 0.4)) / 2
    assert state_fidelity(plus, rho) == pytest.approx(expected_fidelity)


def test_noise_model_repr():
    noise = NoiseModel().add(depolarizing(0.01), gates=["cx"])
    assert "depolarizing" in repr(noise) and "cx" in repr(noise)
