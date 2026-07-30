"""Simulation correctness: exact states, sampling statistics, mid-circuit
measurement, classical control, teleportation."""

import math

import numpy as np
import pytest

import reference
from qcircsim import QuantumCircuit, gates, partial_trace, state_fidelity
from test_circuit import random_circuit

SQ2 = 1 / math.sqrt(2)


def bell():
    qc = QuantumCircuit(2)
    return qc.h(0).cx(0, 1)


def test_bell_state():
    state = bell().statevector()
    assert np.allclose(state.data, [SQ2, 0, 0, SQ2])
    assert state.probabilities_dict() == pytest.approx({"00": 0.5, "11": 0.5})


def test_ghz_state():
    qc = QuantumCircuit(3)
    qc.h(0).cx(0, 1).cx(1, 2)
    state = qc.statevector()
    assert np.isclose(abs(state["000"]), SQ2)
    assert np.isclose(abs(state["111"]), SQ2)


def test_bit_ordering_convention():
    # qubit 0 is the leftmost bit of the bitstring
    qc = QuantumCircuit(2)
    qc.x(0)
    state = qc.statevector()
    assert np.isclose(abs(state["10"]), 1.0)
    qc.measure_all()
    assert qc.run(shots=10, seed=1).counts == {"10": 10}


def test_statevector_deterministic_without_measurement():
    qc = random_circuit(4, 30, seed=7)
    assert np.allclose(qc.statevector().data, qc.statevector().data)


def test_random_circuits_against_reference():
    for seed in range(5):
        qc = random_circuit(5, 40, seed=seed)
        assert np.allclose(qc.statevector().data, reference.simulate(qc),
                           atol=1e-10)


def test_measurement_collapses_state():
    qc = QuantumCircuit(2)
    qc.h(0).cx(0, 1).measure(0)
    for seed in range(5):
        state = qc.statevector(seed=seed)
        probs = state.probabilities()
        # after measuring one half of a Bell pair, the state is |00> or |11>
        assert np.isclose(probs.max(), 1.0)
        assert int(np.argmax(probs)) in (0, 3)


def test_run_statistics_bell():
    result = bell().measure_all().run(shots=4000, seed=123)
    assert set(result.counts) == {"00", "11"}
    assert result.shots == 4000
    # ~50/50 within 5 sigma (sigma = sqrt(0.25 * 4000) ~ 31.6)
    assert abs(result.counts["00"] - 2000) < 160
    assert len(result.memory) == 4000
    assert sum(result.probabilities().values()) == pytest.approx(1.0)


def test_fast_path_matches_trajectories():
    qc = QuantumCircuit(3)
    qc.h(0).cx(0, 1).ry(0.8, 2).measure_all()
    fast = qc.run(shots=6000, seed=5)
    # an always-true condition (clbit 0 is still 0 here) forces the
    # per-shot trajectory engine without changing the circuit's behaviour
    slow_qc = QuantumCircuit(3)
    slow_qc.h(0, condition=(0, 0)).cx(0, 1).ry(0.8, 2).measure_all()
    slow = slow_qc.run(shots=6000, seed=5)
    for key in set(fast.counts) | set(slow.counts):
        assert abs(fast.counts.get(key, 0) - slow.counts.get(key, 0)) < 300


def test_mid_circuit_measurement_and_feedforward():
    # measure a qubit, then use the outcome to flip another
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.measure(0, 0)
    qc.x(1, condition=(0, 1))
    qc.measure(1, 1)
    assert qc.run(shots=50, seed=2).counts == {"11": 50}


def test_teleportation():
    """Teleport a random state from qubit 0 to qubit 2 using mid-circuit
    measurement and classical feedforward; check unit fidelity."""
    rng = np.random.default_rng(99)
    for trial in range(5):
        theta, phi, lam = rng.uniform(0, 2 * math.pi, size=3)
        prep = gates.u(theta, phi, lam)
        target = prep.matrix @ np.array([1, 0])

        qc = QuantumCircuit(3)
        qc.append(prep, [0])           # state to teleport
        qc.h(1).cx(1, 2)               # Bell pair between 1 and 2
        qc.cx(0, 1).h(0)               # Bell measurement basis
        qc.measure(0, 0).measure(1, 1)
        qc.x(2, condition=(1, 1))      # feedforward corrections
        qc.z(2, condition=(0, 1))

        state = qc.statevector(seed=trial)
        received = partial_trace(state, [2])
        assert state_fidelity(received, target) == pytest.approx(1.0, abs=1e-10)


def test_reset():
    qc = QuantumCircuit(2)
    qc.h(0).cx(0, 1).reset(0)
    for seed in range(4):
        state = qc.statevector(seed=seed)
        # qubit 0 is |0> again; qubit 1 keeps the measured value
        probs = state.probabilities()
        assert probs[2] + probs[3] == pytest.approx(0.0)  # q0 = 1 impossible


def test_initial_state():
    qc = QuantumCircuit(1)
    qc.x(0)
    state = qc.statevector(initial_state=[SQ2, SQ2])
    assert np.allclose(state.data, [SQ2, SQ2])  # |+> is X-invariant


def test_probabilities_with_mid_circuit_measurement():
    # exact, ensemble-averaged distribution (no sampling noise)
    qc = QuantumCircuit(2)
    qc.h(0).measure(0).cx(0, 1)
    probs = qc.probabilities()
    assert probs == pytest.approx({"00": 0.5, "11": 0.5})


def test_run_requires_measurement():
    with pytest.raises(ValueError, match="no measurements"):
        bell().run()


def test_statevector_class():
    state = bell().statevector()
    assert len(state) == 4
    assert state.equiv(np.array([SQ2, 0, 0, SQ2]) * np.exp(0.7j))
    assert not state.equiv([1, 0, 0, 0])
    counts = state.sample(shots=1000, seed=3)
    assert set(counts) == {"00", "11"}
    dm = state.to_density_matrix()
    assert dm.purity() == pytest.approx(1.0)
    assert "|00⟩" in repr(state)


def test_result_helpers():
    qc = QuantumCircuit(1)
    qc.ry(0.6, 0).measure(0)
    result = qc.run(shots=2000, seed=11)
    assert result.most_frequent() == "0"
    assert "Result" in repr(result)
