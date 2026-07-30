"""Performance targets: 10-qubit, 100-gate circuits must simulate in a few
seconds.  Budgets are generous (5 s) to stay robust on slow CI machines; on
a laptop these run in milliseconds."""

import time

from qcircsim import NoiseModel, QuantumCircuit, depolarizing
from test_circuit import random_circuit

BUDGET = 5.0


def timed(function):
    start = time.perf_counter()
    result = function()
    return result, time.perf_counter() - start


def test_statevector_10_qubits_100_gates():
    qc = random_circuit(10, 100, seed=0)
    state, elapsed = timed(qc.statevector)
    assert abs(sum(state.probabilities()) - 1) < 1e-9
    assert elapsed < BUDGET


def test_sampling_10000_shots():
    qc = random_circuit(10, 100, seed=1)
    qc.measure_all()
    result, elapsed = timed(lambda: qc.run(shots=10_000, seed=1))
    assert result.shots == 10_000
    assert elapsed < BUDGET


def test_trajectory_sampling_with_mid_circuit_measurement():
    # mid-circuit measurement + feedforward forces per-shot trajectories
    qc = random_circuit(5, 100, seed=2)
    qc.measure(0, 0)
    qc.x(1, condition=(0, 1))
    qc.measure_all()
    result, elapsed = timed(lambda: qc.run(shots=200, seed=2))
    assert result.shots == 200
    assert elapsed < BUDGET


def test_density_matrix_8_qubits():
    noise = NoiseModel().add(depolarizing(0.01))
    qc = random_circuit(8, 60, seed=3)
    rho, elapsed = timed(lambda: qc.density_matrix(noise=noise))
    assert abs(sum(rho.probabilities()) - 1) < 1e-9
    assert elapsed < BUDGET
