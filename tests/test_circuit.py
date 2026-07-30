"""Circuit construction API: appending, composing, inverting, drawing."""

import numpy as np
import pytest

import reference
from qcircsim import QuantumCircuit, gates


def random_circuit(num_qubits, num_gates, seed):
    """A random unitary circuit mixing 1- and 2-qubit standard gates."""
    rng = np.random.default_rng(seed)
    single = [gates.h, gates.x, gates.s, gates.t, gates.sx]
    rotations = [gates.rx, gates.ry, gates.rz, gates.p]
    two = [gates.cx, gates.cz, gates.swap, gates.iswap]
    qc = QuantumCircuit(num_qubits)
    for _ in range(num_gates):
        kind = rng.integers(3)
        if kind == 0:
            qc.append(single[rng.integers(len(single))](),
                      [int(rng.integers(num_qubits))])
        elif kind == 1:
            qc.append(rotations[rng.integers(len(rotations))](rng.uniform(0, 6.28)),
                      [int(rng.integers(num_qubits))])
        else:
            q1, q2 = rng.choice(num_qubits, size=2, replace=False)
            qc.append(two[rng.integers(len(two))](), [int(q1), int(q2)])
    return qc


def test_chaining_and_lengths():
    qc = QuantumCircuit(2)
    assert qc.h(0).cx(0, 1) is qc
    assert len(qc) == 2
    assert qc.num_clbits == 0
    qc.measure_all()
    assert qc.num_clbits == 2
    assert len(qc) == 4


def test_measure_allocates_clbits():
    qc = QuantumCircuit(3)
    qc.measure(1)            # clbit defaults to qubit index
    assert qc.num_clbits == 2
    qc.measure(0, clbit=5)
    assert qc.num_clbits == 6


def test_condition_allocates_clbits():
    qc = QuantumCircuit(2)
    qc.x(0, condition=(3, 1))
    assert qc.num_clbits == 4


def test_invalid_arguments():
    qc = QuantumCircuit(2)
    with pytest.raises(ValueError, match="out of range"):
        qc.h(2)
    with pytest.raises(ValueError, match="duplicate"):
        qc.cx(1, 1)
    with pytest.raises(ValueError, match="acts on"):
        qc.append(gates.cx(), [0])
    with pytest.raises(ValueError, match="condition value"):
        qc.x(0, condition=(0, 2))


def test_unitary_method():
    qc = QuantumCircuit(1)
    qc.unitary([[0, 1], [1, 0]], 0, name="mynot")
    state = qc.statevector()
    assert np.allclose(state.data, [0, 1])


def test_to_matrix_against_reference():
    for seed in range(3):
        qc = random_circuit(4, 25, seed)
        state = qc.statevector()
        assert np.allclose(state.data, reference.simulate(qc), atol=1e-10)
        # to_matrix column 0 is the state prepared from |0...0>
        assert np.allclose(qc.to_matrix()[:, 0], state.data, atol=1e-10)


def test_inverse_circuit():
    qc = random_circuit(3, 20, seed=42)
    identity = qc.copy().compose(qc.inverse())
    assert np.allclose(identity.to_matrix(), np.eye(8), atol=1e-10)


def test_inverse_rejects_measurement():
    qc = QuantumCircuit(1)
    qc.h(0).measure(0)
    with pytest.raises(ValueError):
        qc.inverse()


def test_compose_with_mapping():
    bell = QuantumCircuit(2)
    bell.h(0).cx(0, 1)
    qc = QuantumCircuit(3)
    qc.compose(bell, qubits=[2, 0])   # bell's q0 -> 2, q1 -> 0
    state = qc.statevector()
    # entangled pair on qubits (2, 0): |000> + |101> over (q0 q1 q2)
    assert np.isclose(abs(state["000"]) ** 2, 0.5)
    assert np.isclose(abs(state["101"]) ** 2, 0.5)


def test_to_gate_composite():
    bell = QuantumCircuit(2)
    bell.h(0).cx(0, 1)
    gate = bell.to_gate("bell")
    qc = QuantumCircuit(4)
    qc.append(gate, [1, 3])
    direct = QuantumCircuit(4)
    direct.h(1).cx(1, 3)
    assert np.allclose(qc.statevector().data, direct.statevector().data)


def test_controlled_composite():
    prep = QuantumCircuit(1)
    prep.x(0)
    controlled = prep.to_gate("prep").control()
    qc = QuantumCircuit(2)
    qc.x(0).append(controlled, [0, 1])
    assert np.isclose(abs(qc.statevector()["11"]) ** 2, 1.0)


def test_depth_and_count_ops():
    qc = QuantumCircuit(3)
    qc.h(0).h(1).h(2)          # depth 1: all parallel
    assert qc.depth() == 1
    qc.cx(0, 1).cx(1, 2)       # serialised on qubit 1
    assert qc.depth() == 3
    qc.barrier()
    assert qc.count_ops() == {"h": 3, "cx": 2}


def test_copy_is_independent():
    qc = QuantumCircuit(2)
    qc.h(0)
    duplicate = qc.copy()
    duplicate.x(1)
    assert len(qc) == 1 and len(duplicate) == 2


def test_draw_contains_expected_tokens():
    qc = QuantumCircuit(2)
    qc.h(0).cx(0, 1).barrier().measure_all()
    art = qc.draw()
    assert "[H]" in art and "●" in art and "⊕" in art
    assert "[M]" in art and "░" in art
    assert art.count("\n") >= 3            # 2 qubit + 2 clbit wires at least
    assert str(qc) == art


def test_draw_condition_and_reset():
    qc = QuantumCircuit(2)
    qc.h(0).measure(0).x(1, condition=(0, 1)).reset(0)
    art = qc.draw()
    assert "●" in art and "|0⟩" in art and "╩" in art


def test_repr():
    qc = QuantumCircuit(2)
    qc.h(0).measure_all()
    assert "2 qubits" in repr(qc)
