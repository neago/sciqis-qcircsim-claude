"""Gate library correctness: matrices, unitarity, identities, inverses."""

import math

import numpy as np
import pytest

from qcircsim import Gate, gates

SQ2 = 1 / math.sqrt(2)

ALL_GATES = [
    gates.i(), gates.x(), gates.y(), gates.z(), gates.h(), gates.s(),
    gates.sdg(), gates.t(), gates.tdg(), gates.sx(), gates.sxdg(),
    gates.rx(0.7), gates.ry(-1.3), gates.rz(2.1), gates.p(0.4),
    gates.u(0.5, 1.1, -0.6), gates.cx(), gates.cy(), gates.cz(), gates.ch(),
    gates.cp(0.8), gates.crx(1.9), gates.cry(-0.2), gates.crz(0.9),
    gates.swap(), gates.iswap(), gates.ccx(), gates.cswap(),
]


@pytest.mark.parametrize("gate", ALL_GATES, ids=lambda g: g.name)
def test_unitarity(gate):
    dim = 2**gate.num_qubits
    assert np.allclose(gate.matrix @ gate.matrix.conj().T, np.eye(dim))


def test_known_matrices():
    assert np.allclose(gates.x().matrix, [[0, 1], [1, 0]])
    assert np.allclose(gates.h().matrix, [[SQ2, SQ2], [SQ2, -SQ2]])
    assert np.allclose(gates.s().matrix, np.diag([1, 1j]))
    assert np.allclose(
        gates.cx().matrix,
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
    )
    toffoli = np.eye(8)
    toffoli[6:, 6:] = [[0, 1], [1, 0]]
    assert np.allclose(gates.ccx().matrix, toffoli)


def test_gate_identities():
    h, x, z = gates.h().matrix, gates.x().matrix, gates.z().matrix
    assert np.allclose(h @ z @ h, x)                       # HZH = X
    assert np.allclose(gates.t().matrix @ gates.t().matrix, gates.s().matrix)
    assert np.allclose(gates.s().matrix @ gates.s().matrix, z)
    assert np.allclose(gates.sx().matrix @ gates.sx().matrix, x)


def test_swap_from_cnots():
    # SWAP = CX(0,1) CX(1,0) CX(0,1), checked via circuit composition
    from qcircsim import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.cx(0, 1).cx(1, 0).cx(0, 1)
    assert np.allclose(qc.to_matrix(), gates.swap().matrix)


def test_rotation_periodicity():
    # A 2π rotation is -identity (spinor sign flip)
    assert np.allclose(gates.rx(2 * math.pi).matrix, -np.eye(2))
    assert np.allclose(gates.ry(2 * math.pi).matrix, -np.eye(2))
    assert np.allclose(gates.rz(2 * math.pi).matrix, -np.eye(2))


def test_u_gate_special_cases():
    assert np.allclose(gates.u(math.pi / 2, 0, math.pi).matrix, gates.h().matrix)
    assert np.allclose(gates.u(math.pi, 0, math.pi).matrix, gates.x().matrix)


@pytest.mark.parametrize("gate", ALL_GATES, ids=lambda g: g.name)
def test_inverse(gate):
    inverse = gate.inverse()
    dim = 2**gate.num_qubits
    assert np.allclose(gate.matrix @ inverse.matrix, np.eye(dim))


def test_inverse_names():
    assert gates.s().inverse().name == "sdg"
    assert gates.tdg().inverse().name == "t"
    assert gates.rx(0.5).inverse().params == (-0.5,)
    assert gates.h().inverse().name == "h"


def test_custom_gate_inverse_roundtrip():
    matrix = gates.u(0.3, 0.9, -1.2).matrix
    custom = Gate("mygate", 1, matrix)
    assert np.allclose(custom.inverse().matrix @ matrix, np.eye(2))
    assert custom.inverse().inverse().name == "mygate"


def test_control():
    assert np.allclose(gates.x().control().matrix, gates.cx().matrix)
    assert np.allclose(gates.x().control(2).matrix, gates.ccx().matrix)
    assert np.allclose(gates.swap().control().matrix, gates.cswap().matrix)
    # controlled-phase is symmetric and diagonal
    assert np.allclose(
        gates.p(0.7).control().matrix,
        np.diag([1, 1, 1, np.exp(0.7j)]),
    )


def test_non_unitary_rejected():
    with pytest.raises(ValueError, match="not unitary"):
        Gate("bad", 1, [[1, 0], [0, 2]])
    with pytest.raises(ValueError, match="matrix"):
        Gate("bad", 2, np.eye(2))


def test_check_false_bypasses_unitarity_check():
    gate = Gate("bad", 1, [[1, 0], [0, 2]], check=False)
    assert gate.matrix[1, 1] == 2
    # shape validation is unconditional, even with check=False
    with pytest.raises(ValueError, match="matrix"):
        Gate("bad", 2, np.eye(2), check=False)


def test_qasm_aliases():
    assert np.allclose(gates.STANDARD_GATES["u1"](0.3).matrix,
                       gates.p(0.3).matrix)
    assert np.allclose(gates.STANDARD_GATES["u2"](0.1, 0.2).matrix,
                       gates.u(math.pi / 2, 0.1, 0.2).matrix)
