"""OpenQASM 2.0 export/import: content checks, roundtrips, reference input."""

import math

import numpy as np
import pytest

from qcircsim import QuantumCircuit, gates
from test_circuit import random_circuit


def equal_up_to_global_phase(a, b, atol=1e-9):
    index = np.argmax(np.abs(a))
    if abs(b.flat[index]) < atol:
        return False
    phase = a.flat[index] / b.flat[index]
    return np.allclose(a, phase * b, atol=atol)


def test_export_bell():
    qc = QuantumCircuit(2)
    qc.h(0).cx(0, 1).measure_all()
    qasm = qc.to_qasm()
    assert qasm.startswith('OPENQASM 2.0;\ninclude "qelib1.inc";')
    assert "qreg q[2];" in qasm
    assert "creg c[2];" in qasm
    assert "h q[0];" in qasm
    assert "cx q[0],q[1];" in qasm
    assert "measure q[0] -> c[0];" in qasm


def test_export_angles_as_pi_fractions():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2, 0).rz(-math.pi, 0).p(3 * math.pi / 4, 0).ry(0.123, 0)
    qasm = qc.to_qasm()
    assert "rx(pi/2)" in qasm
    assert "rz(-pi)" in qasm
    assert "u1(3*pi/4)" in qasm      # p exports under its qelib1 name
    assert "ry(0.123)" in qasm


def test_export_raw_matrix_raises():
    qc = QuantumCircuit(1)
    qc.unitary([[0, 1], [1, 0]], 0, name="mystery")
    with pytest.raises(ValueError, match="no QASM representation"):
        qc.to_qasm()


def test_bell_roundtrip_statevector():
    qc = QuantumCircuit(2)
    qc.h(0).cx(0, 1)
    back = QuantumCircuit.from_qasm(qc.to_qasm())
    assert np.allclose(back.statevector().data, qc.statevector().data)


def test_random_circuit_roundtrip_matrix():
    # compare up to global phase: sx/sxdg export as phase-shifted definitions
    for seed in range(3):
        qc = random_circuit(4, 30, seed=seed)
        back = QuantumCircuit.from_qasm(qc.to_qasm())
        assert back.num_qubits == qc.num_qubits
        assert equal_up_to_global_phase(back.to_matrix(), qc.to_matrix())


def test_iswap_roundtrip_exact():
    # the exported iswap definition is exact (verified analytically)
    qc = QuantumCircuit(2)
    qc.iswap(0, 1)
    back = QuantumCircuit.from_qasm(qc.to_qasm())
    assert np.allclose(back.to_matrix(), gates.iswap().matrix, atol=1e-10)


def test_composite_gate_exported_as_definition():
    bell = QuantumCircuit(2)
    bell.h(0).cx(0, 1)
    qc = QuantumCircuit(3)
    qc.append(bell.to_gate("bellpair"), [0, 2])
    qasm = qc.to_qasm()
    assert "gate bellpair a,b { h a; cx a,b; }" in qasm
    back = QuantumCircuit.from_qasm(qasm)
    assert np.allclose(back.statevector().data, qc.statevector().data)


def test_conditions_roundtrip():
    qc = QuantumCircuit(2)
    qc.h(0).measure(0, 0)
    qc.x(1, condition=(0, 1))
    qc.measure(1, 1)
    qasm = qc.to_qasm()
    # conditions force one classical register per bit
    assert "creg c0[1];" in qasm and "creg c1[1];" in qasm
    assert "if(c0==1) x q[1];" in qasm
    back = QuantumCircuit.from_qasm(qasm)
    counts = back.run(shots=200, seed=4).counts
    assert set(counts) == {"00", "11"}


def test_import_register_broadcasting():
    program = """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[3];
    creg c[3];
    h q;               // broadcast over the register
    cx q[0], q[1];
    measure q -> c;
    """
    qc = QuantumCircuit.from_qasm(program)
    assert qc.count_ops()["h"] == 3
    assert qc.count_ops()["measure"] == 3
    assert len(qc.run(shots=10, seed=0).memory[0]) == 3


def test_import_multiple_registers_flattened():
    program = """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg a[1];
    qreg b[2];
    x a[0];
    x b[1];
    """
    qc = QuantumCircuit.from_qasm(program)
    assert qc.num_qubits == 3
    # a[0] -> qubit 0, b[1] -> qubit 2
    assert qc.statevector().probabilities_dict() == pytest.approx({"101": 1.0})


def test_import_user_gate_definition():
    program = """
    OPENQASM 2.0;
    include "qelib1.inc";
    gate majority a,b,c { cx c,b; cx c,a; ccx a,b,c; }
    gate entangle(theta) a,b { ry(theta) a; cx a,b; }
    qreg q[3];
    entangle(pi/2) q[0], q[1];
    majority q[0], q[1], q[2];
    """
    qc = QuantumCircuit.from_qasm(program)
    direct = QuantumCircuit(3)
    direct.ry(math.pi / 2, 0).cx(0, 1)
    direct.cx(2, 1).cx(2, 0).ccx(0, 1, 2)
    assert np.allclose(qc.statevector().data, direct.statevector().data)


def test_import_parameter_expressions():
    program = """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[1];
    rx(pi/4 + pi/4) q[0];
    rz(2*cos(0)) q[0];
    """
    qc = QuantumCircuit.from_qasm(program)
    assert qc.instructions[0].op.params == pytest.approx((math.pi / 2,))
    assert qc.instructions[1].op.params == pytest.approx((2.0,))


def test_import_qelib1_aliases():
    program = """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    u1(pi/8) q[0];
    u2(0, pi) q[0];
    u3(pi, 0, pi) q[1];
    cu1(pi/2) q[0], q[1];
    """
    qc = QuantumCircuit.from_qasm(program)
    names = [inst.op.name for inst in qc.instructions]
    assert len(names) == 4
    # u2(0, pi) = u(pi/2, 0, pi) = H
    assert np.allclose(qc.instructions[1].op.matrix, gates.h().matrix)
    assert np.allclose(qc.instructions[2].op.matrix, gates.x().matrix)


def test_import_reset_and_barrier():
    program = """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    creg c[2];
    h q[0];
    barrier q;
    reset q[0];
    measure q[0] -> c[0];
    """
    qc = QuantumCircuit.from_qasm(program)
    assert qc.run(shots=20, seed=1).counts == {"00": 20}


def test_import_errors():
    with pytest.raises(ValueError, match="opaque"):
        QuantumCircuit.from_qasm(
            'OPENQASM 2.0;\nqreg q[1];\nopaque blackbox a;'
        )
    with pytest.raises(ValueError, match="unknown gate"):
        QuantumCircuit.from_qasm('OPENQASM 2.0;\nqreg q[1];\nfoo q[0];')
    with pytest.raises(ValueError, match="no qubits"):
        QuantumCircuit.from_qasm("OPENQASM 2.0;")
    with pytest.raises(ValueError, match="single-bit"):
        QuantumCircuit.from_qasm(
            'OPENQASM 2.0;\nqreg q[1];\ncreg c[2];\nif(c==1) x q[0];'
        )
    with pytest.raises(ValueError, match="unsupported|unknown"):
        QuantumCircuit.from_qasm(
            'OPENQASM 2.0;\nqreg q[1];\nrx(__import__("os")) q[0];'
        )


def test_import_only_qasm2():
    with pytest.raises(ValueError, match="2.0"):
        QuantumCircuit.from_qasm('OPENQASM 3.0;\nqreg q[1];')
