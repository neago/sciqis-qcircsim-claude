"""A deliberately naive reference simulator used to cross-check qcircsim.

Uses a completely different algorithm from the package (explicit 2^n x 2^n
matrices assembled element by element), so agreement between the two is
strong evidence of correctness.
"""

import numpy as np

from qcircsim.gates import Gate


def embed(gate_matrix, qubits, num_qubits):
    """Return the full 2^n x 2^n matrix of a gate acting on ``qubits``.

    Qubit 0 is the most significant bit of the basis-state index; the first
    qubit in ``qubits`` is the most significant bit of the gate's own index.
    """
    dim = 2**num_qubits
    k = len(qubits)
    full = np.zeros((dim, dim), dtype=complex)
    for col in range(dim):
        bits = [(col >> (num_qubits - 1 - q)) & 1 for q in range(num_qubits)]
        sub_col = 0
        for q in qubits:
            sub_col = (sub_col << 1) | bits[q]
        for sub_row in range(2**k):
            amplitude = gate_matrix[sub_row, sub_col]
            if amplitude == 0:
                continue
            new_bits = list(bits)
            for j, q in enumerate(qubits):
                new_bits[q] = (sub_row >> (k - 1 - j)) & 1
            row = 0
            for b in new_bits:
                row = (row << 1) | b
            full[row, col] += amplitude
    return full


def simulate(circuit):
    """Statevector of a measurement-free circuit, the slow obvious way."""
    dim = 2**circuit.num_qubits
    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1
    for inst in circuit.instructions:
        if inst.op == "barrier":
            continue
        assert isinstance(inst.op, Gate), "reference handles unitary circuits only"
        psi = embed(inst.op.matrix, list(inst.qubits), circuit.num_qubits) @ psi
    return psi
