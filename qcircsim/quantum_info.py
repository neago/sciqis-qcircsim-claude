"""State analysis tools: fidelity, expectation values, partial trace, entropy.

All functions accept :class:`~qcircsim.simulate.Statevector`,
:class:`~qcircsim.simulate.DensityMatrix`, or plain NumPy arrays
(1-D → statevector, 2-D → density matrix).

Pauli strings follow the same convention as bitstrings: character ``i``
acts on qubit ``i``, so ``"ZXI"`` means Z on qubit 0, X on qubit 1,
identity on qubit 2.
"""

from __future__ import annotations

import string

import numpy as np

from .simulate import DensityMatrix, Statevector, _apply_matrix

_PAULIS = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def _coerce(state):
    """Return (kind, array, num_qubits) with kind 'sv' or 'dm'."""
    if isinstance(state, Statevector):
        return "sv", state.data, state.num_qubits
    if isinstance(state, DensityMatrix):
        return "dm", state.data, state.num_qubits
    array = np.asarray(state, dtype=complex)
    if array.ndim == 1 or (array.ndim > 2 and array.shape.count(2) == array.ndim):
        array = array.ravel()
        return "sv", array, int(np.log2(array.size))
    if array.ndim == 2 and array.shape[0] == array.shape[1]:
        return "dm", array, int(np.log2(array.shape[0]))
    raise ValueError(f"cannot interpret state with shape {array.shape}")


def _apply_pauli_string(tensor, label):
    """Apply a Pauli string to the first ``len(label)`` axes of a tensor."""
    for qubit, char in enumerate(label):
        pauli = _PAULIS.get(char.upper())
        if pauli is None:
            raise ValueError(f"invalid Pauli character {char!r} in {label!r}")
        if char.upper() != "I":
            tensor = _apply_matrix(tensor, pauli, [qubit])
    return tensor


def expectation(state, operator):
    """Expectation value of an operator in a state.

    ``operator`` may be:

    * a Pauli string, e.g. ``"ZZ"`` or ``"XIY"`` (one character per qubit),
    * a Hermitian matrix of matching dimension,
    * a list of ``(coefficient, pauli_string)`` terms, e.g.
      ``[(0.5, "ZZ"), (-1.0, "XX")]`` — handy for Hamiltonians.

    Returns a real float (``⟨ψ|O|ψ⟩`` or ``Tr(ρO)``).
    """
    kind, array, n = _coerce(state)

    if isinstance(operator, str):
        operator = [(1.0, operator)]
    if isinstance(operator, (list, tuple)) and operator and \
            isinstance(operator[0], (list, tuple)):
        total = 0.0
        for coeff, label in operator:
            if len(label) != n:
                raise ValueError(
                    f"Pauli string {label!r} has length {len(label)}, "
                    f"expected {n}"
                )
            if kind == "sv":
                tensor = _apply_pauli_string(array.reshape((2,) * n), label)
                total += coeff * np.vdot(array, tensor.ravel()).real
            else:
                tensor = _apply_pauli_string(array.reshape((2,) * (2 * n)), label)
                total += coeff * np.trace(tensor.reshape(2**n, 2**n)).real
        return float(total)

    matrix = np.asarray(operator, dtype=complex)
    if matrix.shape != (2**n, 2**n):
        raise ValueError(f"operator shape {matrix.shape} does not match "
                         f"{n}-qubit state")
    if kind == "sv":
        return float(np.vdot(array, matrix @ array).real)
    return float(np.trace(matrix @ array).real)


def pauli_operator(label):
    """Return the full matrix of a Pauli string (qubit 0 = leftmost factor)."""
    matrix = np.array([[1]], dtype=complex)
    for char in label:
        pauli = _PAULIS.get(char.upper())
        if pauli is None:
            raise ValueError(f"invalid Pauli character {char!r} in {label!r}")
        matrix = np.kron(matrix, pauli)
    return matrix


def _sqrtm_psd(matrix):
    """Matrix square root of a positive-semidefinite Hermitian matrix."""
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    eigenvalues = np.clip(eigenvalues, 0, None)
    return (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.conj().T


def state_fidelity(state_a, state_b):
    """Fidelity between two states (each pure or mixed).

    For pure states this is ``|⟨a|b⟩|²``; for mixed states the Uhlmann
    fidelity ``(Tr √(√ρ σ √ρ))²``.  Returns a float in [0, 1].
    """
    kind_a, a, n_a = _coerce(state_a)
    kind_b, b, n_b = _coerce(state_b)
    if n_a != n_b:
        raise ValueError("states have different numbers of qubits")
    if kind_a == "sv" and kind_b == "sv":
        return float(abs(np.vdot(a, b)) ** 2)
    if kind_a == "sv":
        return float(np.real(np.vdot(a, b @ a)))
    if kind_b == "sv":
        return float(np.real(np.vdot(b, a @ b)))
    sqrt_a = _sqrtm_psd(a)
    eigenvalues = np.linalg.eigvalsh(sqrt_a @ b @ sqrt_a)
    return float(np.sum(np.sqrt(np.clip(eigenvalues, 0, None))) ** 2)


def partial_trace(state, keep):
    """Trace out all qubits except those in ``keep``.

    Returns a :class:`DensityMatrix` on the kept qubits, ordered as in
    ``keep``.
    """
    kind, array, n = _coerce(state)
    if isinstance(keep, int):
        keep = [keep]
    keep = list(keep)
    if kind == "sv":
        array = np.outer(array, array.conj())
    tensor = array.reshape((2,) * (2 * n))
    letters = string.ascii_letters
    row = list(letters[:n])
    col = [letters[n + q] if q in keep else letters[q] for q in range(n)]
    out = "".join(letters[q] for q in keep) + "".join(letters[n + q] for q in keep)
    reduced = np.einsum("".join(row + col) + "->" + out, tensor)
    dim = 2 ** len(keep)
    return DensityMatrix(reduced.reshape(dim, dim), len(keep))


def entanglement_entropy(state, subsystem):
    """Von Neumann entropy (in bits) of the reduced state on ``subsystem``.

    For a pure state this is the entanglement entropy between ``subsystem``
    and the rest.
    """
    reduced = partial_trace(state, subsystem)
    eigenvalues = np.linalg.eigvalsh(reduced.data)
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    return float(-np.sum(eigenvalues * np.log2(eigenvalues)))


def purity(state):
    """Return Tr(ρ²) — 1 for pure states, 1/2ⁿ for maximally mixed."""
    kind, array, _ = _coerce(state)
    if kind == "sv":
        return 1.0
    return float(np.real(np.trace(array @ array)))


def random_statevector(num_qubits, seed=None):
    """Return a Haar-random :class:`Statevector` on ``num_qubits`` qubits."""
    rng = np.random.default_rng(seed)
    amplitudes = rng.normal(size=2**num_qubits) + 1j * rng.normal(size=2**num_qubits)
    return Statevector(amplitudes / np.linalg.norm(amplitudes), num_qubits)
