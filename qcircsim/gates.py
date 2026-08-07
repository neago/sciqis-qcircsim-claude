"""Gate definitions: the :class:`Gate` class and the standard gate library.

Matrices follow the convention that the *first* qubit an instruction acts on
is the most significant bit of the basis-state index.  For a two-qubit gate
applied to qubits ``(a, b)``, the matrix is written in the ordered basis
``|ab⟩ = |00⟩, |01⟩, |10⟩, |11⟩``.
"""

from __future__ import annotations

import cmath
import math

import numpy as np

_ATOL = 1e-10


class Gate:
    """A unitary gate acting on one or more qubits.

    Parameters
    ----------
    name:
        Short lowercase identifier (used in drawings and QASM export).
    num_qubits:
        Number of qubits the gate acts on.
    matrix:
        Unitary matrix of shape ``(2**num_qubits, 2**num_qubits)``.
    params:
        Optional tuple of real parameters (e.g. rotation angles).
    check:
        Whether to validate that ``matrix`` is unitary (default ``True``).
        The check is O(dim³) and dominates construction time for large
        matrices; pass ``False`` when the matrix is already known to be
        unitary by construction (all built-in gates do this internally).
        Shape validation always happens regardless of this flag.
    """

    def __init__(self, name, num_qubits, matrix, params=(), check=True):
        matrix = np.array(matrix, dtype=complex)
        dim = 2**num_qubits
        if matrix.shape != (dim, dim):
            raise ValueError(
                f"gate '{name}' on {num_qubits} qubit(s) needs a {dim}x{dim} "
                f"matrix, got {matrix.shape}"
            )
        if check and not np.allclose(matrix @ matrix.conj().T, np.eye(dim), atol=1e-8):
            raise ValueError(f"matrix for gate '{name}' is not unitary")
        matrix.flags.writeable = False
        self.name = name
        self.num_qubits = num_qubits
        self.matrix = matrix
        self.params = tuple(float(p) for p in params)

    def inverse(self):
        """Return the inverse gate.

        Standard gates map to standard gates (``s`` → ``sdg``, ``rx(θ)`` →
        ``rx(-θ)``, ...); anything else falls back to a gate named
        ``"<name>_dg"`` with the conjugate-transposed matrix.
        """
        rule = _INVERSE_RULES.get(self.name)
        if rule is not None:
            return rule(self.params)
        name = self.name[:-3] if self.name.endswith("_dg") else self.name + "_dg"
        return Gate(name, self.num_qubits, self.matrix.conj().T, self.params, check=False)

    def control(self, num_controls=1, name=None):
        """Return the controlled version of this gate.

        The control qubits come first in the qubit list of the resulting
        gate; the gate acts on the remaining qubits when all controls are 1.
        """
        if num_controls < 1:
            raise ValueError("num_controls must be >= 1")
        n = self.num_qubits + num_controls
        dim, sub = 2**n, 2**self.num_qubits
        matrix = np.eye(dim, dtype=complex)
        matrix[dim - sub:, dim - sub:] = self.matrix
        if name is None:
            name = "c" * num_controls + self.name
        return Gate(name, n, matrix, self.params, check=False)

    def __eq__(self, other):
        return (
            isinstance(other, Gate)
            and self.name == other.name
            and self.num_qubits == other.num_qubits
            and np.allclose(self.matrix, other.matrix, atol=_ATOL)
        )

    def __repr__(self):
        args = ", ".join(f"{p:g}" for p in self.params)
        return f"Gate({self.name}({args}))" if args else f"Gate({self.name})"


# ---------------------------------------------------------------------------
# Fixed matrices
# ---------------------------------------------------------------------------

_I = np.eye(2)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
_S = np.diag([1, 1j])
_SDG = np.diag([1, -1j])
_T = np.diag([1, cmath.exp(1j * math.pi / 4)])
_TDG = np.diag([1, cmath.exp(-1j * math.pi / 4)])
_SX = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
_SXDG = _SX.conj().T
_SWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
)
_ISWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex
)


def _u_matrix(theta, phi, lam):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array(
        [
            [c, -cmath.exp(1j * lam) * s],
            [cmath.exp(1j * phi) * s, cmath.exp(1j * (phi + lam)) * c],
        ]
    )


# ---------------------------------------------------------------------------
# Gate factories
# ---------------------------------------------------------------------------

def i():
    """Identity gate."""
    return Gate("id", 1, _I, check=False)


def x():
    """Pauli-X (NOT) gate."""
    return Gate("x", 1, _X, check=False)


def y():
    """Pauli-Y gate."""
    return Gate("y", 1, _Y, check=False)


def z():
    """Pauli-Z gate."""
    return Gate("z", 1, _Z, check=False)


def h():
    """Hadamard gate."""
    return Gate("h", 1, _H, check=False)


def s():
    """S gate (√Z, phase π/2)."""
    return Gate("s", 1, _S, check=False)


def sdg():
    """S† gate (phase −π/2)."""
    return Gate("sdg", 1, _SDG, check=False)


def t():
    """T gate (phase π/4)."""
    return Gate("t", 1, _T, check=False)


def tdg():
    """T† gate (phase −π/4)."""
    return Gate("tdg", 1, _TDG, check=False)


def sx():
    """√X gate."""
    return Gate("sx", 1, _SX, check=False)


def sxdg():
    """√X† gate."""
    return Gate("sxdg", 1, _SXDG, check=False)


def rx(theta):
    """Rotation about the X axis by angle ``theta``."""
    c, s_ = math.cos(theta / 2), math.sin(theta / 2)
    return Gate("rx", 1, [[c, -1j * s_], [-1j * s_, c]], (theta,), check=False)


def ry(theta):
    """Rotation about the Y axis by angle ``theta``."""
    c, s_ = math.cos(theta / 2), math.sin(theta / 2)
    return Gate("ry", 1, [[c, -s_], [s_, c]], (theta,), check=False)


def rz(theta):
    """Rotation about the Z axis by angle ``theta``."""
    e = cmath.exp(1j * theta / 2)
    return Gate("rz", 1, np.diag([e.conjugate(), e]), (theta,), check=False)


def p(theta):
    """Phase gate: ``diag(1, e^{iθ})``."""
    return Gate("p", 1, np.diag([1, cmath.exp(1j * theta)]), (theta,), check=False)


def u(theta, phi, lam):
    """Generic single-qubit gate ``U(θ, φ, λ)`` (OpenQASM convention)."""
    return Gate("u", 1, _u_matrix(theta, phi, lam), (theta, phi, lam), check=False)


def cx():
    """Controlled-X (CNOT); control is the first qubit."""
    return x().control(name="cx")


def cy():
    """Controlled-Y."""
    return y().control(name="cy")


def cz():
    """Controlled-Z."""
    return z().control(name="cz")


def ch():
    """Controlled-Hadamard."""
    return h().control(name="ch")


def cp(theta):
    """Controlled phase gate."""
    return p(theta).control(name="cp")


def crx(theta):
    """Controlled X rotation."""
    return rx(theta).control(name="crx")


def cry(theta):
    """Controlled Y rotation."""
    return ry(theta).control(name="cry")


def crz(theta):
    """Controlled Z rotation."""
    return rz(theta).control(name="crz")


def swap():
    """SWAP gate."""
    return Gate("swap", 2, _SWAP, check=False)


def iswap():
    """iSWAP gate (swap with an i phase on the swapped states)."""
    return Gate("iswap", 2, _ISWAP, check=False)


def ccx():
    """Toffoli (doubly controlled X)."""
    return x().control(2, name="ccx")


def cswap():
    """Fredkin (controlled SWAP)."""
    return swap().control(name="cswap")


#: Factories for all standard gates, keyed by gate name (plus QASM aliases).
STANDARD_GATES = {
    "id": i, "x": x, "y": y, "z": z, "h": h, "s": s, "sdg": sdg,
    "t": t, "tdg": tdg, "sx": sx, "sxdg": sxdg,
    "rx": rx, "ry": ry, "rz": rz, "p": p, "u": u,
    "cx": cx, "cy": cy, "cz": cz, "ch": ch, "cp": cp,
    "crx": crx, "cry": cry, "crz": crz,
    "swap": swap, "iswap": iswap, "ccx": ccx, "cswap": cswap,
    # OpenQASM 2 aliases
    "u1": p, "u2": lambda phi, lam: u(math.pi / 2, phi, lam), "u3": u,
    "cu1": cp, "CX": cx,
}

_SELF_INVERSE = ["id", "x", "y", "z", "h", "cx", "cy", "cz", "ch",
                 "swap", "ccx", "cswap"]
_INVERSE_RULES = {name: (lambda ps, f=STANDARD_GATES[name]: f())
                  for name in _SELF_INVERSE}
_INVERSE_RULES.update({
    "s": lambda ps: sdg(), "sdg": lambda ps: s(),
    "t": lambda ps: tdg(), "tdg": lambda ps: t(),
    "sx": lambda ps: sxdg(), "sxdg": lambda ps: sx(),
    "rx": lambda ps: rx(-ps[0]), "ry": lambda ps: ry(-ps[0]),
    "rz": lambda ps: rz(-ps[0]), "p": lambda ps: p(-ps[0]),
    "cp": lambda ps: cp(-ps[0]), "crx": lambda ps: crx(-ps[0]),
    "cry": lambda ps: cry(-ps[0]), "crz": lambda ps: crz(-ps[0]),
    "u": lambda ps: u(-ps[0], -ps[2], -ps[1]),
})
