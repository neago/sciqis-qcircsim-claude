"""The :class:`QuantumCircuit` class — the main user-facing object.

>>> from qcircsim import QuantumCircuit
>>> qc = QuantumCircuit(2)
>>> qc.h(0).cx(0, 1).measure_all()
>>> qc.run(shots=1000).counts        # doctest: +SKIP
{'00': 507, '11': 493}
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import gates as _g
from .gates import Gate


@dataclass(frozen=True)
class Instruction:
    """One operation in a circuit.

    ``op`` is a :class:`Gate`, or one of the strings ``'measure'``,
    ``'reset'``, ``'barrier'``.  ``condition`` is ``None`` or a
    ``(clbit, value)`` pair: the operation runs only if the classical bit
    holds that value.
    """

    op: object
    qubits: tuple
    clbits: tuple = ()
    condition: tuple | None = None


class QuantumCircuit:
    """A quantum circuit on ``num_qubits`` qubits.

    Classical bits are created automatically by :meth:`measure` /
    :meth:`measure_all`, or can be reserved up front with ``num_clbits``.
    All gate methods return ``self`` so calls can be chained.
    """

    def __init__(self, num_qubits, num_clbits=0):
        if num_qubits < 1:
            raise ValueError("a circuit needs at least one qubit")
        self.num_qubits = num_qubits
        self.num_clbits = num_clbits
        self.instructions = []

    # -- generic construction ------------------------------------------------

    def append(self, gate, qubits, condition=None):
        """Append a :class:`Gate` acting on the given qubit indices."""
        if isinstance(qubits, int):
            qubits = [qubits]
        qubits = tuple(qubits)
        if len(qubits) != gate.num_qubits:
            raise ValueError(
                f"gate '{gate.name}' acts on {gate.num_qubits} qubit(s), "
                f"got {len(qubits)}"
            )
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"duplicate qubits in {qubits}")
        self._check_qubits(qubits)
        self._check_condition(condition)
        self.instructions.append(Instruction(gate, qubits, condition=condition))
        return self

    def unitary(self, matrix, qubits, name="unitary", condition=None):
        """Apply a custom unitary matrix to the given qubits.

        >>> qc.unitary([[1, 0], [0, 1j]], [0], name="myS")   # doctest: +SKIP
        """
        if isinstance(qubits, int):
            qubits = [qubits]
        gate = Gate(name, len(qubits), matrix)
        return self.append(gate, qubits, condition=condition)

    def _check_qubits(self, qubits):
        for qubit in qubits:
            if not 0 <= qubit < self.num_qubits:
                raise ValueError(
                    f"qubit {qubit} out of range for {self.num_qubits}-qubit circuit"
                )

    def _check_condition(self, condition):
        if condition is not None:
            bit, value = condition
            if value not in (0, 1):
                raise ValueError("condition value must be 0 or 1")
            if bit >= self.num_clbits:
                self.num_clbits = bit + 1

    # -- standard gates --------------------------------------------------------
    # Single-qubit

    def id(self, qubit, condition=None):
        """Identity gate."""
        return self.append(_g.i(), qubit, condition)

    def x(self, qubit, condition=None):
        """Pauli-X (NOT)."""
        return self.append(_g.x(), qubit, condition)

    def y(self, qubit, condition=None):
        """Pauli-Y."""
        return self.append(_g.y(), qubit, condition)

    def z(self, qubit, condition=None):
        """Pauli-Z."""
        return self.append(_g.z(), qubit, condition)

    def h(self, qubit, condition=None):
        """Hadamard."""
        return self.append(_g.h(), qubit, condition)

    def s(self, qubit, condition=None):
        """S gate (phase π/2)."""
        return self.append(_g.s(), qubit, condition)

    def sdg(self, qubit, condition=None):
        """S† gate."""
        return self.append(_g.sdg(), qubit, condition)

    def t(self, qubit, condition=None):
        """T gate (phase π/4)."""
        return self.append(_g.t(), qubit, condition)

    def tdg(self, qubit, condition=None):
        """T† gate."""
        return self.append(_g.tdg(), qubit, condition)

    def sx(self, qubit, condition=None):
        """√X gate."""
        return self.append(_g.sx(), qubit, condition)

    def sxdg(self, qubit, condition=None):
        """√X† gate."""
        return self.append(_g.sxdg(), qubit, condition)

    def rx(self, theta, qubit, condition=None):
        """Rotation about X by ``theta``."""
        return self.append(_g.rx(theta), qubit, condition)

    def ry(self, theta, qubit, condition=None):
        """Rotation about Y by ``theta``."""
        return self.append(_g.ry(theta), qubit, condition)

    def rz(self, theta, qubit, condition=None):
        """Rotation about Z by ``theta``."""
        return self.append(_g.rz(theta), qubit, condition)

    def p(self, theta, qubit, condition=None):
        """Phase gate diag(1, e^{iθ})."""
        return self.append(_g.p(theta), qubit, condition)

    def u(self, theta, phi, lam, qubit, condition=None):
        """Generic single-qubit gate U(θ, φ, λ)."""
        return self.append(_g.u(theta, phi, lam), qubit, condition)

    # Two-qubit

    def cx(self, control, target, condition=None):
        """Controlled-X (CNOT)."""
        return self.append(_g.cx(), [control, target], condition)

    def cy(self, control, target, condition=None):
        """Controlled-Y."""
        return self.append(_g.cy(), [control, target], condition)

    def cz(self, control, target, condition=None):
        """Controlled-Z."""
        return self.append(_g.cz(), [control, target], condition)

    def ch(self, control, target, condition=None):
        """Controlled-Hadamard."""
        return self.append(_g.ch(), [control, target], condition)

    def cp(self, theta, control, target, condition=None):
        """Controlled phase gate."""
        return self.append(_g.cp(theta), [control, target], condition)

    def crx(self, theta, control, target, condition=None):
        """Controlled X rotation."""
        return self.append(_g.crx(theta), [control, target], condition)

    def cry(self, theta, control, target, condition=None):
        """Controlled Y rotation."""
        return self.append(_g.cry(theta), [control, target], condition)

    def crz(self, theta, control, target, condition=None):
        """Controlled Z rotation."""
        return self.append(_g.crz(theta), [control, target], condition)

    def swap(self, qubit1, qubit2, condition=None):
        """SWAP gate."""
        return self.append(_g.swap(), [qubit1, qubit2], condition)

    def iswap(self, qubit1, qubit2, condition=None):
        """iSWAP gate."""
        return self.append(_g.iswap(), [qubit1, qubit2], condition)

    # Three-qubit

    def ccx(self, control1, control2, target, condition=None):
        """Toffoli (doubly controlled X)."""
        return self.append(_g.ccx(), [control1, control2, target], condition)

    def cswap(self, control, target1, target2, condition=None):
        """Fredkin (controlled SWAP)."""
        return self.append(_g.cswap(), [control, target1, target2], condition)

    # -- non-unitary operations ------------------------------------------------

    def measure(self, qubit, clbit=None):
        """Measure ``qubit`` in the computational basis into ``clbit``.

        If ``clbit`` is omitted it defaults to the qubit index.  Classical
        bits are allocated automatically.  Measurements may appear anywhere
        in the circuit (mid-circuit measurement is fully supported).
        """
        self._check_qubits([qubit])
        if clbit is None:
            clbit = qubit
        if clbit >= self.num_clbits:
            self.num_clbits = clbit + 1
        self.instructions.append(Instruction("measure", (qubit,), (clbit,)))
        return self

    def measure_all(self):
        """Measure every qubit ``i`` into classical bit ``i``."""
        for qubit in range(self.num_qubits):
            self.measure(qubit)
        return self

    def reset(self, qubit):
        """Reset ``qubit`` to |0⟩ (measure and flip if needed)."""
        self._check_qubits([qubit])
        self.instructions.append(Instruction("reset", (qubit,)))
        return self

    def barrier(self, *qubits):
        """Visual separator in circuit drawings (no effect on simulation)."""
        qubits = qubits or tuple(range(self.num_qubits))
        self._check_qubits(qubits)
        self.instructions.append(Instruction("barrier", tuple(qubits)))
        return self

    # -- circuit manipulation ----------------------------------------------------

    def compose(self, other, qubits=None, clbits=None):
        """Append another circuit's instructions to this one.

        ``qubits``/``clbits`` optionally map the other circuit's indices onto
        this circuit's (``qubits[i]`` is where the other's qubit ``i`` goes).
        """
        if qubits is None:
            qubits = list(range(other.num_qubits))
        if clbits is None:
            clbits = list(range(other.num_clbits))
        if len(qubits) != other.num_qubits or len(clbits) != other.num_clbits:
            raise ValueError("qubit/clbit mapping must cover the composed circuit")
        for inst in other.instructions:
            mapped_q = tuple(qubits[q] for q in inst.qubits)
            mapped_c = tuple(clbits[c] for c in inst.clbits)
            condition = inst.condition
            if condition is not None:
                condition = (clbits[condition[0]], condition[1])
            self._check_qubits(mapped_q)
            self._check_condition(condition)
            for clbit in mapped_c:
                if clbit >= self.num_clbits:
                    self.num_clbits = clbit + 1
            self.instructions.append(
                Instruction(inst.op, mapped_q, mapped_c, condition)
            )
        return self

    def inverse(self):
        """Return the inverse circuit (gates reversed and inverted).

        Only defined for unitary circuits (no measurements or resets).
        """
        inverted = QuantumCircuit(self.num_qubits)
        for inst in reversed(self.instructions):
            if inst.op == "barrier":
                inverted.instructions.append(inst)
            elif isinstance(inst.op, Gate):
                if inst.condition is not None:
                    raise ValueError("cannot invert a conditioned circuit")
                inverted.append(inst.op.inverse(), list(inst.qubits))
            else:
                raise ValueError(f"cannot invert a circuit containing '{inst.op}'")
        return inverted

    def to_gate(self, name="composite"):
        """Pack this (unitary) circuit into a single reusable :class:`Gate`."""
        gate = Gate(name, self.num_qubits, self.to_matrix(), check=False)
        gate.definition = self.copy()
        return gate

    def to_matrix(self):
        """Return the ``2**n × 2**n`` unitary implemented by this circuit.

        Only defined for unitary circuits (no measurements or resets).
        """
        from .simulate import _apply_matrix
        n = self.num_qubits
        # evolve all basis states at once: axes 0..n-1 are the state,
        # the final axis indexes the input basis state (columns of U)
        unitary = np.eye(2**n, dtype=complex).reshape((2,) * n + (2**n,))
        for inst in self.instructions:
            if inst.op == "barrier":
                continue
            if not isinstance(inst.op, Gate) or inst.condition is not None:
                raise ValueError("to_matrix() requires a purely unitary circuit")
            unitary = _apply_matrix(unitary, inst.op.matrix, list(inst.qubits))
        return unitary.reshape(2**n, 2**n)

    def copy(self):
        """Return a copy of this circuit."""
        duplicate = QuantumCircuit(self.num_qubits, self.num_clbits)
        duplicate.instructions = list(self.instructions)
        return duplicate

    # -- properties ------------------------------------------------------------

    def depth(self):
        """Circuit depth: the number of layers of parallel operations."""
        levels = [0] * (self.num_qubits + self.num_clbits)
        for inst in self.instructions:
            if inst.op == "barrier":
                continue
            wires = list(inst.qubits) + [self.num_qubits + c for c in inst.clbits]
            if inst.condition is not None:
                wires.append(self.num_qubits + inst.condition[0])
            level = max(levels[w] for w in wires) + 1
            for w in wires:
                levels[w] = level
        return max(levels, default=0)

    def count_ops(self):
        """Return ``{operation name: count}`` (barriers excluded)."""
        counts = {}
        for inst in self.instructions:
            if inst.op == "barrier":
                continue
            name = inst.op.name if isinstance(inst.op, Gate) else inst.op
            counts[name] = counts.get(name, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    def __len__(self):
        return len(self.instructions)

    # -- simulation --------------------------------------------------------------

    def statevector(self, seed=None, initial_state=None):
        """Simulate and return the final :class:`~qcircsim.simulate.Statevector`.

        Measurements collapse the state randomly (Born rule); pass ``seed``
        for reproducibility.  Deterministic for circuits without measurements.
        """
        from .simulate import simulate_statevector
        return simulate_statevector(self, seed=seed, initial_state=initial_state)

    def run(self, shots=1024, seed=None, noise=None, initial_state=None):
        """Execute the circuit ``shots`` times and return a
        :class:`~qcircsim.simulate.Result` with measurement counts."""
        from .simulate import run
        return run(self, shots=shots, seed=seed, noise=noise,
                   initial_state=initial_state)

    def density_matrix(self, noise=None, initial_state=None):
        """Simulate exactly (including noise and measurement branching) and
        return the final :class:`~qcircsim.simulate.DensityMatrix`."""
        from .simulate import simulate_density_matrix
        return simulate_density_matrix(self, noise=noise,
                                       initial_state=initial_state)

    def probabilities(self, noise=None):
        """Return the exact ``{bitstring: probability}`` distribution of the
        final state over all qubits (deterministic, ensemble-averaged over
        any mid-circuit measurement outcomes)."""
        has_nonunitary = any(
            inst.op in ("measure", "reset") for inst in self.instructions
        )
        if noise is None and not has_nonunitary:
            return self.statevector().probabilities_dict()
        return self.density_matrix(noise=noise).probabilities_dict()

    def expectation(self, operator, noise=None):
        """Expectation value of ``operator`` (Pauli string like ``"ZZ"``, a
        matrix, or a list of ``(coeff, pauli)`` terms) in the final state."""
        from .quantum_info import expectation
        has_nonunitary = any(
            inst.op in ("measure", "reset") for inst in self.instructions
        )
        if noise is None and not has_nonunitary:
            return expectation(self.statevector(), operator)
        return expectation(self.density_matrix(noise=noise), operator)

    # -- interchange & display -----------------------------------------------------

    def to_qasm(self):
        """Export as an OpenQASM 2.0 program string."""
        from .qasm import to_qasm
        return to_qasm(self)

    @classmethod
    def from_qasm(cls, program):
        """Build a circuit from an OpenQASM 2.0 program string."""
        from .qasm import from_qasm
        return from_qasm(program)

    def draw(self):
        """Return a unicode text drawing of the circuit."""
        from .visualization import draw
        return draw(self)

    def __str__(self):
        return self.draw()

    def __repr__(self):
        return (
            f"QuantumCircuit({self.num_qubits} qubits, {self.num_clbits} clbits, "
            f"{len(self.instructions)} instructions)"
        )
