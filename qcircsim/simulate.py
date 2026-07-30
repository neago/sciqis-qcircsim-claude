"""Simulation engines and result containers.

Three ways to simulate a :class:`~qcircsim.circuit.QuantumCircuit`:

* :func:`simulate_statevector` — evolve the pure state exactly; measurements
  collapse the state randomly (Born rule, seedable).
* :func:`run` — sample measurement outcomes over many shots.
* :func:`simulate_density_matrix` — evolve the density matrix exactly,
  including measurement branching and (optionally) noise.

Bitstring convention: qubit 0 / classical bit 0 is the **leftmost** character,
so ``'10'`` means qubit 0 measured 1 and qubit 1 measured 0.
"""

from __future__ import annotations

import numpy as np

from .gates import Gate

_ATOL = 1e-12


# ---------------------------------------------------------------------------
# Tensor primitives
# ---------------------------------------------------------------------------

def _as_tensor(state, num_qubits, copies=1):
    """Reshape a flat state (or matrix) into a rank-``copies*n`` tensor."""
    return np.asarray(state, dtype=complex).reshape((2,) * (copies * num_qubits))


def _apply_matrix(tensor, matrix, targets):
    """Apply ``matrix`` to the given tensor axes (in-place semantics: returns new array)."""
    k = len(targets)
    op = np.asarray(matrix).reshape((2,) * (2 * k))
    tensor = np.tensordot(op, tensor, axes=(range(k, 2 * k), targets))
    return np.moveaxis(tensor, range(k), targets)


def _apply_gate_dm(rho, matrix, targets, num_qubits):
    """ρ → M ρ M† with M acting on ``targets`` (row axes 0..n-1, column axes n..2n-1)."""
    rho = _apply_matrix(rho, matrix, targets)
    return _apply_matrix(rho, np.conj(matrix), [num_qubits + t for t in targets])


def _prob_one(psi, qubit):
    """Probability that ``qubit`` is 1 in statevector tensor ``psi``."""
    return float(np.sum(np.abs(np.take(psi, 1, axis=qubit)) ** 2))


def _project(psi, qubit, outcome):
    """Project ``psi`` onto ``qubit == outcome`` and renormalise."""
    psi = psi.copy()
    idx = [slice(None)] * psi.ndim
    idx[qubit] = 1 - outcome
    psi[tuple(idx)] = 0
    norm = np.linalg.norm(psi)
    if norm < _ATOL:
        raise RuntimeError("projection onto zero-probability outcome")
    return psi / norm


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

class Statevector:
    """A pure quantum state of ``num_qubits`` qubits.

    ``data`` is the flat complex amplitude vector of length ``2**num_qubits``,
    indexed so that qubit 0 is the most significant bit.
    """

    def __init__(self, data, num_qubits=None):
        data = np.asarray(data, dtype=complex).ravel()
        n = int(np.log2(data.size)) if num_qubits is None else num_qubits
        if data.size != 2**n:
            raise ValueError("statevector length must be a power of 2")
        if not np.isclose(np.linalg.norm(data), 1.0, atol=1e-8):
            raise ValueError("statevector is not normalised")
        self.data = data
        self.num_qubits = n

    @classmethod
    def from_label(cls, label):
        """Create a computational basis state, e.g. ``Statevector.from_label('010')``."""
        n = len(label)
        data = np.zeros(2**n, dtype=complex)
        data[int(label, 2)] = 1
        return cls(data, n)

    def probabilities(self):
        """Return the length-``2**n`` array of basis-state probabilities."""
        return np.abs(self.data) ** 2

    def probabilities_dict(self, threshold=1e-12):
        """Return ``{bitstring: probability}`` for all non-negligible outcomes."""
        probs = self.probabilities()
        return {
            format(idx, f"0{self.num_qubits}b"): float(prob)
            for idx, prob in enumerate(probs)
            if prob > threshold
        }

    def sample(self, shots=1024, seed=None):
        """Sample ``shots`` measurement outcomes of all qubits; returns ``{bitstring: count}``."""
        rng = np.random.default_rng(seed)
        outcomes = rng.choice(self.data.size, size=shots, p=self.probabilities())
        counts = {}
        for idx in outcomes:
            key = format(idx, f"0{self.num_qubits}b")
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    def expectation(self, operator):
        """Expectation value ⟨ψ|O|ψ⟩; see :func:`qcircsim.quantum_info.expectation`."""
        from .quantum_info import expectation
        return expectation(self, operator)

    def to_density_matrix(self):
        """Return the pure density matrix |ψ⟩⟨ψ|."""
        return DensityMatrix(np.outer(self.data, self.data.conj()), self.num_qubits)

    def equiv(self, other, atol=1e-8):
        """True if the states are equal up to a global phase."""
        other = other.data if isinstance(other, Statevector) else np.asarray(other).ravel()
        inner = np.vdot(self.data, other)
        return np.isclose(abs(inner), 1.0, atol=atol)

    def __getitem__(self, key):
        if isinstance(key, str):
            key = int(key, 2)
        return self.data[key]

    def __len__(self):
        return self.data.size

    def __array__(self, dtype=None, copy=None):
        return np.array(self.data, dtype=dtype)

    def __repr__(self):
        terms = []
        for idx, amp in enumerate(self.data):
            if abs(amp) > 1e-8:
                label = format(idx, f"0{self.num_qubits}b")
                terms.append(f"({amp:.4g})|{label}⟩")
            if len(terms) == 8:
                terms.append("...")
                break
        return "Statevector: " + " + ".join(terms)


class DensityMatrix:
    """A (possibly mixed) quantum state as a ``2**n × 2**n`` density matrix."""

    def __init__(self, data, num_qubits=None):
        data = np.asarray(data, dtype=complex)
        n = int(np.log2(data.shape[0])) if num_qubits is None else num_qubits
        if data.shape != (2**n, 2**n):
            raise ValueError("density matrix must be square with power-of-2 dimension")
        if not np.isclose(np.trace(data).real, 1.0, atol=1e-8):
            raise ValueError("density matrix must have trace 1")
        self.data = data
        self.num_qubits = n

    def probabilities(self):
        """Return the diagonal (basis-state probabilities) as a real array."""
        return np.real(np.diag(self.data))

    def probabilities_dict(self, threshold=1e-12):
        """Return ``{bitstring: probability}`` for all non-negligible outcomes."""
        probs = self.probabilities()
        return {
            format(idx, f"0{self.num_qubits}b"): float(prob)
            for idx, prob in enumerate(probs)
            if prob > threshold
        }

    def sample(self, shots=1024, seed=None):
        """Sample ``shots`` measurement outcomes of all qubits; returns ``{bitstring: count}``."""
        rng = np.random.default_rng(seed)
        probs = np.clip(self.probabilities(), 0, None)
        probs /= probs.sum()
        outcomes = rng.choice(probs.size, size=shots, p=probs)
        counts = {}
        for idx in outcomes:
            key = format(idx, f"0{self.num_qubits}b")
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    def expectation(self, operator):
        """Expectation value Tr(ρO); see :func:`qcircsim.quantum_info.expectation`."""
        from .quantum_info import expectation
        return expectation(self, operator)

    def purity(self):
        """Return Tr(ρ²) — 1 for pure states, 1/2ⁿ for the maximally mixed state."""
        return float(np.real(np.trace(self.data @ self.data)))

    def __array__(self, dtype=None, copy=None):
        return np.array(self.data, dtype=dtype)

    def __repr__(self):
        return (
            f"DensityMatrix({self.num_qubits} qubit(s), "
            f"purity={self.purity():.4g})"
        )


class Result:
    """Outcome of :meth:`QuantumCircuit.run`.

    Attributes
    ----------
    counts:
        ``{bitstring: count}`` over the classical bits (bit 0 leftmost).
    memory:
        Per-shot list of bitstrings, in shot order.
    shots:
        Total number of shots.
    """

    def __init__(self, memory, num_clbits):
        self.memory = memory
        self.shots = len(memory)
        self.num_clbits = num_clbits
        counts = {}
        for key in memory:
            counts[key] = counts.get(key, 0) + 1
        self.counts = dict(sorted(counts.items()))

    def probabilities(self):
        """Return ``{bitstring: relative frequency}``."""
        return {key: count / self.shots for key, count in self.counts.items()}

    def most_frequent(self):
        """Return the most frequently observed bitstring."""
        return max(self.counts, key=self.counts.get)

    def __repr__(self):
        return f"Result({self.shots} shots): {self.counts}"


# ---------------------------------------------------------------------------
# Statevector engine
# ---------------------------------------------------------------------------

def _initial_tensor(circuit, initial_state):
    n = circuit.num_qubits
    if initial_state is None:
        psi = np.zeros((2,) * n, dtype=complex)
        psi[(0,) * n] = 1
        return psi
    if isinstance(initial_state, Statevector):
        initial_state = initial_state.data
    psi = np.asarray(initial_state, dtype=complex).ravel()
    if psi.size != 2**n:
        raise ValueError(f"initial state must have length {2**n}")
    return (psi / np.linalg.norm(psi)).reshape((2,) * n)


def _sample_kraus(psi, kraus_ops, targets, rng):
    """Apply one randomly chosen Kraus operator (quantum trajectory step)."""
    r = rng.random()
    cumulative = 0.0
    for kraus in kraus_ops:
        candidate = _apply_matrix(psi, kraus, targets)
        prob = float(np.sum(np.abs(candidate) ** 2))
        cumulative += prob
        if r < cumulative or kraus is kraus_ops[-1]:
            return candidate / np.sqrt(max(prob, _ATOL))
    return psi


def _noise_ops(noise, gate, qubits):
    """Yield (kraus_list, targets) for the noise following a gate application."""
    if noise is None:
        return
    for channel, targets in noise.channels_for(gate, qubits):
        yield channel.kraus, list(targets)


def _evolve(psi, circuit, rng, noise=None, creg=None):
    """Run all instructions on tensor ``psi``; mutates ``creg`` (a list) if given."""
    if creg is None:
        creg = [0] * circuit.num_clbits
    for inst in circuit.instructions:
        if inst.op == "barrier":
            continue
        if inst.condition is not None:
            bit, value = inst.condition
            if creg[bit] != value:
                continue
        if isinstance(inst.op, Gate):
            psi = _apply_matrix(psi, inst.op.matrix, list(inst.qubits))
            for kraus, targets in _noise_ops(noise, inst.op, inst.qubits):
                psi = _sample_kraus(psi, kraus, targets, rng)
        elif inst.op == "measure":
            qubit, clbit = inst.qubits[0], inst.clbits[0]
            outcome = int(rng.random() < _prob_one(psi, qubit))
            psi = _project(psi, qubit, outcome)
            creg[clbit] = outcome
        elif inst.op == "reset":
            qubit = inst.qubits[0]
            outcome = int(rng.random() < _prob_one(psi, qubit))
            psi = _project(psi, qubit, outcome)
            if outcome:
                psi = np.flip(psi, axis=qubit)  # apply X to return to |0⟩
        else:
            raise ValueError(f"unknown instruction: {inst.op!r}")
    return psi, creg


def simulate_statevector(circuit, seed=None, initial_state=None):
    """Simulate ``circuit`` and return the final :class:`Statevector`.

    Measurements and resets collapse the state according to the Born rule,
    using the random generator seeded by ``seed``.
    """
    rng = np.random.default_rng(seed)
    psi = _initial_tensor(circuit, initial_state)
    psi, _ = _evolve(psi, circuit, rng)
    return Statevector(psi.ravel(), circuit.num_qubits)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def _is_terminal_measurement_circuit(circuit):
    """True if all measurements come last, with distinct clbits, and there are
    no resets or conditionals — the case where one statevector pass suffices."""
    seen_measure = False
    clbits = []
    for inst in circuit.instructions:
        if inst.op == "reset" or inst.condition is not None:
            return False
        if inst.op == "measure":
            seen_measure = True
            clbits.extend(inst.clbits)
        elif inst.op != "barrier" and seen_measure:
            return False
    return len(clbits) == len(set(clbits))


def run(circuit, shots=1024, seed=None, noise=None, initial_state=None):
    """Sample the circuit's classical register over ``shots`` shots.

    Uses a single statevector pass plus multinomial sampling when all
    measurements are terminal and there is no noise; otherwise simulates
    per-shot quantum trajectories.
    """
    if circuit.num_clbits == 0:
        raise ValueError("circuit has no measurements — nothing to sample")
    rng = np.random.default_rng(seed)
    n, m = circuit.num_qubits, circuit.num_clbits

    if noise is None and _is_terminal_measurement_circuit(circuit):
        psi = _initial_tensor(circuit, initial_state)
        pairs = []  # (qubit, clbit) in program order
        for inst in circuit.instructions:
            if isinstance(inst.op, Gate):
                psi = _apply_matrix(psi, inst.op.matrix, list(inst.qubits))
            elif inst.op == "measure":
                pairs.append((inst.qubits[0], inst.clbits[0]))
        measured = sorted({q for q, _ in pairs})
        probs = np.abs(psi) ** 2
        unmeasured = tuple(q for q in range(n) if q not in measured)
        marginal = probs.sum(axis=unmeasured).ravel() if unmeasured else probs.ravel()
        marginal = np.clip(marginal, 0, None)
        marginal /= marginal.sum()
        outcomes = rng.choice(marginal.size, size=shots, p=marginal)
        memory = []
        k = len(measured)
        position = {q: i for i, q in enumerate(measured)}
        for idx in outcomes:
            bits = format(idx, f"0{k}b")
            creg = ["0"] * m
            for qubit, clbit in pairs:
                creg[clbit] = bits[position[qubit]]
            memory.append("".join(creg))
        return Result(memory, m)

    memory = []
    for _ in range(shots):
        psi = _initial_tensor(circuit, initial_state)
        _, creg = _evolve(psi, circuit, rng, noise=noise)
        memory.append("".join(str(b) for b in creg))
    return Result(memory, m)


# ---------------------------------------------------------------------------
# Density-matrix engine
# ---------------------------------------------------------------------------

def _dm_project(rho, qubit, outcome, num_qubits):
    """Return P ρ P (unnormalised) for the projector onto ``qubit == outcome``."""
    rho = rho.copy()
    for axis in (qubit, num_qubits + qubit):
        idx = [slice(None)] * rho.ndim
        idx[axis] = 1 - outcome
        rho[tuple(idx)] = 0
    return rho


def _dm_reset(rho, qubit, num_qubits):
    """Reset ``qubit`` to |0⟩: ρ → P₀ρP₀ + X P₁ρP₁ X."""
    zero = _dm_project(rho, qubit, 0, num_qubits)
    one = _dm_project(rho, qubit, 1, num_qubits)
    one = np.flip(np.flip(one, axis=qubit), axis=num_qubits + qubit)
    return zero + one


def simulate_density_matrix(circuit, noise=None, initial_state=None):
    """Simulate ``circuit`` exactly and return the final :class:`DensityMatrix`.

    Mid-circuit measurements split the evolution into classical branches
    (so later conditional gates are handled exactly); the returned state is
    the ensemble average over all branches.  Noise channels are applied
    deterministically via their Kraus operators.
    """
    n = circuit.num_qubits
    psi0 = _initial_tensor(circuit, initial_state).ravel()
    rho0 = np.outer(psi0, psi0.conj()).reshape((2,) * (2 * n))
    # branches: {classical register tuple: unnormalised rho with trace = branch prob}
    branches = {(0,) * circuit.num_clbits: rho0}

    for inst in circuit.instructions:
        if inst.op == "barrier":
            continue
        new_branches = {}
        for creg, rho in branches.items():
            if inst.condition is not None:
                bit, value = inst.condition
                if creg[bit] != value:
                    new_branches[creg] = new_branches.get(creg, 0) + rho
                    continue
            if isinstance(inst.op, Gate):
                rho = _apply_gate_dm(rho, inst.op.matrix, list(inst.qubits), n)
                for kraus, targets in _noise_ops(noise, inst.op, inst.qubits):
                    rho = sum(
                        _apply_gate_dm(rho, kraus_op, targets, n)
                        for kraus_op in kraus
                    )
                new_branches[creg] = new_branches.get(creg, 0) + rho
            elif inst.op == "measure":
                qubit, clbit = inst.qubits[0], inst.clbits[0]
                for outcome in (0, 1):
                    projected = _dm_project(rho, qubit, outcome, n)
                    prob = np.trace(projected.reshape(2**n, 2**n)).real
                    if prob < _ATOL:
                        continue
                    new_creg = list(creg)
                    new_creg[clbit] = outcome
                    key = tuple(new_creg)
                    new_branches[key] = new_branches.get(key, 0) + projected
            elif inst.op == "reset":
                rho = _dm_reset(rho, inst.qubits[0], n)
                new_branches[creg] = new_branches.get(creg, 0) + rho
            else:
                raise ValueError(f"unknown instruction: {inst.op!r}")
        branches = new_branches

    total = sum(branches.values())
    return DensityMatrix(total.reshape(2**n, 2**n), n)
