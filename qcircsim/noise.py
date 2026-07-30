"""Noise channels (Kraus operators) and noise models.

A :class:`Channel` is a completely positive trace-preserving map given by
Kraus operators.  A :class:`NoiseModel` attaches channels to gates: after
each matching gate, the channel is applied to the gate's qubits.

In density-matrix simulation channels are applied exactly
(ρ → Σᵢ KᵢρKᵢ†); in shot-based simulation they are applied stochastically
as quantum trajectories (one Kraus operator sampled per shot).
"""

from __future__ import annotations

import math

import numpy as np


class Channel:
    """A quantum channel defined by a list of Kraus operators.

    The operators must satisfy the trace-preservation condition
    Σᵢ Kᵢ†Kᵢ = I.
    """

    def __init__(self, kraus, name="channel"):
        kraus = [np.asarray(k, dtype=complex) for k in kraus]
        dim = kraus[0].shape[0]
        num_qubits = int(math.log2(dim))
        if any(k.shape != (dim, dim) for k in kraus) or 2**num_qubits != dim:
            raise ValueError("Kraus operators must be square, equal-sized, "
                             "with power-of-2 dimension")
        completeness = sum(k.conj().T @ k for k in kraus)
        if not np.allclose(completeness, np.eye(dim), atol=1e-8):
            raise ValueError(f"channel '{name}' is not trace-preserving "
                             "(Σ K†K ≠ I)")
        self.kraus = kraus
        self.name = name
        self.num_qubits = num_qubits

    def __repr__(self):
        return f"Channel({self.name}, {len(self.kraus)} Kraus ops, {self.num_qubits} qubit(s))"


# ---------------------------------------------------------------------------
# Standard single-qubit channels
# ---------------------------------------------------------------------------

_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)


def depolarizing(p):
    """Depolarizing channel: with probability ``p`` replace the state by the
    maximally mixed state (X, Y, Z each applied with probability p/4)."""
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    return Channel(
        [
            math.sqrt(1 - 3 * p / 4) * np.eye(2),
            math.sqrt(p / 4) * _X,
            math.sqrt(p / 4) * _Y,
            math.sqrt(p / 4) * _Z,
        ],
        name=f"depolarizing({p:g})",
    )


def bit_flip(p):
    """Bit-flip channel: apply X with probability ``p``."""
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    return Channel(
        [math.sqrt(1 - p) * np.eye(2), math.sqrt(p) * _X],
        name=f"bit_flip({p:g})",
    )


def phase_flip(p):
    """Phase-flip channel: apply Z with probability ``p``."""
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    return Channel(
        [math.sqrt(1 - p) * np.eye(2), math.sqrt(p) * _Z],
        name=f"phase_flip({p:g})",
    )


def amplitude_damping(gamma):
    """Amplitude damping (energy relaxation, T1): |1⟩ decays to |0⟩ with
    probability ``gamma``."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    return Channel(
        [
            np.array([[1, 0], [0, math.sqrt(1 - gamma)]]),
            np.array([[0, math.sqrt(gamma)], [0, 0]]),
        ],
        name=f"amplitude_damping({gamma:g})",
    )


def phase_damping(gamma):
    """Phase damping (pure dephasing, T2): coherences shrink by √(1−γ)."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    return Channel(
        [
            np.array([[1, 0], [0, math.sqrt(1 - gamma)]]),
            np.array([[0, 0], [0, math.sqrt(gamma)]]),
        ],
        name=f"phase_damping({gamma:g})",
    )


# ---------------------------------------------------------------------------
# Noise model
# ---------------------------------------------------------------------------

class NoiseModel:
    """Maps gates to noise channels applied after them.

    Examples
    --------
    >>> noise = NoiseModel()
    >>> noise.add(depolarizing(0.01))              # after every gate
    >>> noise.add(depolarizing(0.05), gates=["cx"])  # extra noise on CNOTs
    """

    def __init__(self):
        self._rules = []  # (channel, gate names or None, qubits or None)

    def add(self, channel, gates=None, qubits=None):
        """Attach ``channel`` after gates.

        Parameters
        ----------
        channel:
            The :class:`Channel` to apply.
        gates:
            Gate name or list of names to match; ``None`` matches every gate.
        qubits:
            Qubit index or list of indices to restrict to; ``None`` matches
            all qubits.  For single-qubit channels the channel is applied to
            each matching qubit the gate acts on; a k-qubit channel requires
            a k-qubit gate.
        """
        if isinstance(gates, str):
            gates = [gates]
        if isinstance(qubits, int):
            qubits = [qubits]
        self._rules.append((channel, gates, qubits))
        return self

    def channels_for(self, gate, qubits):
        """Yield ``(channel, targets)`` pairs to apply after ``gate`` on ``qubits``."""
        for channel, gate_names, restrict in self._rules:
            if gate_names is not None and gate.name not in gate_names:
                continue
            if channel.num_qubits == 1:
                for qubit in qubits:
                    if restrict is None or qubit in restrict:
                        yield channel, (qubit,)
            else:
                if channel.num_qubits != len(qubits):
                    raise ValueError(
                        f"{channel.num_qubits}-qubit channel "
                        f"'{channel.name}' cannot follow {len(qubits)}-qubit "
                        f"gate '{gate.name}'"
                    )
                if restrict is None or all(q in restrict for q in qubits):
                    yield channel, tuple(qubits)

    def __repr__(self):
        lines = []
        for channel, gate_names, restrict in self._rules:
            scope = "all gates" if gate_names is None else ", ".join(gate_names)
            where = "" if restrict is None else f" on qubits {list(restrict)}"
            lines.append(f"  {channel.name} after {scope}{where}")
        return "NoiseModel(\n" + "\n".join(lines) + "\n)" if lines else "NoiseModel()"
