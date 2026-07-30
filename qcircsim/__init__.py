"""qcircsim — a small, readable quantum circuit simulator built on NumPy.

>>> from qcircsim import QuantumCircuit
>>> qc = QuantumCircuit(2)
>>> qc.h(0).cx(0, 1).measure_all()
>>> qc.run(shots=1000).counts        # doctest: +SKIP
{'00': 493, '11': 507}
"""

from . import gates
from .circuit import Instruction, QuantumCircuit
from .gates import Gate
from .noise import (
    Channel,
    NoiseModel,
    amplitude_damping,
    bit_flip,
    depolarizing,
    phase_damping,
    phase_flip,
)
from .quantum_info import (
    entanglement_entropy,
    expectation,
    partial_trace,
    pauli_operator,
    purity,
    random_statevector,
    state_fidelity,
)
from .simulate import DensityMatrix, Result, Statevector
from .visualization import plot_histogram

__version__ = "0.1.0"

__all__ = [
    "QuantumCircuit", "Gate", "Instruction", "gates",
    "Statevector", "DensityMatrix", "Result",
    "Channel", "NoiseModel", "depolarizing", "bit_flip", "phase_flip",
    "amplitude_damping", "phase_damping",
    "state_fidelity", "expectation", "partial_trace", "pauli_operator",
    "entanglement_entropy", "purity", "random_statevector",
    "plot_histogram",
]
