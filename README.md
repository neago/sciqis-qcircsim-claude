# qcircsim

[![CI](https://github.com/neago/sciqis-qcircsim-claude/actions/workflows/ci.yml/badge.svg)](https://github.com/neago/sciqis-qcircsim-claude/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A small, fast, NumPy-only quantum circuit simulator with a clean API.

- **Statevector simulation** — exact amplitudes, gates applied as tensor
  contractions (never as 2ⁿ×2ⁿ matrices)
- **Sampling** — measurement shots with seeded, reproducible statistics
- **Density-matrix simulation** — exact mixed-state evolution with noise
- **Noise channels** — depolarizing, amplitude/phase damping, bit/phase flip
- **Mid-circuit measurement** — with reset and classical feedforward
- **Custom gates** — from any unitary matrix, subcircuits, or `.control()`
- **Visualization** — Unicode circuit diagrams, measurement histograms
- **OpenQASM 2.0** — import and export
- **Quantum-info utilities** — fidelity, expectation values, partial trace,
  entanglement entropy

The only dependency is NumPy. Ten-qubit, hundred-gate circuits simulate in
milliseconds.

## Installation

```bash
pip install git+https://github.com/neago/sciqis-qcircsim-claude.git
```

or, for development:

```bash
git clone https://github.com/neago/sciqis-qcircsim-claude.git
cd sciqis-qcircsim-claude
pip install -e ".[dev]"
pytest
```

## Quickstart

```python
from qcircsim import QuantumCircuit

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
qc.measure_all()

print(qc)
```

```text
q0: ─[H]──●──[M]──────
          │   ║
q1: ──────⊕───╫───[M]─
              ║    ║
c0: ══════════╩════╬══
                   ║
c1: ═══════════════╩══
```

```python
result = qc.run(shots=1000, seed=7)
print(result.counts)          # {'00': 502, '11': 498}
```

Every simulation mode is a method on the circuit:

```python
qc = QuantumCircuit(2)
qc.h(0).cx(0, 1)              # gate calls chain

qc.statevector()              # Statevector: (0.7071+0j)|00⟩ + (0.7071+0j)|11⟩
qc.probabilities()            # {'00': 0.5, '11': 0.5}
qc.expectation("ZZ")          # 1.0
qc.density_matrix()           # exact 4×4 density matrix
qc.measure_all().run(shots=1000)   # sampled counts
```

## Teleportation in ten lines

Mid-circuit measurement and classical feedforward:

```python
from qcircsim import QuantumCircuit, partial_trace, state_fidelity

qc = QuantumCircuit(3)
qc.ry(1.2, 0)                  # the state to teleport
qc.h(1).cx(1, 2)               # Bell pair shared between qubits 1 and 2
qc.cx(0, 1).h(0)               # Bell measurement on qubits 0 and 1
qc.measure(0, 0).measure(1, 1)
qc.x(2, condition=(1, 1))      # apply X if clbit 1 reads 1
qc.z(2, condition=(0, 1))      # apply Z if clbit 0 reads 1

received = partial_trace(qc.statevector(seed=1), keep=[2])
target = QuantumCircuit(1).ry(1.2, 0).statevector()
print(state_fidelity(received, target))   # 1.0
```

## Noise

```python
from qcircsim import QuantumCircuit, NoiseModel, depolarizing, state_fidelity

noise = NoiseModel().add(depolarizing(0.02))   # after every gate

bell = QuantumCircuit(2).h(0).cx(0, 1)
rho = bell.density_matrix(noise=noise)         # exact noisy state
print(state_fidelity(bell.statevector(), rho)) # 0.9607
print(rho.purity())                            # 0.9235
```

Sampling with `qc.run(shots=..., noise=noise)` uses Monte Carlo trajectories
and converges to the same distribution.

## QASM

```python
qasm = qc.to_qasm()                      # OpenQASM 2.0, qelib1 gate names
qc2 = QuantumCircuit.from_qasm(qasm)     # and back
```

## Documentation

- **[User guide](docs/guide.md)** — circuits, gates, measurement, simulation
  modes, noise models, visualization, QASM
- **[API reference](docs/api.md)** — every public class and function
- **[Examples](docs/examples.md)** — Bell/GHZ states, teleportation, noisy
  fidelity decay, Hamiltonian expectation values

## Conventions

- Qubit 0 is the **leftmost** character of a bitstring and the most
  significant bit of a state index: `qc.x(0)` on two qubits gives `"10"`.
- In multi-qubit gates the first qubit argument is the most significant bit
  of the gate's matrix; control qubits come first (`qc.cx(control, target)`).

## License

MIT — see [LICENSE](LICENSE).
