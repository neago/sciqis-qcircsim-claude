# User guide

Everything in `qcircsim` hangs off one class: build a
[`QuantumCircuit`](api.md#quantumcircuit), then ask it for a statevector,
sampled counts, or a density matrix.

- [Circuits and gates](#circuits-and-gates)
- [Custom gates](#custom-gates)
- [Measurement](#measurement)
- [Simulation modes](#simulation-modes)
- [Noise models](#noise-models)
- [Quantum-information utilities](#quantum-information-utilities)
- [Visualization](#visualization)
- [OpenQASM](#openqasm)
- [Conventions](#conventions)

## Circuits and gates

```python
from qcircsim import QuantumCircuit

qc = QuantumCircuit(3)        # 3 qubits, classical bits allocated on demand
qc.h(0)
qc.cx(0, 1)
qc.rz(0.5, 2)                 # parametrized gates: angle(s) first, qubit last
```

Gate methods return the circuit, so calls chain:

```python
qc = QuantumCircuit(2).h(0).cx(0, 1)
```

Available gates:

| Kind | Methods |
| --- | --- |
| Single-qubit | `id, x, y, z, h, s, sdg, t, tdg, sx, sxdg` |
| Rotations | `rx(θ,q), ry(θ,q), rz(θ,q), p(θ,q), u(θ,φ,λ,q)` |
| Two-qubit | `cx, cy, cz, ch, swap, iswap` |
| Controlled rotations | `cp(θ,c,t), crx(θ,c,t), cry(θ,c,t), crz(θ,c,t)` |
| Three-qubit | `ccx` (Toffoli), `cswap` (Fredkin) |

For controlled gates, control qubits come first: `qc.cx(control, target)`.

Circuit manipulation:

```python
qc.compose(other, qubits=[2, 0])   # append another circuit, remapping qubits
qc.inverse()                       # the adjoint circuit (unitary circuits only)
qc.copy()                          # independent deep copy
qc.depth()                         # number of parallel layers
qc.count_ops()                     # {'h': 3, 'cx': 2, ...}
qc.to_matrix()                     # the full 2^n × 2^n unitary
qc.barrier()                       # visual separator (no effect on simulation)
```

## Custom gates

Three ways to go beyond the standard library:

**From a matrix** — any unitary works:

```python
import numpy as np
qc.unitary(np.array([[0, 1], [1, 0]]), 0, name="mynot")
```

**From a subcircuit** — build once, reuse anywhere:

```python
bell = QuantumCircuit(2).h(0).cx(0, 1)
gate = bell.to_gate("bell")

qc = QuantumCircuit(4)
qc.append(gate, [1, 3])       # bell pair on qubits 1 and 3
```

**Controlled versions** — of any gate, including composites:

```python
from qcircsim import gates

qc.append(gates.ry(0.3).control(), [0, 1])       # controlled-RY
qc.append(bell.to_gate("bell").control(), [0, 1, 2])
```

Gates built with `to_gate` keep their definition, so they can still be
exported to QASM; raw-matrix gates simulate fine but have no QASM form.

## Measurement

```python
qc.measure(0)          # measure qubit 0 into clbit 0 (clbit defaults to qubit)
qc.measure(0, 3)       # ... into clbit 3 (classical bits allocated as needed)
qc.measure_all()       # measure every qubit into its own clbit
qc.reset(0)            # measure qubit 0 and force it back to |0⟩
```

Measurements can appear **anywhere** in the circuit, and later gates can be
conditioned on the outcome:

```python
qc.measure(0, 0)
qc.x(1, condition=(0, 1))    # apply X to qubit 1 if clbit 0 read 1
qc.h(2, condition=(0, 0))    # apply H to qubit 2 if clbit 0 read 0
```

`condition=(clbit, value)` works on every gate method and on `append`. This
is enough to express teleportation, entanglement swapping, and repeat-until-
success circuits — see [examples](examples.md#quantum-teleportation).

## Simulation modes

**Statevector** — the exact quantum state. Measurements collapse the state
randomly (seed for reproducibility):

```python
state = qc.statevector(seed=42)
state.probabilities_dict()     # {'00': 0.5, '11': 0.5}
state["11"]                    # amplitude of |11⟩
state.expectation("ZZ")
state.sample(shots=1000)
```

**Sampling** — repeated shots, like real hardware:

```python
result = qc.run(shots=1000, seed=7)
result.counts            # {'00': 502, '11': 498}
result.memory            # per-shot bitstrings ['11', '00', ...]
result.probabilities()   # counts normalized to frequencies
result.most_frequent()   # '00'
```

When all measurements are terminal, `run` samples from a single statevector
pass. Circuits with mid-circuit measurement, reset, conditioning, or noise
are simulated shot-by-shot automatically.

**Exact probabilities** — the ensemble average over all measurement
outcomes, with no sampling noise:

```python
qc.probabilities()             # {'00': 0.5, '11': 0.5}, exact
```

**Density matrix** — exact mixed-state evolution:

```python
rho = qc.density_matrix()
rho.probabilities_dict()
rho.purity()                   # 1.0 for pure states
rho.expectation("XX")
```

All modes accept `initial_state=` to start from something other than
|0...0⟩.

## Noise models

A [`Channel`](api.md#channel) is a set of Kraus operators; a
[`NoiseModel`](api.md#noisemodel) attaches channels to gates:

```python
from qcircsim import NoiseModel, depolarizing, amplitude_damping

noise = (
    NoiseModel()
    .add(depolarizing(0.001))                        # after every gate
    .add(depolarizing(0.01), gates=["cx"])           # extra noise on CX
    .add(amplitude_damping(0.02), qubits=[3])        # only on qubit 3
)
```

Built-in channels: `depolarizing(p)`, `bit_flip(p)`, `phase_flip(p)`,
`amplitude_damping(gamma)`, `phase_damping(gamma)`. Custom channels take a
list of Kraus matrices: `Channel([K0, K1], name="mine")` (completeness
∑ᵢKᵢ†Kᵢ = I is validated).

Channels are single-qubit and are applied after each noisy gate, to every
qubit the gate touches. Use them in either engine:

```python
rho = qc.density_matrix(noise=noise)      # exact
result = qc.run(shots=1000, noise=noise)  # Monte Carlo trajectories
probs = qc.probabilities(noise=noise)     # exact, as a dict
```

## Quantum-information utilities

```python
from qcircsim import (
    state_fidelity, expectation, partial_trace,
    entanglement_entropy, purity, pauli_operator, random_statevector,
)

state_fidelity(a, b)          # pure or mixed, in any combination (Uhlmann)
partial_trace(state, keep=[0, 2])   # reduced density matrix of qubits 0, 2
entanglement_entropy(state, [0])    # entropy of a bipartition, in bits
purity(state)                       # Tr(ρ²)
```

Expectation values accept a Pauli string (character *i* acts on qubit *i*),
a Hermitian matrix, or a Hamiltonian as a list of weighted Pauli terms:

```python
expectation(state, "ZZI")
expectation(state, numpy_matrix)
expectation(state, [(0.5, "ZZ"), (-0.25, "XX")])
qc.expectation("ZZ")                # directly from a circuit
```

## Visualization

`print(qc)` (or `qc.draw()`) renders a Unicode diagram — gates as boxes,
controls as `●`, targets as `⊕`, measurements as `[M]` with a double line
down to the classical wire:

```text
q0: ─[RY(1.2)]─────●──[H]──[M]────────────────
                   │        ║
q1: ────[H]─────●──⊕────────╫───[M]───────────
                │           ║    ║
q2: ────────────⊕───────────╫────╫───[X]──[Z]─
                            ║    ║    ║    ║
c0: ════════════════════════╩════╬════╬════●══
                                 ║    ║
c1: ═════════════════════════════╩════●═══════
```

With matplotlib installed (`pip install qcircsim[viz]`):

```python
from qcircsim import plot_histogram
plot_histogram(result.counts)
```

## OpenQASM

Export and import OpenQASM 2.0 with qelib1 gate names:

```python
qasm = qc.to_qasm()
qc2 = QuantumCircuit.from_qasm(qasm)
```

Import handles multiple registers (flattened in declaration order), register
broadcasting (`h q;`), user `gate` definitions, parameter expressions
(`rx(pi/4)`), `measure`, `reset`, `barrier`, and single-bit `if` conditions.

Export notes:

- Composite gates made with `to_gate` are emitted as `gate` definitions;
  raw-matrix `unitary` gates raise an error (QASM 2 cannot express them).
- `sx` and `sxdg` are exported as definitions that match up to a global
  phase (QASM 2 cannot express global phases); everything else is exact.
- Circuits with conditions are exported with one single-bit classical
  register per clbit, because QASM 2 `if` tests whole registers.

## Conventions

- **Bit order**: qubit 0 is the leftmost character of every bitstring and
  the most significant bit of a state index. `QuantumCircuit(2).x(0)`
  produces state `"10"` = index 2.
- **Gate matrices**: the first qubit argument corresponds to the most
  significant bit of the matrix basis. Control qubits are listed first, so
  every controlled-U matrix is block-diagonal: `diag(I, U)`.
- **Angles**: rotations follow `rx(θ) = exp(-iθX/2)`, etc., so
  `rx(2π) = -I`.
- **Reproducibility**: every stochastic method takes `seed=`.
