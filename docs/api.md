# API reference

All names are importable directly from `qcircsim`:

```python
from qcircsim import QuantumCircuit, Gate, gates, NoiseModel, state_fidelity, ...
```

- [QuantumCircuit](#quantumcircuit)
- [Gate](#gate)
- [gates (module)](#gates-module)
- [Statevector](#statevector)
- [DensityMatrix](#densitymatrix)
- [Result](#result)
- [Channel](#channel)
- [NoiseModel](#noisemodel)
- [Quantum-information functions](#quantum-information-functions)
- [plot_histogram](#plot_histogram)

---

## QuantumCircuit

```python
QuantumCircuit(num_qubits, num_clbits=0)
```

Classical bits grow automatically when `measure` or `condition` refers to a
bit beyond `num_clbits`.

### Gate methods

All gate methods return `self` (chainable) and accept
`condition=(clbit, value)` for classical control.

| Method | Gate |
| --- | --- |
| `id(q)` | identity |
| `x(q)`, `y(q)`, `z(q)` | Pauli gates |
| `h(q)` | Hadamard |
| `s(q)`, `sdg(q)` | phase gate S and its adjoint |
| `t(q)`, `tdg(q)` | T gate and its adjoint |
| `sx(q)`, `sxdg(q)` | √X and its adjoint |
| `rx(θ, q)`, `ry(θ, q)`, `rz(θ, q)` | rotations `exp(-iθP/2)` |
| `p(θ, q)` | phase gate `diag(1, e^{iθ})` |
| `u(θ, φ, λ, q)` | generic single-qubit gate |
| `cx(c, t)`, `cy(c, t)`, `cz(c, t)`, `ch(c, t)` | controlled Paulis / Hadamard |
| `cp(θ, c, t)`, `crx(θ, c, t)`, `cry(θ, c, t)`, `crz(θ, c, t)` | controlled rotations |
| `swap(a, b)`, `iswap(a, b)` | swap gates |
| `ccx(c1, c2, t)` | Toffoli |
| `cswap(c, a, b)` | Fredkin |

### Building

| Method | Description |
| --- | --- |
| `append(gate, qubits, condition=None)` | Append a `Gate` to the given qubits. |
| `unitary(matrix, qubits, name="unitary", condition=None)` | Append an arbitrary unitary matrix (`qubits` may be an int or list). |
| `measure(qubit, clbit=None)` | Measure one qubit; `clbit` defaults to the qubit index. |
| `measure_all()` | Measure qubit *i* into clbit *i* for all qubits. |
| `reset(qubit)` | Measure and re-prepare the qubit in \|0⟩. |
| `barrier(*qubits)` | Visual separator (all qubits if none given). |
| `compose(other, qubits=None, clbits=None)` | Append another circuit in place, optionally remapping its qubits/clbits; returns `self`. |
| `inverse()` | New circuit implementing the adjoint. Raises if the circuit contains measurement or reset. |
| `to_gate(name="composite")` | Freeze the (unitary) circuit into a reusable `Gate`. |
| `to_matrix()` | The circuit's full `2^n × 2^n` unitary as an ndarray. |
| `copy()` | Independent copy. |

### Inspecting

| Method / attribute | Description |
| --- | --- |
| `num_qubits`, `num_clbits` | Register sizes. |
| `instructions` | List of `Instruction(op, qubits, clbits, condition)`. |
| `len(qc)` | Number of instructions. |
| `depth()` | Number of parallel layers (barriers excluded). |
| `count_ops()` | `{name: count}`, most frequent first. |
| `draw()` / `str(qc)` | Unicode circuit diagram. |

### Simulating

| Method | Returns |
| --- | --- |
| `statevector(seed=None, initial_state=None)` | Exact [`Statevector`](#statevector); measurements collapse stochastically. |
| `run(shots=1024, seed=None, noise=None, initial_state=None)` | Sampled [`Result`](#result). Requires at least one measurement. |
| `density_matrix(noise=None, initial_state=None)` | Exact [`DensityMatrix`](#densitymatrix), ensemble-averaged over measurement outcomes. |
| `probabilities(noise=None)` | Exact outcome distribution as `{bitstring: probability}`. |
| `expectation(operator, noise=None)` | Expectation value of a Pauli string, matrix, or term list. |

### QASM

| Method | Description |
| --- | --- |
| `to_qasm()` | OpenQASM 2.0 string (qelib1 gate names). |
| `QuantumCircuit.from_qasm(program)` | Parse an OpenQASM 2.0 program (classmethod). |

---

## Gate

```python
Gate(name, num_qubits, matrix, params=(), check=True)
```

An immutable unitary. The matrix must be `2^num_qubits` square. By default
it's also validated to be unitary, which costs O(dim³) and can dominate
construction time for large matrices; pass `check=False` to skip that
validation when the matrix is already known to be unitary by construction.
All built-in gate constructors, `inverse()`, `control()`, and
`QuantumCircuit.to_gate()` already do this internally — `QuantumCircuit.
unitary()` and any direct `Gate(...)` call with a caller-supplied matrix
keep the default `check=True`.

| Member | Description |
| --- | --- |
| `name`, `num_qubits`, `matrix`, `params` | Basic data; `matrix` is a read-only ndarray. |
| `inverse()` | Adjoint gate, with a sensible name (`s` → `sdg`, `rx(θ)` → `rx(-θ)`, ...). |
| `control(num_controls=1, name=None)` | Controlled version; controls become the leading qubits. |

## gates (module)

Factory functions for all standard gates, e.g. `gates.h()`,
`gates.rx(0.3)`, `gates.ccx()` — same set as the `QuantumCircuit` methods.
`gates.STANDARD_GATES` maps names (including QASM aliases `u1`, `u2`, `u3`,
`cu1`, `CX`) to factories.

---

## Statevector

Returned by `qc.statevector()`; constructible from a normalized amplitude
sequence (`Statevector([1, 0])`) or a basis-state label
(`Statevector.from_label("010")`).

| Member | Description |
| --- | --- |
| `data` | Flat complex ndarray of `2^n` amplitudes. |
| `num_qubits` | Number of qubits. |
| `state["01"]` / `state[1]` | Amplitude lookup by bitstring or index. |
| `probabilities()` | ndarray of `2^n` outcome probabilities. |
| `probabilities_dict(threshold=1e-12)` | `{bitstring: probability}`, tiny entries dropped. |
| `sample(shots=1024, seed=None)` | `{bitstring: count}` sampled from the distribution. |
| `expectation(operator)` | Same operator forms as [`expectation`](#quantum-information-functions). |
| `to_density_matrix()` | \|ψ⟩⟨ψ\| as a [`DensityMatrix`](#densitymatrix). |
| `equiv(other, atol=1e-8)` | State equality up to global phase. |

## DensityMatrix

Returned by `qc.density_matrix()`; constructible from any `2^n × 2^n`
positive-semidefinite matrix with unit trace.

| Member | Description |
| --- | --- |
| `data` | Complex `2^n × 2^n` ndarray. |
| `num_qubits` | Number of qubits. |
| `probabilities()`, `probabilities_dict()`, `sample(...)` | As for `Statevector`. |
| `expectation(operator)` | `Tr(ρO)`. |
| `purity()` | `Tr(ρ²)` — 1 for pure states. |

## Result

Returned by `qc.run()`.

| Member | Description |
| --- | --- |
| `counts` | `{bitstring: count}`. |
| `memory` | Per-shot bitstrings, in order. |
| `shots` | Total number of shots. |
| `probabilities()` | Counts normalized to frequencies. |
| `most_frequent()` | The most common bitstring. |

---

## Channel

```python
Channel(kraus, name="channel")
```

A single-qubit quantum channel as a list of Kraus matrices; completeness
`∑ᵢ Kᵢ†Kᵢ = I` is validated.

Built-in channel factories:

| Factory | Channel |
| --- | --- |
| `depolarizing(p)` | Replaces the state by I/2 with probability `p`. |
| `bit_flip(p)` | Applies X with probability `p`. |
| `phase_flip(p)` | Applies Z with probability `p`. |
| `amplitude_damping(gamma)` | Decay \|1⟩ → \|0⟩ with probability `gamma` (T₁). |
| `phase_damping(gamma)` | Pure dephasing (T₂). |

## NoiseModel

```python
NoiseModel().add(channel, gates=None, qubits=None)
```

`add` returns the model, so calls chain. `gates` restricts to gate names
(default: all gates), `qubits` to qubit indices (default: all qubits).
Channels apply after each matching gate, to each of its qubits. Pass a model
to `qc.run(noise=...)`, `qc.density_matrix(noise=...)`,
`qc.probabilities(noise=...)` or `qc.expectation(op, noise=...)`.

---

## Quantum-information functions

All state arguments accept a `Statevector`, `DensityMatrix`, or plain
ndarray (vector or square matrix).

| Function | Description |
| --- | --- |
| `state_fidelity(a, b)` | Fidelity between any two states; Uhlmann formula for mixed states. |
| `expectation(state, operator)` | ⟨O⟩ for a Pauli string (`"ZZI"`, character *i* acts on qubit *i*), a Hermitian matrix, or a list of `(coefficient, pauli_string)` terms. |
| `pauli_operator(label)` | The matrix of a Pauli string. |
| `partial_trace(state, keep)` | Reduced `DensityMatrix` of the qubits in `keep`, ordered as given. |
| `entanglement_entropy(state, subsystem)` | Von Neumann entropy of the reduced state, in bits. |
| `purity(state)` | `Tr(ρ²)`. |
| `random_statevector(num_qubits, seed=None)` | Haar-random state. |

## plot_histogram

```python
plot_histogram(counts, title=None, ax=None)
```

Bar chart of a counts or probabilities dict. Requires matplotlib
(`pip install qcircsim[viz]`). Returns the matplotlib `Axes`.
