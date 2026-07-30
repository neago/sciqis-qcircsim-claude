# Examples

Worked, runnable examples. Each block is self-contained.

- [Bell state](#bell-state)
- [GHZ state](#ghz-state)
- [Quantum teleportation](#quantum-teleportation)
- [Noisy Bell pair: fidelity decay](#noisy-bell-pair-fidelity-decay)
- [Hamiltonian expectation values](#hamiltonian-expectation-values)
- [Custom and composite gates](#custom-and-composite-gates)

## Bell state

The "hello world" of quantum computing — maximal two-qubit entanglement:

```python
from qcircsim import QuantumCircuit, entanglement_entropy

qc = QuantumCircuit(2)
qc.h(0).cx(0, 1)

state = qc.statevector()
print(state)                            # (0.7071+0j)|00⟩ + (0.7071+0j)|11⟩
print(state.expectation("ZZ"))          # 1.0  — perfectly correlated in Z
print(state.expectation("XX"))          # 1.0  — and in X
print(entanglement_entropy(state, [0])) # 1.0 bit — maximally entangled

counts = qc.measure_all().run(shots=1000, seed=7).counts
print(counts)                           # {'00': 502, '11': 498}
```

## GHZ state

Three-qubit entanglement; correlations survive any bipartition:

```python
from qcircsim import QuantumCircuit

qc = QuantumCircuit(3)
qc.h(0).cx(0, 1).cx(1, 2)
print(qc.probabilities())               # {'000': 0.5, '111': 0.5}
print(qc.expectation("ZZI"))            # 1.0
print(qc.expectation("XXX"))            # 1.0
```

## Quantum teleportation

Transfer an unknown state using one Bell pair, two classical bits, and
feedforward corrections:

```python
from qcircsim import QuantumCircuit, partial_trace, state_fidelity

qc = QuantumCircuit(3)
qc.ry(1.2, 0)                  # the state to teleport (unknown to Bob)
qc.h(1).cx(1, 2)               # Bell pair shared between Alice (1) and Bob (2)
qc.cx(0, 1).h(0)               # Alice's Bell-basis measurement...
qc.measure(0, 0).measure(1, 1) # ...yielding two classical bits
qc.x(2, condition=(1, 1))      # Bob's corrections
qc.z(2, condition=(0, 1))
print(qc)

target = QuantumCircuit(1).ry(1.2, 0).statevector()
for seed in range(5):                       # any measurement record works
    state = qc.statevector(seed=seed)
    received = partial_trace(state, keep=[2])
    print(state_fidelity(received, target))  # 1.0 every time
```

## Noisy Bell pair: fidelity decay

How entanglement degrades under depolarizing noise — exactly (density
matrix) and statistically (trajectories):

```python
from qcircsim import QuantumCircuit, NoiseModel, depolarizing, state_fidelity

bell = QuantumCircuit(2).h(0).cx(0, 1)
ideal = bell.statevector()

for p in [0.0, 0.02, 0.05, 0.1, 0.2]:
    noise = NoiseModel().add(depolarizing(p))
    rho = bell.density_matrix(noise=noise)
    print(f"p = {p:4}:  fidelity = {state_fidelity(ideal, rho):.4f}, "
          f"purity = {rho.purity():.4f}")
```

```text
p =  0.0:  fidelity = 1.0000, purity = 1.0000
p = 0.02:  fidelity = 0.9607, purity = 0.9235
p = 0.05:  fidelity = 0.9037, purity = 0.8203
p =  0.1:  fidelity = 0.8145, purity = 0.6740
p =  0.2:  fidelity = 0.6580, purity = 0.4529
```

Sampling agrees with the exact result within statistical error:

```python
noise = NoiseModel().add(depolarizing(0.1))
exact = bell.probabilities(noise=noise)
sampled = bell.copy().measure_all().run(shots=20000, seed=1, noise=noise)
print(exact)
print(sampled.probabilities())
```

## Hamiltonian expectation values

Energy of a state under a two-qubit Ising-like Hamiltonian
H = 0.5·ZZ − 0.3·XI + 0.7·IX — the core loop of variational algorithms:

```python
import numpy as np
from qcircsim import QuantumCircuit

hamiltonian = [(0.5, "ZZ"), (-0.3, "XI"), (0.7, "IX")]

def energy(theta):
    qc = QuantumCircuit(2)
    qc.ry(theta, 0).cx(0, 1)
    return qc.expectation(hamiltonian)

thetas = np.linspace(0, 2 * np.pi, 100)
energies = [energy(t) for t in thetas]
best = thetas[int(np.argmin(energies))]
print(f"minimum energy {min(energies):.4f} at theta = {best:.3f}")
```

## Custom and composite gates

Build a parametrized two-qubit block once and reuse it, including a
controlled version:

```python
import numpy as np
from qcircsim import QuantumCircuit, gates

def entangler(theta):
    block = QuantumCircuit(2)
    block.ry(theta, 0).cx(0, 1).ry(-theta, 1)
    return block.to_gate(f"ent({theta:.2f})")

qc = QuantumCircuit(4)
qc.append(entangler(0.5), [0, 1])
qc.append(entangler(1.1), [2, 3])
qc.append(entangler(0.5).control(), [0, 1, 2])   # controlled on qubit 0

# or: any unitary matrix directly
theta = 0.7
qc.unitary(np.diag([1, np.exp(1j * theta)]), 3, name="phase")
print(qc.statevector().probabilities_dict(threshold=1e-3))
```
