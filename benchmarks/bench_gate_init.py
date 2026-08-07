"""Benchmark: cost of Gate.__init__'s unitarity check.

Reproduces the %lprun finding that constructing a Gate spends most of its
time re-validating a matrix that's already known to be unitary. Run this
script unmodified against both the `legacy/always-check-unitarity` branch
(no `check` parameter) and `perf/gate-init-check-flag` (after the fix) to
compare before/after numbers -- it feature-detects the `check` parameter
and skips anything that depends on it when running against the old code.

    python benchmarks/bench_gate_init.py
"""

import argparse
import cProfile
import inspect
import io
import pstats
import subprocess
import sys
import time

import numpy as np

from qcircsim import QuantumCircuit
from qcircsim.gates import Gate

SUPPORTS_CHECK = "check" in inspect.signature(Gate.__init__).parameters


def _git_commit():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _header():
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, "
          f"commit {_git_commit()}, Gate has 'check' param: {SUPPORTS_CHECK}")
    print()


def _timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def _profile_dump(fn, top=8):
    """Run fn() under cProfile; return (result, wall_seconds, top-N-by-cumulative
    text dump) -- the function-level analogue of the user's original %lprun
    finding, kept as raw profiler output rather than a hand-rolled aggregate
    (the check is `matrix @ matrix.conj().T` *and* `np.allclose(...)`
    together, and their frame names vary across numpy versions/dispatch, so
    summing named frames is fragile; the timed check=True vs check=False
    comparison below is the reliable number)."""
    profiler = cProfile.Profile()
    start = time.perf_counter()
    profiler.enable()
    result = fn()
    profiler.disable()
    elapsed = time.perf_counter() - start
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(top)
    return result, elapsed, stream.getvalue()


def scenario_a(n):
    print(f"=== Scenario A: {n} small gate appends (h/cx/rx on 5 qubits, "
          f"{3 * n} Gate constructions) ===")

    def build():
        qc = QuantumCircuit(5)
        for i in range(n):
            q = i % 5
            qc.h(q)
            qc.cx(q, (q + 1) % 5)
            qc.rx(0.3, q)
        return qc

    _, elapsed, dump = _profile_dump(build)
    print(f"  total wall time: {elapsed:.4f}s ({3 * n / elapsed:.0f} gates/sec)")
    print(dump)


def scenario_b(num_qubits, num_gates, seed=0):
    dim = 2 ** num_qubits
    print(f"=== Scenario B: {num_qubits}-qubit composite gate via to_gate() "
          f"(dim={dim}) ===")
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(num_qubits)
    for _ in range(num_gates):
        a, b = (int(v) for v in rng.choice(num_qubits, size=2, replace=False))
        qc.h(a)
        qc.cx(a, b)

    # Precompute the matrix once, outside the timed region: to_matrix() has
    # its own (unrelated) tensor-contraction cost we don't want to mix in
    # with Gate.__init__'s cost.
    matrix = qc.to_matrix()

    _, elapsed, dump = _profile_dump(lambda: Gate("composite", num_qubits, matrix))
    print(f"  isolated Gate(check=True) construction: {elapsed:.4f}s")
    print(dump)

    if SUPPORTS_CHECK:
        _, elapsed_nc = _timed(lambda: Gate("composite", num_qubits, matrix, check=False))
        speedup = elapsed / elapsed_nc if elapsed_nc else float("inf")
        print(f"  isolated Gate(check=False) construction: {elapsed_nc:.4f}s "
              f"({speedup:.1f}x speedup)")
    else:
        print("  'check' parameter not present on this branch -- "
              "skipping check=False comparison")

    _, end_to_end = _timed(qc.to_gate)
    print(f"  (informational, includes to_matrix() cost) qc.to_gate(): "
          f"{end_to_end:.4f}s")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-gates", type=int, default=5000,
                         help="number of h/cx/rx triples in Scenario A")
    parser.add_argument("--to-gate-qubits", type=int, default=11,
                         help="qubit count for Scenario B's composite gate "
                              "(check cost grows as O(2**(3*qubits)); "
                              "~11 keeps the script fast, push to 12-13 "
                              "for a more dramatic before/after gap)")
    parser.add_argument("--to-gate-gates", type=int, default=10,
                         help="number of h/cx pairs making up the composite")
    args = parser.parse_args()

    _header()
    scenario_a(args.small_gates)
    scenario_b(args.to_gate_qubits, args.to_gate_gates)
