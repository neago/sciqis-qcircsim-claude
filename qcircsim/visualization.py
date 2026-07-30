"""Circuit drawing (unicode text art) and histogram plotting.

``draw`` renders one line per qubit (single wires) and per classical bit
(double wires)::

    q0: ─[H]──●───────[M]──────
              │        ║
    q1: ─────[⊕]─[M]───║───────
                  ║    ║
    c0: ══════════║════╩═══════
                  ║
    c1: ══════════╩════════════
"""

from __future__ import annotations

from fractions import Fraction
from math import pi

from .gates import Gate

# (control marker count, target style) for the pretty-printed controlled gates
_CONTROLLED = {
    "cx": (1, "⊕"), "ccx": (2, "⊕"),
    "cy": (1, "[Y]"), "ch": (1, "[H]"),
    "cp": (1, None), "crx": (1, None), "cry": (1, None), "crz": (1, None),
}


def _format_angle(value):
    """Format an angle, using multiples of π when they are exact."""
    fraction = Fraction(value / pi).limit_denominator(12)
    if abs(float(fraction) * pi - value) < 1e-10 and fraction != 0:
        num, den = fraction.numerator, fraction.denominator
        text = "π" if abs(num) == 1 else f"{abs(num)}π"
        if num < 0:
            text = "-" + text
        return text if den == 1 else f"{text}/{den}"
    return f"{value:.4g}"


def _gate_label(gate):
    name = gate.name
    params = ""
    if gate.params:
        params = "(" + ",".join(_format_angle(p) for p in gate.params) + ")"
    return name.upper() + params


def _gate_tokens(gate):
    """Return the per-qubit tokens for a gate, in qubit-argument order."""
    name = gate.name
    if name in ("cx", "ccx", "cy", "ch", "cp", "crx", "cry", "crz"):
        controls, target = _CONTROLLED[name]
        if target is None:  # parametrised: box the base gate with its angle
            base = name[1:].upper()
            target = f"[{base}({','.join(_format_angle(p) for p in gate.params)})]"
        return ["●"] * controls + [target]
    if name == "cz":
        return ["●", "●"]
    if name == "swap":
        return ["╳", "╳"]
    if name == "cswap":
        return ["●", "╳", "╳"]
    label = _gate_label(gate)
    if gate.num_qubits == 1:
        return [f"[{label}]"]
    # generic multi-qubit gate: number the slots so argument order is visible
    return [f"[{label}:{i}]" for i in range(gate.num_qubits)]


def draw(circuit):
    """Return a unicode drawing of ``circuit`` as a multi-line string."""
    n, m = circuit.num_qubits, circuit.num_clbits
    num_wires = n + m
    num_rows = max(2 * num_wires - 1, 1)  # wires interleaved with spacer rows

    def wire_row(wire):
        return 2 * wire

    frontier = [0] * num_wires
    columns = []  # each column: {grid row: (token, connector kind)}

    def place(wires):
        low, high = min(wires), max(wires)
        column = max(frontier[w] for w in range(low, high + 1))
        while len(columns) <= column:
            columns.append({})
        for w in range(low, high + 1):
            frontier[w] = column + 1
        return columns[column]

    def connect(cells, top_wire, bottom_wire, classical):
        """Draw a vertical line between two wires (exclusive endpoints)."""
        for row in range(wire_row(top_wire) + 1, wire_row(bottom_wire)):
            if row % 2 == 1:
                token = "║" if classical else "│"
            elif row // 2 < n:
                token = "╫" if classical else "┼"
            else:
                token = "╬" if classical else "╪"
            if row not in cells:
                cells[row] = token

    for inst in circuit.instructions:
        if inst.op == "barrier":
            cells = place(inst.qubits)
            for row in range(wire_row(min(inst.qubits)),
                             wire_row(max(inst.qubits)) + 1):
                cells[row] = "░"
            continue

        if inst.op == "measure":
            qubit, clbit = inst.qubits[0], n + inst.clbits[0]
            cells = place([qubit, clbit])
            cells[wire_row(qubit)] = "[M]"
            cells[wire_row(clbit)] = "╩"
            connect(cells, qubit, clbit, classical=True)
            continue

        if inst.op == "reset":
            cells = place(inst.qubits)
            cells[wire_row(inst.qubits[0])] = "|0⟩"
            continue

        # gate (possibly conditioned on a classical bit)
        wires = list(inst.qubits)
        if inst.condition is not None:
            condition_wire = n + inst.condition[0]
            wires.append(condition_wire)
        cells = place(wires)
        tokens = _gate_tokens(inst.op)
        for qubit, token in zip(inst.qubits, tokens):
            cells[wire_row(qubit)] = token
        if len(inst.qubits) > 1:
            connect(cells, min(inst.qubits), max(inst.qubits), classical=False)
        if inst.condition is not None:
            cells[wire_row(condition_wire)] = "●" if inst.condition[1] else "○"
            connect(cells, max(inst.qubits), condition_wire, classical=True)

    labels = [f"q{q}: " for q in range(n)] + [f"c{c}: " for c in range(m)]
    label_width = max(len(label) for label in labels)
    widths = [max((len(token) for token in cells.values()), default=1)
              for cells in columns]

    lines = []
    for row in range(num_rows):
        is_wire = row % 2 == 0
        wire = row // 2
        if is_wire:
            fill = "─" if wire < n else "═"
            prefix = labels[wire].ljust(label_width)
        else:
            fill = " "
            prefix = " " * label_width
        parts = [prefix]
        for cells, width in zip(columns, widths):
            token = cells.get(row, "")
            parts.append(token.center(width + 2, fill))
        line = "".join(parts)
        if is_wire or line.strip():
            lines.append(line.rstrip())
    return "\n".join(lines)


def plot_histogram(counts, title=None, ax=None):
    """Plot measurement counts as a bar chart (requires matplotlib).

    Parameters
    ----------
    counts:
        ``{bitstring: count}`` mapping, e.g. ``result.counts``.
    title:
        Optional plot title.
    ax:
        Optional matplotlib axes to draw into.

    Returns the matplotlib ``Axes``.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "plot_histogram requires matplotlib: pip install qcircsim[viz]"
        ) from exc
    if ax is None:
        _, ax = plt.subplots()
    keys = sorted(counts)
    values = [counts[k] for k in keys]
    total = sum(values)
    ax.bar(keys, values, color="#5c7cfa")
    for x, value in enumerate(values):
        ax.text(x, value, f"{value / total:.3f}", ha="center", va="bottom",
                fontsize=9)
    ax.set_xlabel("outcome")
    ax.set_ylabel("counts")
    if title:
        ax.set_title(title)
    ax.margins(y=0.12)
    return ax
