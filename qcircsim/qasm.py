"""OpenQASM 2.0 export (:func:`to_qasm`) and import (:func:`from_qasm`).

Export writes qelib1-compatible gate names, emitting inline ``gate``
definitions for the few gates qelib1 lacks (``sx``, ``sxdg``, ``iswap``) and
for composite gates created with :meth:`QuantumCircuit.to_gate`.  Custom
matrix gates (from :meth:`QuantumCircuit.unitary`) have no QASM
representation and raise an error.

Import supports the OpenQASM 2.0 constructs used in practice: registers,
the qelib1 gate set, user ``gate`` definitions, register broadcasting,
``measure``, ``reset``, ``barrier`` and single-bit ``if`` conditions.
"""

from __future__ import annotations

import ast
import math
import re
from fractions import Fraction

from . import gates as _g
from .gates import Gate, STANDARD_GATES

# gates qelib1.inc provides directly, keyed by our name -> qasm name
_QELIB1 = {
    "id": "id", "x": "x", "y": "y", "z": "z", "h": "h", "s": "s",
    "sdg": "sdg", "t": "t", "tdg": "tdg", "rx": "rx", "ry": "ry", "rz": "rz",
    "p": "u1", "u": "u3", "cx": "cx", "cy": "cy", "cz": "cz", "ch": "ch",
    "cp": "cu1", "crx": "crx", "cry": "cry", "crz": "crz",
    "swap": "swap", "ccx": "ccx", "cswap": "cswap",
}

# definitions for standard gates missing from qelib1
# (sx/sxdg match up to a global phase, which QASM 2 cannot express)
_EXTRA_DEFS = {
    "sx": "gate sx a { sdg a; h a; sdg a; }",
    "sxdg": "gate sxdg a { s a; h a; s a; }",
    "iswap": "gate iswap a,b { s a; s b; h a; cx a,b; cx b,a; h b; }",
}


def _format_angle(value):
    """Format an angle for QASM, using exact multiples of pi when possible."""
    fraction = Fraction(value / math.pi).limit_denominator(16)
    if abs(float(fraction) * math.pi - value) < 1e-12 and fraction != 0:
        num, den = fraction.numerator, fraction.denominator
        text = "pi" if abs(num) == 1 else f"{abs(num)}*pi"
        if num < 0:
            text = "-" + text
        return text if den == 1 else f"{text}/{den}"
    return repr(float(value))


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def _collect_composite_defs(circuit, definitions, order):
    """Recursively collect ``gate`` definitions for composite gates."""
    for inst in circuit.instructions:
        gate = inst.op
        if not isinstance(gate, Gate) or gate.name in _QELIB1:
            continue
        if gate.name in _EXTRA_DEFS:
            if gate.name not in definitions:
                definitions[gate.name] = _EXTRA_DEFS[gate.name]
                order.append(gate.name)
            continue
        definition = getattr(gate, "definition", None)
        if definition is None:
            raise ValueError(
                f"gate '{gate.name}' has no QASM representation; build it "
                "from standard gates with to_gate() instead of a raw matrix"
            )
        name = _sanitize_name(gate.name)
        if name in definitions:
            continue
        _collect_composite_defs(definition, definitions, order)
        qubit_names = [chr(ord("a") + q) for q in range(gate.num_qubits)]
        body = []
        for sub in definition.instructions:
            if sub.op == "barrier":
                continue
            if not isinstance(sub.op, Gate):
                raise ValueError(
                    f"composite gate '{gate.name}' contains non-unitary "
                    f"operation '{sub.op}'"
                )
            body.append(_gate_call(sub.op, [qubit_names[q] for q in sub.qubits]))
        definitions[name] = (
            f"gate {name} " + ",".join(qubit_names) + " { " + " ".join(body) + " }"
        )
        order.append(name)


def _sanitize_name(name):
    clean = re.sub(r"\W", "_", name.lower())
    if not clean or not clean[0].isalpha():
        clean = "g_" + clean
    return clean


def _gate_call(gate, arguments):
    name = _QELIB1.get(gate.name) or (
        gate.name if gate.name in _EXTRA_DEFS else _sanitize_name(gate.name)
    )
    params = ""
    if gate.params:
        params = "(" + ",".join(_format_angle(p) for p in gate.params) + ")"
    return f"{name}{params} " + ",".join(arguments) + ";"


def to_qasm(circuit):
    """Serialize a :class:`QuantumCircuit` to an OpenQASM 2.0 string."""
    has_conditions = any(
        inst.condition is not None for inst in circuit.instructions
    )
    definitions, order = {}, []
    _collect_composite_defs(circuit, definitions, order)

    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";']
    lines += [definitions[name] for name in order]
    lines.append(f"qreg q[{circuit.num_qubits}];")
    if circuit.num_clbits:
        if has_conditions:
            # one register per bit so single-bit `if` conditions are exact
            lines += [f"creg c{i}[1];" for i in range(circuit.num_clbits)]
        else:
            lines.append(f"creg c[{circuit.num_clbits}];")

    def clbit_ref(clbit):
        return f"c{clbit}[0]" if has_conditions else f"c[{clbit}]"

    for inst in circuit.instructions:
        prefix = ""
        if inst.condition is not None:
            bit, value = inst.condition
            prefix = f"if(c{bit}=={value}) "
        if inst.op == "barrier":
            lines.append("barrier " + ",".join(f"q[{q}]" for q in inst.qubits) + ";")
        elif inst.op == "measure":
            lines.append(
                f"{prefix}measure q[{inst.qubits[0]}] -> {clbit_ref(inst.clbits[0])};"
            )
        elif inst.op == "reset":
            lines.append(f"{prefix}reset q[{inst.qubits[0]}];")
        else:
            call = _gate_call(inst.op, [f"q[{q}]" for q in inst.qubits])
            lines.append(prefix + call)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------

_FUNCTIONS = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "exp": math.exp, "ln": math.log, "sqrt": math.sqrt,
}

# gates callable during import: the standard set plus a couple of qelib1 extras
_IMPORT_GATES = dict(STANDARD_GATES)
_IMPORT_GATES["cu3"] = lambda theta, phi, lam: _g.u(theta, phi, lam).control(name="cu3")
_IMPORT_GATES["cu"] = _IMPORT_GATES["cu3"]


def _evaluate(expression, env):
    """Safely evaluate a QASM parameter expression."""
    expression = expression.strip().replace("^", "**")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"invalid QASM expression: {expression!r}") from error
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS):
                raise ValueError(f"unsupported function in expression: {expression!r}")
        elif isinstance(node, ast.Name):
            if node.id not in env and node.id not in _FUNCTIONS and node.id != "pi":
                raise ValueError(f"unknown name {node.id!r} in expression")
        elif not isinstance(
            node,
            (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Load,
             ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd),
        ):
            raise ValueError(f"unsupported syntax in expression: {expression!r}")
    scope = {"pi": math.pi, **_FUNCTIONS, **env}
    return float(eval(compile(tree, "<qasm>", "eval"), {"__builtins__": {}}, scope))


class _Parser:
    def __init__(self, program):
        program = re.sub(r"//[^\n]*", "", program)
        self.user_gates = {}  # name -> (param names, qubit names, body statements)
        self.qregs = {}  # name -> (offset, size)
        self.cregs = {}
        self.num_qubits = 0
        self.num_clbits = 0
        self.statements = self._split(program)

    def _split(self, program):
        """Extract gate definitions and split the rest into statements."""
        statements = []
        position = 0
        gate_pattern = re.compile(
            r"gate\s+(\w+)\s*(?:\(([^)]*)\))?\s*([\w\s,]+?)\s*\{([^}]*)\}",
            re.DOTALL,
        )
        while position < len(program):
            match = gate_pattern.search(program, position)
            chunk = program[position: match.start() if match else len(program)]
            statements += [s.strip() for s in chunk.split(";") if s.strip()]
            if not match:
                break
            name, params, qubits, body = match.groups()
            self.user_gates[name] = (
                [p.strip() for p in params.split(",")] if params else [],
                [q.strip() for q in qubits.split(",")],
                [s.strip() for s in body.split(";") if s.strip()],
            )
            position = match.end()
        return statements

    def parse(self):
        from .circuit import QuantumCircuit

        body = []
        for statement in self.statements:
            if statement.startswith("OPENQASM"):
                if "2.0" not in statement:
                    raise ValueError(f"only OpenQASM 2.0 is supported: {statement!r}")
            elif statement.startswith("include"):
                pass  # qelib1 gates are built in
            elif statement.startswith("opaque"):
                raise ValueError(f"opaque gates cannot be simulated: {statement!r}")
            elif match := re.fullmatch(r"qreg\s+(\w+)\s*\[(\d+)\]", statement):
                name, size = match.group(1), int(match.group(2))
                self.qregs[name] = (self.num_qubits, size)
                self.num_qubits += size
            elif match := re.fullmatch(r"creg\s+(\w+)\s*\[(\d+)\]", statement):
                name, size = match.group(1), int(match.group(2))
                self.cregs[name] = (self.num_clbits, size)
                self.num_clbits += size
            else:
                body.append(statement)

        if self.num_qubits == 0:
            raise ValueError("QASM program declares no qubits")
        circuit = QuantumCircuit(self.num_qubits, self.num_clbits)
        for statement in body:
            self._execute(statement, circuit, condition=None)
        return circuit

    # -- statement execution --------------------------------------------------

    def _execute(self, statement, circuit, condition):
        if match := re.fullmatch(
            r"if\s*\(\s*(\w+)\s*==\s*(\d+)\s*\)\s*(.+)", statement, re.DOTALL
        ):
            register, value, inner = match.groups()
            offset, size = self.cregs[register]
            if size != 1:
                raise ValueError(
                    "only conditions on single-bit classical registers are "
                    f"supported, and '{register}' has {size} bits"
                )
            self._execute(inner.strip(), circuit, (offset, int(value)))
        elif match := re.fullmatch(r"measure\s+(.+?)\s*->\s*(.+)", statement):
            qubits = self._qubit_args(match.group(1))
            clbits = self._clbit_args(match.group(2))
            if len(qubits) != len(clbits):
                raise ValueError(f"measure size mismatch: {statement!r}")
            from .circuit import Instruction
            for qubit, clbit in zip(qubits, clbits):
                circuit.instructions.append(
                    Instruction("measure", (qubit,), (clbit,), condition)
                )
        elif match := re.fullmatch(r"reset\s+(.+)", statement):
            from .circuit import Instruction
            for qubit in self._qubit_args(match.group(1)):
                circuit.instructions.append(
                    Instruction("reset", (qubit,), (), condition)
                )
        elif statement == "barrier" or statement.startswith("barrier "):
            arguments = statement[7:].strip()
            qubits = self._qubit_args(arguments) if arguments else None
            circuit.barrier(*(qubits or []))
        elif match := re.fullmatch(
            r"(\w+)\s*(?:\((.*)\))?\s*(.*)", statement, re.DOTALL
        ):
            self._apply_gate(match.groups(), circuit, condition)
        else:
            raise ValueError(f"cannot parse QASM statement: {statement!r}")

    def _apply_gate(self, groups, circuit, condition):
        name, params_text, args_text = groups
        params = []
        if params_text:
            params = [_evaluate(p, {}) for p in params_text.split(",")]

        if name in self.user_gates:
            for qubits in self._broadcast(args_text):
                self._expand_user_gate(name, params, qubits, circuit, condition)
            return

        factory = _IMPORT_GATES.get(name)
        if factory is None:
            raise ValueError(f"unknown gate '{name}'")
        for qubits in self._broadcast(args_text):
            circuit.append(factory(*params), qubits, condition=condition)

    def _expand_user_gate(self, name, params, qubits, circuit, condition):
        param_names, qubit_names, body = self.user_gates[name]
        if len(params) != len(param_names) or len(qubits) != len(qubit_names):
            raise ValueError(f"wrong number of arguments for gate '{name}'")
        env = dict(zip(param_names, params))
        qubit_map = dict(zip(qubit_names, qubits))
        for statement in body:
            match = re.fullmatch(r"(\w+)\s*(?:\((.*)\))?\s*(.*)", statement)
            if not match:
                raise ValueError(f"cannot parse gate body statement: {statement!r}")
            sub_name, sub_params_text, sub_args = match.groups()
            if sub_name == "barrier":
                continue
            sub_params = []
            if sub_params_text:
                sub_params = [_evaluate(p, env) for p in sub_params_text.split(",")]
            sub_qubits = [qubit_map[a.strip()] for a in sub_args.split(",")]
            if sub_name in self.user_gates:
                self._expand_user_gate(sub_name, sub_params, sub_qubits,
                                       circuit, condition)
            else:
                factory = _IMPORT_GATES.get(sub_name)
                if factory is None:
                    raise ValueError(f"unknown gate '{sub_name}' in '{name}'")
                circuit.append(factory(*sub_params), sub_qubits,
                               condition=condition)

    # -- argument resolution ----------------------------------------------------

    def _resolve(self, text, registers):
        """Resolve one argument to a list of flat indices."""
        text = text.strip()
        if match := re.fullmatch(r"(\w+)\s*\[(\d+)\]", text):
            name, index = match.group(1), int(match.group(2))
            offset, size = registers[name]
            if index >= size:
                raise ValueError(f"index out of range: {text}")
            return [offset + index]
        offset, size = registers[text]
        return list(range(offset, offset + size))

    def _qubit_args(self, text):
        indices = []
        for argument in text.split(","):
            indices += self._resolve(argument, self.qregs)
        return indices

    def _clbit_args(self, text):
        indices = []
        for argument in text.split(","):
            indices += self._resolve(argument, self.cregs)
        return indices

    def _broadcast(self, args_text):
        """QASM broadcasting: full registers fan out elementwise."""
        resolved = [self._resolve(a, self.qregs) for a in args_text.split(",")]
        lengths = {len(r) for r in resolved}
        lengths.discard(1)
        if not lengths:
            return [[r[0] for r in resolved]]
        if len(lengths) > 1:
            raise ValueError(f"mismatched register sizes in '{args_text}'")
        size = lengths.pop()
        return [
            [r[0] if len(r) == 1 else r[i] for r in resolved]
            for i in range(size)
        ]


def from_qasm(program):
    """Parse an OpenQASM 2.0 program into a :class:`QuantumCircuit`."""
    return _Parser(program).parse()
