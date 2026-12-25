"""Separate the preparation of tile operands from the model that uses them.

A captured program converts its FP32 weights and inputs to the operand format of the device before it calls a tile. What
depends on weights alone is the same in every run, and the conversion of an input is not part of the model either. Both
become functions of their own, which the session runs before it starts to count. The model takes their results as
arguments. A value that a tile or another part of the model computes is converted where it was.
"""

from dataclasses import dataclass

from xdsl.dialects import cf
from xdsl.dialects.builtin import ArrayAttr, DictionaryAttr, StringAttr, TensorType
from xdsl.ir import Operation

from merlin.compiler.frontend import ir
from merlin.compiler.normalize.weights import STORED
from merlin.compiler.placement.outlined import dispatches

WEIGHTS, INPUTS, MODEL = range(3)
STAGES = ("weights", "inputs")
_PURE = {"arith", "math", "tensor", "linalg"}


@dataclass(frozen=True)
class Preparation:
    """One function ``forward`` in generic MLIR: the program arguments it reads and the tile operands it returns."""

    kind: str
    text: str
    arguments: tuple[int, ...]
    results: tuple[TensorType, ...]


def _reads(op):
    """The values from outside an operation that it or its regions use."""
    inside = set(op.walk())
    for nested in inside:
        for value in nested.operands:
            owner = value.owner
            if owner not in inside and (isinstance(owner, Operation) or owner.parent_op() not in inside):
                yield value


def _text(op, name):
    value = op.attributes.get(name)
    return value.data if isinstance(value, StringAttr) else None


class _Program:
    def __init__(self, entry, varying):
        self.block = entry.body.block
        self.order = {op: index for index, op in enumerate(self.block.ops)}
        self.reads = {op: tuple(dict.fromkeys(_reads(op))) for op in self.order}
        attributes = entry.arg_attrs or [DictionaryAttr({}) for _ in self.block.args]
        kinds = {**dict.fromkeys(STORED, WEIGHTS), "input": INPUTS}
        self.stage = {}
        for index, (argument, row) in enumerate(zip(self.block.args, attributes, strict=True)):
            kind = row.data.get("prov.arg_kind")
            self.stage[argument] = MODEL if kind is None or index in varying else kinds.get(kind.data, MODEL)
        for op in self.order:
            pure = op.name.split(".")[0] in _PURE or isinstance(op, cf.AssertOp)
            stage = max((self.stage[value] for value in self.reads[op]), default=WEIGHTS) if pure else MODEL
            self.stage[op] = stage
            self.stage.update(dict.fromkeys(op.results, stage))

    def slice(self, op):
        """The operation and all that it depends on."""
        found, pending = set(), [op]
        while pending:
            if (current := pending.pop()) not in found:
                found.add(current)
                pending += [value.owner for value in self.reads[current] if isinstance(value.owner, Operation)]
        return found

    def preparation(self, op):
        """The slice of an operation that can run before the model, or None.

        Between a program input and the tile there may only be operations of the module that owns the tile, and moves of
        data. Any other operation on an input is a computation of the model.
        """
        if self.stage[op] == MODEL:
            return None
        operations, module = self.slice(op), _text(op, "prov.fqn")
        if any(self.stage[one] == INPUTS and _text(one, "prov.family") != "layout"
               and (not module or _text(one, "prov.fqn") != module) for one in operations):
            return None
        return operations


def split(module, *, varying=frozenset()):
    """Remove the preparation from the model in ``module`` and return it as ``Preparation``s.

    ``varying`` holds the arguments that a phase or an earlier invocation produces, or that change between invocations.
    """
    from .host_phase import outline_host

    entry = ir.entry_function(module)
    if len(entry.body.blocks) != 1:
        return ()
    program = _Program(entry, varying)
    values, operations = ({}, {}), (set(), set())
    for dispatch in dispatches(module):
        for value in dispatch.call.operands:
            if isinstance(value.owner, Operation) and value.owner in program.order:
                if (needed := program.preparation(value.owner)) is not None:
                    values[program.stage[value]][value] = None
                    operations[program.stage[value]].update(needed)
    checks = []
    for op in program.order:
        # The check of a prepared operand runs with its preparation.
        if (isinstance(op, cf.AssertOp) and program.stage[op] != MODEL and values[program.stage[op]]
                and (needed := program.preparation(op)) is not None):
            operations[program.stage[op]].update(needed)
            checks.append(op)
    preparations = []
    for kind, results, body in zip(STAGES, values, operations, strict=True):
        if not results:
            continue
        used = {value for op in body for value in program.reads[op]}
        arguments = [argument for argument in program.block.args if argument in used]
        text = outline_host(arguments, list(results), sorted(body, key=program.order.__getitem__))
        preparations.append(Preparation(kind, text, tuple(argument.index for argument in arguments),
                                        tuple(value.type for value in results)))
    if not preparations:
        return ()

    rows = list(entry.arg_attrs or [DictionaryAttr({}) for _ in program.block.args])
    for kind, results in zip(STAGES, values, strict=True):
        for value in results:
            argument = program.block.insert_arg(value.type, len(program.block.args))
            value.replace_all_uses_with(argument)
            rows.append(DictionaryAttr({"prov.arg_kind": StringAttr(f"prepared {kind}")}))
    for op in checks:
        op.detach()
        op.erase()
    for op in reversed(program.order):
        if op.parent is program.block and op.name.split(".")[0] in _PURE and not any(r.uses for r in op.results):
            op.detach()
            op.erase()
    entry.arg_attrs = ArrayAttr(rows)
    entry.update_function_type()
    entry.verify()
    return tuple(preparations)


def compile_preparations(preparations, directory, tools, *, dialects=(), timeout=300):
    """Compile each preparation with the host compiler of the design, in a directory named by its kind."""
    from .abi import signature
    from .host_calls import compile_host_graph
    from .native_session import CompiledPreparation

    compiled = []
    for one in preparations:
        work = directory / f"prepare-{one.kind}"
        work.mkdir()
        (work / "source.mlir").write_text(one.text)
        artifact, _ = compile_host_graph(ir.parse(one.text, dialects=dialects), work, tools, timeout=timeout)
        compiled.append(CompiledPreparation(one.kind, artifact, one.arguments, signature(one.text, dialects=dialects)))
    return tuple(compiled)
