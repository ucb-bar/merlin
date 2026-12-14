"""Sections of a captured program: the blocks a model repeats, and the ones it does not.

    found = partition(program)                # a FrontendProgram; granularity "auto" | "block" | "op" | "cut"
    groups = unique(found.sections)           # one Group per structural signature, with its multiplicity
    text, conversions = found.section_program(found.sections[3])   # a standalone program ``prepare`` admits
    text, ins, outs, conversions = found.stitched([s.index for s in firsts])  # several, chained in model order

A model repeats itself: ResNet-50's sixteen bottlenecks have four shapes, a decoder's layers
have one. One occurrence of each structural signature covers every distinct program a
compiler must get right, at a fraction of the work. :mod:`merlin.oot.grading.sections`
captures each section's real operands and grades them.

Sections are cut from the program as model2MLIR wrote it (``FrontendProgram.received_text``):
``prepare`` lowers each quantize where it stands, so a section's prepared program is exactly
the matching slice of the prepared phase, and a section program is itself admissible by
``prepare`` (C01-C19) with its quantize marks renumbered ``0..n-1``.

Granularity:

* ``block``: model2MLIR's provenance. An op's key is its ``prov.fqn`` up to and including the
  first numeric component (``layer1.0.conv1`` -> ``layer1.0``, ``lm.model.layers.3.mlp`` ->
  ``lm.model.layers.3``), else the whole fqn (``conv1``, ``avgpool``). An op without
  ``prov.fqn`` (a quantize, the im2col layout, the contraction itself) takes the key of the
  first op in program order it feeds that has one, and an op feeding none takes ``output``
  (the head model2MLIR leaves unattributed: ResNet's ``fc``, a decoder's ``lm_head``) — as
  long as that continues into its reader's run: an op computed far ahead of its reader (a
  mask, a table) or read by nothing joins the ops around it instead. A section is a maximal
  run of consecutive ops with one key; a run whose key has no index and that holds no
  contraction joins the run before it when that run's key has no index either (ResNet's
  stem: ``conv1``, ``relu``, ``maxpool``). A bottleneck is one section with its downsample
  path, residual add and final ReLU; a decoder layer is one section.
* ``op``: one section per contraction: its prologue (the ops since the previous contraction
  that only it reads, back through the int8 conversion feeding it) and its epilogue (every
  other op up to the next prologue). Each convolution is graded apart from the residual add
  and from the fusion opportunities between its neighbours.
* ``cut``: no provenance. The program is cut where the fewest values are live across the
  program order (one tensor in a residual network, the residual stream in a transformer:
  a value live across more than half the program, such as a mask or rotary table every layer
  reads, is not counted). A piece without a contraction joins the one before it, or the one
  after it when it holds an int8 conversion (the quantize that starts its reader).
* ``auto``: ``block`` when that finds two sections or more, else ``cut``.

A section whose values nothing reads (dead code in the capture) has no outputs; it is
listed, never graded.

Cheap constants (``arith.constant``, ``tensor.empty``, and ``tensor.splat`` or ``linalg.fill``
of them) belong to no section: every section that reads one gets its own copy. Every other
top-level op is in exactly one section, so the sections cover the program.

A section's inputs are the values it reads and does not define, in order of first use: an
``activation`` (a value an earlier section computes, or a function argument of kind
``input``) or ``state`` (a ``parameter``, ``buffer`` or ``constant`` argument: the weights).
Its outputs are the values it defines that an op outside it or the function's return reads,
in definition order.

The signature is the sha256 of a canonical listing of the section program. In it: each
input's role, element type and shape (static row-major tensors: the layout an external
operand arrives in); every op in order with nested bodies: its name, operand wiring by
position (not by SSA name), result types, and every property and attribute except
``prov.*`` (indexing maps, iterators, slice offsets and strides, permutations,
reassociations, comparison predicates, fastmath flags, a quantize's clamp range and output
type). Out of it: provenance (module names, region ids, conversion numbers); the values of
weights and other state (arguments: role, type and shape only); and constant values a
compiler does not specialize on. An integer constant is its value when it is -1, 0 or 1, a
bound of i8, u8, i16, u16 or i32, or of type ``index``; any other integer is its sign and the
narrowest of 8, 16, 32 and 64 bits that holds it, so a requantization multiplier or shift
enters only by the range that decides its code. A float constant is its value when it is
+-0, +-1, an infinity or NaN, else its type alone, so per-layer scales do not split a
signature. A dense constant is its scalar's class when it is a splat, else its type. Two
sections with equal signatures are the same program up to the values of their state and
scales.
"""

from __future__ import annotations

import bisect
import hashlib
import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from xdsl.dialects import func
from xdsl.dialects.builtin import (
    DenseIntOrFPElementsAttr,
    FloatAttr,
    IndexType,
    IntegerAttr,
    ModuleOp,
    TensorType,
    i64,
)
from xdsl.ir import Block, Operation, Region
from xdsl.ir.affine import AffineDimExpr

from merlin.common.text import portable_name
from merlin.compiler.frontend import ir

GRANULARITIES = ("auto", "block", "op", "cut")
OUTPUT = "output"  # the key of ops that feed no attributed op
ARGUMENT = -1  # Ref op index of a function argument
STATE_KINDS = ("parameter", "buffer", "constant")
_CHEAP = {"arith.constant", "tensor.empty"}
_CHEAP_OF_CHEAP = {"tensor.splat", "linalg.fill"}
_VIEWS = {"tensor.expand_shape", "tensor.collapse_shape"}
_SPECIAL_INTEGERS = {-1, 0, 1, -128, 127, 255, -32768, 32767, 65535, -(2**31), 2**31 - 1}

#: (op index, result index); a function argument is (ARGUMENT, argument index).
Ref = tuple[int, int]


@dataclass
class Section:
    """A part of one program: ``ops`` are its top-level op indices in program order, cheap constants excluded."""

    program: str
    index: int
    name: str
    ops: list[int]
    inputs: list[Ref] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)  # "activation" | "state", per input
    outputs: list[Ref] = field(default_factory=list)
    signature: str = ""
    contractions: int = 0
    macs: int = 0
    work: int = 0  # MACs plus the elements every other non-view op writes: a proxy for simulated time
    conversions: list[int] = field(default_factory=list)  # prov.int8_conversion marks, in program order

    @property
    def label(self) -> str:
        return f"{self.program}/{self.name}"

    def describe(self) -> dict[str, Any]:
        return {"program": self.program, "index": self.index, "name": self.name, "signature": self.signature,
                "ops": len(self.ops), "first_op": self.ops[0], "last_op": self.ops[-1],
                "contractions": self.contractions, "macs": self.macs, "work": self.work,
                "inputs": len(self.inputs), "state_inputs": self.roles.count("state"),
                "outputs": len(self.outputs), "int8_conversions": len(self.conversions)}  # fmt: skip


@dataclass
class Group:
    """The sections that share one signature, in model order; ``sections[0]`` represents them."""

    signature: str
    sections: list[Section]

    @property
    def multiplicity(self) -> int:
        return len(self.sections)

    @property
    def name(self) -> str:
        """A program-and-directory-safe name: the first occurrence's, made unique by the caller."""
        first = self.sections[0]
        return portable_name(f"{first.program}.{first.name}", extra="_.+-", replacement="_", collapse=False)

    def describe(self) -> dict[str, Any]:
        first = self.sections[0]
        return {"signature": self.signature, "name": self.name, "multiplicity": self.multiplicity,
                "occurrences": [s.label for s in self.sections], "ops": len(first.ops),
                "contractions": first.contractions, "macs": first.macs, "work": first.work}  # fmt: skip


def _fqn(op: Operation) -> str | None:
    attribute = op.attributes.get("prov.fqn")
    return getattr(attribute, "data", None) or None


def block_key(fqn: str) -> tuple[str, bool]:
    """``(key, indexed)``: the fqn through its first numeric component, else the whole fqn."""
    parts = fqn.split(".")
    for position, part in enumerate(parts):
        if part.isdigit():
            return ".".join(parts[: position + 1]), True
    return fqn, False


def contraction(op: Operation) -> bool:
    return ir.integer_contraction(op) or ir.float_contraction(op)


def _shape(value_type: Any) -> tuple[int, ...]:
    return tuple(value_type.get_shape()) if isinstance(value_type, TensorType) else ()


def macs(op: Operation) -> int:
    """Multiply-accumulates of a contraction: the product of its iteration domain's extents."""
    if op.name in ("linalg.matmul", "linalg.batch_matmul"):
        lhs, rhs = _shape(op.operands[0].type), _shape(op.operands[1].type)
        return math.prod(lhs) * rhs[-1]
    extents: dict[int, int] = {}
    for value, attribute in zip(op.operands, op.indexing_maps.data, strict=False):
        shape = _shape(value.type)
        for position, expression in enumerate(attribute.data.results):
            if isinstance(expression, AffineDimExpr) and position < len(shape):
                extents.setdefault(expression.position, shape[position])
    return math.prod(extents.values()) if extents else 0


def _elements(op: Operation) -> int:
    return sum(math.prod(_shape(r.type)) for r in op.results if isinstance(r.type, TensorType))


# ---- the signature --------------------------------------------------------------------------------


def _fits(value: int) -> int:
    for bits in (8, 16, 32, 64):
        if -(2 ** (bits - 1)) <= value < 2 ** (bits - 1):
            return bits
    return 128


def constant_class(attribute: Any) -> str:
    """What of a constant's value enters a signature (module docstring)."""
    if isinstance(attribute, IntegerAttr):
        value, kind = int(attribute.value.data), attribute.type
        if isinstance(kind, IndexType) or value in _SPECIAL_INTEGERS:
            return f"{kind} {value}"
        return f"{kind} {'-' if value < 0 else '+'}{_fits(value)}b"
    if isinstance(attribute, FloatAttr):
        value = float(attribute.value.data)
        if math.isnan(value) or math.isinf(value) or abs(value) in (0.0, 1.0):
            return f"{attribute.type} {value!r}"  # repr keeps -0.0, inf and nan apart
        return f"{attribute.type} *"
    if isinstance(attribute, DenseIntOrFPElementsAttr):
        if attribute.is_splat():
            scalar = attribute.get_attrs()[0]
            return f"splat {attribute.get_type()} {constant_class(scalar)}"
        return f"dense {attribute.get_type()}"
    return str(attribute)


def _attributes(op: Operation) -> str:
    items = []
    for key, value in sorted({**op.properties, **op.attributes}.items()):
        if key.startswith("prov.") or key == "op_name__":
            continue
        items.append(f"{key}={constant_class(value) if op.name == 'arith.constant' and key == 'value' else value}")
    return "{" + ", ".join(items) + "}"


def canonical(function: Operation, roles: Sequence[str]) -> str:
    """The listing a signature hashes (module docstring): roles and types, then every op by position."""
    names: dict[Any, str] = {}
    block = function.body.blocks[0]
    lines = []
    for i, (argument, role) in enumerate(zip(block.args, roles, strict=True)):
        names[argument] = f"a{i}"
        lines.append(f"in a{i} {role} {argument.type}")

    def emit(op: Operation, depth: int) -> None:
        operands = ",".join(names.get(v, "?") for v in op.operands)
        nested = []
        for region in op.regions:
            for block in region.blocks:
                for argument in block.args:
                    names[argument] = f"b{len(names)}"
                nested.append(([names[a] + ":" + str(a.type) for a in block.args], block))
        for result in op.results:
            names[result] = f"v{len(names)}"
        results = ",".join(f"{names[r]}:{r.type}" for r in op.results)
        lines.append(f"{'  ' * depth}{results} = {ir.op_name(op)}({operands}) {_attributes(op)}")
        for arguments, block in nested:
            lines.append(f"{'  ' * (depth + 1)}^({', '.join(arguments)})")
            for inner in block.ops:
                emit(inner, depth + 2)

    for op in block.ops:
        emit(op, 0)
    return "\n".join(lines) + "\n"


def signature(function: Operation, roles: Sequence[str]) -> str:
    return hashlib.sha256(canonical(function, roles).encode()).hexdigest()


# ---- the partition ---------------------------------------------------------------------------------


@dataclass
class Partition:
    """One program's sections, over the module parsed from its received text."""

    program: str
    granularity: str  # the one used: block, op or cut
    module: ModuleOp
    kinds: list[str]  # the bundle argument kind of each function argument
    sections: list[Section]
    totals: dict[str, int]  # ops, contractions, macs, work over the program's top-level ops
    text: str = field(repr=False, default="")  # the received text the module was parsed from
    names: list[str] = field(default_factory=list)  # the bundle argument name of each function argument
    _ops: list[Operation] = field(repr=False, default_factory=list)
    _defs: dict[Any, Ref] = field(repr=False, default_factory=dict)
    _users: dict[Ref, set[int]] = field(repr=False, default_factory=dict)
    _cheap: list[bool] = field(repr=False, default_factory=list)

    def value_type(self, ref: Ref) -> Any:
        block = ir.entry_function(self.module).body.blocks[0]
        return block.args[ref[1]].type if ref[0] == ARGUMENT else self._ops[ref[0]].results[ref[1]].type

    def boundary_graph(self) -> dict[str, Any]:
        """Index every section's SSA endpoints, including function returns and fan-out."""
        owner = {}
        for section in self.sections:
            for op in section.ops:
                if op in owner:
                    raise ValueError(f"{self.program}: operation {op} belongs to more than one section")
                owner[op] = section
        expected = {i for i, cheap in enumerate(self._cheap[:-1]) if not cheap}
        if set(owner) != expected:
            raise ValueError(f"{self.program}: sections do not partition the non-cheap operations")

        inputs = {(s.index, ref): index for s in self.sections for index, ref in enumerate(s.inputs)}
        outputs = {(s.index, ref): index for s in self.sections for index, ref in enumerate(s.outputs)}
        returned = [self._defs[value] for value in self._ops[-1].operands]
        return_ports: dict[Ref, list[int]] = {}
        for i, ref in enumerate(returned):
            return_ports.setdefault(ref, []).append(i)
        used, produced = set(), set()
        edges = []
        for ref, readers in self._users.items():
            producer = owner.get(ref[0])
            consumers = {owner[i].index: owner[i] for i in readers if i in owner and owner[i] is not producer}
            results = return_ports.get(ref, [])
            if not consumers and not results:
                continue
            if producer is None and ref[0] != ARGUMENT:
                # Cheap definitions are cloned by the section extractor. A direct
                # return of a cheap value stays in the phase's host glue.
                if results:
                    edges.append({"value": list(ref), "type": str(self.value_type(ref)), "producer": {"rematerialized": True},
                                  "consumers": [], "returns": results})
                continue
            source = {"argument": ref[1]}
            if producer is not None:
                key = producer.index, ref
                if key not in outputs:
                    raise ValueError(f"{self.program}: section {producer.label} omits live result {ref}")
                produced.add(key)
                source = {"section": producer.index, "port": outputs[key]}
            destinations = []
            for i in sorted(consumers):
                key = i, ref
                if key not in inputs:
                    raise ValueError(f"{self.program}: section {consumers[i].label} omits live input {ref}")
                used.add(key)
                destinations.append({"section": i, "port": inputs[key]})
            edges.append({"value": list(ref), "type": str(self.value_type(ref)), "producer": source,
                          "consumers": destinations, "returns": results})
        if used != set(inputs):
            raise ValueError(f"{self.program}: section has a boundary input with no SSA use")
        if produced != set(outputs):
            raise ValueError(f"{self.program}: section has a boundary result with no external SSA use")
        return {"program": self.program, "granularity": self.granularity,
                "sections": [s.describe() | {"operation_indices": s.ops} for s in self.sections], "edges": edges}

    def describe_ref(self, ref: Ref) -> dict[str, Any]:
        """Where a value comes from: an argument, or an op (with its region id and section)."""
        if ref[0] == ARGUMENT:
            return {"argument": ref[1], "kind": self.kinds[ref[1]]}
        op = self._ops[ref[0]]
        owner = next((s.name for s in self.sections if ref[0] in s.ops), None)
        return {"op": ref[0], "result": ref[1], "region": getattr(op.attributes.get("prov.region_id"), "data", None),
                "section": owner}  # fmt: skip

    def section_program(self, section: Section) -> tuple[str, list[int]]:
        """``section`` as a standalone ``forward``: its text and the original conversion marks, renumbered."""
        module, _, _, conversions = self._extract(section.ops)
        return ir.print_generic(module), conversions

    def stitched(self, indices: Iterable[int]) -> tuple[str, list[Ref], list[Ref], list[int]]:
        """The sections ``indices`` in model order as one ``forward``: an input another of them computes is
        wired through; any other is an argument. Text, inputs, outputs and conversion marks."""
        ops = sorted(op for i in set(indices) for op in self.sections[i].ops)
        module, inputs, outputs, conversions = self._extract(ops)
        return ir.print_generic(module), inputs, outputs, conversions

    def _extract(self, ops: list[int]) -> tuple[ModuleOp, list[Ref], list[Ref], list[int]]:
        chosen = set(ops)
        inputs = self._inputs(ops)
        outputs = [(j, r) for j in ops for r in range(len(self._ops[j].results))
                   if any(u not in chosen for u in self._users.get((j, r), ()))]  # fmt: skip
        block = Block(arg_types=[self.value_type(ref) for ref in inputs])
        mapper: dict[Any, Any] = {}
        for ref, argument in zip(inputs, block.args, strict=True):
            mapper[self._value(ref)] = argument

        def materialize(op: Operation) -> None:  # cheap producers first, cloned once per program
            for inner in op.walk():
                for operand in inner.operands:
                    ref = self._defs.get(operand)
                    if ref and ref[0] != ARGUMENT and self._cheap[ref[0]] and operand not in mapper:
                        materialize(self._ops[ref[0]])
                        block.add_op(self._ops[ref[0]].clone(mapper))

        for j in ops:
            materialize(self._ops[j])
            block.add_op(self._ops[j].clone(mapper))
        block.add_op(func.ReturnOp(*[mapper[self._value(ref)] for ref in outputs]))
        function = func.FuncOp("forward", ([self.value_type(r) for r in inputs], [self.value_type(r) for r in outputs]),
                               Region(block))  # fmt: skip
        conversions = []
        for op in function.walk():
            if "prov.int8_conversion" in op.attributes:
                conversions.append(int(op.attributes["prov.int8_conversion"].value.data))
                op.attributes["prov.int8_conversion"] = IntegerAttr(len(conversions) - 1, i64)
        return ModuleOp([function]), inputs, outputs, conversions

    def _value(self, ref: Ref) -> Any:
        block = ir.entry_function(self.module).body.blocks[0]
        return block.args[ref[1]] if ref[0] == ARGUMENT else self._ops[ref[0]].results[ref[1]]

    def _inputs(self, ops: list[int]) -> list[Ref]:
        chosen, found = set(ops), {}
        for j in ops:
            for inner in self._ops[j].walk():
                for operand in inner.operands:
                    ref = self._defs.get(operand)
                    if ref is None or ref[0] in chosen or (ref[0] != ARGUMENT and self._cheap[ref[0]]):
                        continue
                    found.setdefault(ref, None)
        return list(found)

    def _role(self, ref: Ref) -> str:
        return "state" if ref[0] == ARGUMENT and self.kinds[ref[1]] in STATE_KINDS else "activation"


def _index(function: Operation) -> tuple[list[Operation], dict[Any, Ref], dict[Ref, set[int]], list[bool]]:
    """Top-level ops (the return last), value definitions, the top-level readers of each value, cheap ops."""
    block = function.body.blocks[0]
    ops = list(block.ops)
    defs: dict[Any, Ref] = {argument: (ARGUMENT, i) for i, argument in enumerate(block.args)}
    for j, op in enumerate(ops):
        for r, result in enumerate(op.results):
            defs[result] = (j, r)
    users: dict[Ref, set[int]] = {}
    for j, op in enumerate(ops):
        for inner in op.walk():
            for operand in inner.operands:
                if (ref := defs.get(operand)) is not None:
                    users.setdefault(ref, set()).add(j)
    cheap = []
    for op in ops:
        sources = [defs.get(v) for v in op.operands]
        cheap.append(op.name in _CHEAP or (op.name in _CHEAP_OF_CHEAP and all(
            s is not None and s[0] != ARGUMENT and cheap[s[0]] for s in sources)))  # fmt: skip
    return ops, defs, users, cheap


def _block_runs(ops, compute, users, contracting) -> list[tuple[str, bool, list[int]]]:
    """Runs of consecutive compute ops sharing a block key (module docstring, ``block``)."""
    end = len(ops) - 1  # the return
    keys: dict[int, tuple[int, str, bool] | None] = {}  # op -> (index of the attributed op, key, indexed)
    for j in reversed(compute):
        if (own := _fqn(ops[j])) is not None:
            keys[j] = (j, *block_key(own))
            continue
        readers = {u for r in range(len(ops[j].results)) for u in users.get((j, r), ())}
        reached = [keys[u] for u in readers if u != end and keys.get(u) is not None]
        keys[j] = min(reached) if reached else (end, OUTPUT, False) if readers else None  # None: nothing reads it
    # An unattributed op keeps its reader's key only where that continues into the reader's run: one computed
    # ahead of its reader (a mask, a table) or read by nothing joins the ops around it instead.
    resolved: dict[int, tuple[str, bool] | None] = {}
    following: tuple[str, bool] | None = None
    for j in reversed(compute):
        key = keys[j]
        attributed = key is not None and key[0] == j
        keep = key is not None and (attributed or following is None or key[1:] == following)
        resolved[j] = key[1:] if keep else None
        following = resolved[j] or following
    previous = next((resolved[j] for j in compute if resolved[j]), (OUTPUT, False))  # leading ops: the first run's
    for j in compute:
        previous = resolved[j] = resolved[j] or previous
    runs: list[tuple[str, bool, list[int]]] = []
    for j in compute:
        key, indexed = resolved[j]
        if runs and runs[-1][0] == key:
            runs[-1][2].append(j)
        else:
            runs.append((key, indexed, [j]))
    merged: list[tuple[str, bool, list[int]]] = []
    for key, indexed, members in runs:
        if merged and not indexed and not merged[-1][1] and not any(contracting[j] for j in members):
            merged[-1] = (f"{merged[-1][0]}+{key}", False, merged[-1][2] + members)
        else:
            merged.append((key, indexed, members))
    return merged


def _op_runs(ops, compute, users, defs, contracting) -> list[tuple[str, bool, list[int]]]:
    """One section per contraction: its prologue and its epilogue (module docstring, ``op``).

    The prologue of a contraction is every op after the previous contraction all of whose readers
    are in the prologue already (the im2col layout, the weights' layout), through the int8
    conversion that feeds it and no further; in a float program it reaches back to the previous
    contraction. Every other op is the epilogue of the latest contraction before it.
    """
    if not compute:
        return []
    holding = [j for j in compute if contracting[j]]
    if not holding:
        return [(OUTPUT, False, list(compute))]
    anchor: dict[int, int] = {}
    previous = -1
    for c in holding:
        prologue, blocked = {c}, set()
        for j in reversed([k for k in compute if previous < k < c]):
            readers = {u for r in range(len(ops[j].results)) for u in users.get((j, r), ())}
            if readers and readers <= prologue and j not in blocked:
                prologue.add(j)
                anchor[j] = c
                if "prov.int8_conversion" in ops[j].attributes:  # the conversion starts the section
                    blocked |= {defs[v][0] for v in ops[j].operands if v in defs}
                    blocked |= {k for k in compute if previous < k < j}
        anchor[c], previous = c, c
    runs: dict[int, list[int]] = {c: [] for c in holding}
    latest = holding[0]
    for j in compute:
        if contracting[j]:
            latest = j
        runs[anchor.get(j, latest)].append(j)
    return [(_contraction_name(ops, c), True, members) for c, members in runs.items()]


def _contraction_name(ops, anchor: int) -> str:
    if anchor < 0:
        return OUTPUT
    region = getattr(ops[anchor].attributes.get("prov.region_id"), "data", None)
    return region or f"contraction_{anchor}"


def _cut_runs(ops, compute, users, defs, contracting) -> list[tuple[str, bool, list[int]]]:
    """Cut where the fewest non-constant values are live, then fold contraction-free pieces backwards.

    A value live across more than half the program (a decoder's mask and rotary tables, read by every
    layer) is a broadcast, not dataflow between neighbours: it does not count toward the width.
    """
    if not compute:
        return []
    change = [0] * (len(compute) + 1)  # live[p]: values defined before compute[p] and read at or after it
    for p, j in enumerate(compute):
        for r in range(len(ops[j].results)):
            readers = users.get((j, r))
            if readers:  # live at every boundary p+1..q, compute[q] being the last top-level op at or before a reader
                q = bisect.bisect_right(compute, max(readers)) - 1
                if p < q and q - p <= len(compute) // 2:
                    change[p + 1] += 1
                    change[q + 1] -= 1
    live = list(itertools.accumulate(change))
    holding = [p for p, j in enumerate(compute) if contracting[j]]
    if len(holding) < 2:
        return [("cut_0", True, list(compute))]
    width = min(live[p] for p in range(holding[0] + 1, holding[-1] + 1))
    pieces: list[list[int]] = [[]]
    for p, j in enumerate(compute):
        if p and live[p] <= width and pieces[-1]:
            pieces.append([])
        pieces[-1].append(j)
    runs: list[list[int]] = []
    carried: list[int] = []  # a contraction-free piece ending in an int8 conversion starts the next section
    for k, piece in enumerate(pieces):
        piece = carried + piece
        carried = []
        if not any(contracting[j] for j in piece):
            if k + 1 < len(pieces) and any("prov.int8_conversion" in ops[j].attributes for j in piece):
                carried = piece
            elif runs:
                runs[-1] += piece
            else:
                carried = piece
        elif runs and not any(contracting[j] for j in runs[-1]):
            runs[-1] += piece
        else:
            runs.append(piece)
    if carried and runs:
        runs[-1] += carried
    elif carried:
        runs.append(carried)
    return [(f"cut_{i}", True, run) for i, run in enumerate(runs)]


def partition(program: Any, granularity: str = "auto", *, text: str | None = None, kinds: Sequence[str] | None = None,
              names: Sequence[str] | None = None, name: str | None = None) -> Partition:  # fmt: skip
    """Cut a prepared program (a ``FrontendProgram``) into sections and sign each (module docstring).

    ``text``, ``kinds``, ``names`` and ``name`` give a received program and its arguments without a bundle.
    """
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity {granularity!r} is not one of {GRANULARITIES}")
    if program is not None:
        text, name = program.received_text, program.name
        kinds = [a.kind for a in program.program.arguments]
        names = [a.name for a in program.program.arguments]
    module = ir.parse(text)
    function = ir.entry_function(module)
    ops, defs, users, cheap = _index(function)
    count = len(function.body.blocks[0].args)
    kinds = list(kinds or ["input"] * count)
    names = list(names or [f"arg{i}" for i in range(count)])
    compute = [j for j, op in enumerate(ops[:-1]) if not cheap[j]]
    contracting = {j: contraction(ops[j]) for j in compute}
    chosen = granularity
    if granularity in ("auto", "block"):
        runs = _block_runs(ops, compute, users, contracting)
        chosen = "block"
        if granularity == "auto" and (len(runs) < 2 or not any(_fqn(ops[j]) for j in compute)):
            runs, chosen = _cut_runs(ops, compute, users, defs, contracting), "cut"
    elif granularity == "op":
        runs = _op_runs(ops, compute, users, defs, contracting)
    else:
        runs = _cut_runs(ops, compute, users, defs, contracting)
    seen: dict[str, int] = {}
    found = Partition(name, chosen, module, kinds, [], {}, text, names, ops, defs, users, cheap)
    for index, (key, _, members) in enumerate(runs):
        seen[key] = seen.get(key, 0) + 1
        section = Section(name, index, key if seen[key] == 1 else f"{key}#{seen[key]}", members)
        module_, section.inputs, section.outputs, section.conversions = found._extract(members)
        section.roles = [found._role(ref) for ref in section.inputs]
        section.signature = signature(ir.entry_function(module_), section.roles)
        section.contractions = sum(contracting[j] for j in members)
        section.macs = sum(macs(ops[j]) for j in members if contracting[j])
        section.work = section.macs + sum(_elements(ops[j]) for j in members
                                          if not contracting[j] and ops[j].name not in _VIEWS)  # fmt: skip
        found.sections.append(section)
    found.totals = {"ops": len(compute), "contractions": sum(contracting.values()),
                    "macs": sum(s.macs for s in found.sections), "work": sum(s.work for s in found.sections)}  # fmt: skip
    return found


def unique(sections: Iterable[Section]) -> list[Group]:
    """One group per signature, in order of first occurrence, with program-unique names."""
    groups: dict[str, Group] = {}
    for section in sections:
        groups.setdefault(section.signature, Group(section.signature, [])).sections.append(section)
    return list(groups.values())


def coverage(groups: Sequence[Group], totals: dict[str, int], counted: Iterable[str] | None = None) -> dict[str, Any]:
    """What one occurrence of each group executes, and what the groups ``counted`` (default all) represent
    with their multiplicity, as fractions of ``totals`` (summed over programs)."""
    counted = set(counted) if counted is not None else {g.signature for g in groups}
    once = {k: sum(getattr(g.sections[0], k) if k != "ops" else len(g.sections[0].ops) for g in groups)
            for k in ("ops", "macs", "work")}  # fmt: skip
    represented = {k: sum((getattr(s, k) if k != "ops" else len(s.ops)) for g in groups if g.signature in counted
                          for s in g.sections) for k in ("ops", "macs", "work")}  # fmt: skip

    def fraction(part: int, whole: int) -> float | None:
        return round(part / whole, 6) if whole else None

    return {"executed": {k: fraction(v, totals[k]) for k, v in once.items()},
            "represented": {k: fraction(v, totals[k]) for k, v in represented.items()},
            "projected_saving": fraction(totals["work"] - once["work"], totals["work"])}  # fmt: skip


__all__ = ["ARGUMENT", "GRANULARITIES", "Group", "OUTPUT", "Partition", "Ref", "Section", "block_key", "canonical",
           "constant_class", "contraction", "coverage", "macs", "partition", "signature", "unique"]
