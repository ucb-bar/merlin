"""Read generic CIRCT HW IR into modules, ports and instances, keeping every op's source location.

Generic parsing with xDSL follows merlin@2451b813:src/merlin/target/rtl/hw/graph.py.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from xdsl.context import Context
from xdsl.dialects.builtin import CallSiteLoc, FileLineColLoc, FusedLoc, IntegerAttr, IntegerType, NameLoc
from xdsl.ir import Attribute, BlockArgument, Operation, OpResult, SSAValue
from xdsl.parser import Parser
from xdsl.printer import Printer

from merlin.tools.circt.facts import Evidence, SourceRef


def op_name(op: Operation) -> str:
    named = op.attributes.get("op_name__")
    return named.data if named is not None else op.name


def attr(op: Operation, key: str) -> Attribute | None:
    value = op.properties.get(key)
    return value if value is not None else op.attributes.get(key)


def text_attr(op: Operation, key: str) -> str | None:
    value = attr(op, key)
    return getattr(value, "data", None) if value is not None else None


def int_attr(op: Operation, key: str) -> int | None:
    value = attr(op, key)
    return value.value.data if isinstance(value, IntegerAttr) else None


_ARRAY = re.compile(r"^!hw\.array<(\d+)x(.+)>$")


def type_bits(type_: Attribute) -> int | None:
    """Bit width of an integer or (nested) hw.array type."""
    if isinstance(type_, IntegerType):
        return type_.width.data
    text = str(type_)
    if text.startswith("i") and text[1:].isdigit():
        return int(text[1:])
    match = _ARRAY.match(text)
    if match:
        inner = type_bits(match.group(2))
        return None if inner is None else int(match.group(1)) * inner
    return None


def width(value: SSAValue) -> int | None:
    return value.type.width.data if isinstance(value.type, IntegerType) else None


def source_refs(loc: Attribute | None) -> tuple[SourceRef, ...]:
    """Flatten an MLIR location into its file/line/column references."""
    if isinstance(loc, FileLineColLoc):
        return (SourceRef(loc.filename.data, loc.line.data, loc.column.data),)
    if isinstance(loc, FusedLoc):
        return tuple(r for inner in loc.locations.data for r in source_refs(inner))
    if isinstance(loc, NameLoc):
        return source_refs(loc.child_loc)
    if isinstance(loc, CallSiteLoc):
        return source_refs(loc.callee) + source_refs(loc.caller)
    return ()


def _split_top(text: str) -> list[str]:
    """Split on commas that are not nested in <>, (), [] or {}."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        if c in "<([{":
            depth += 1
        elif c in ">)]}":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    if text[start:].strip():
        parts.append(text[start:])
    return [p.strip() for p in parts]


_PORT = re.compile(r"^(input|output|inout) (\S+) : (.+)$")


@dataclass(frozen=True)
class Port:
    name: str
    direction: str
    type: str
    rtl: tuple[SourceRef, ...]

    @property
    def width(self) -> int | None:
        return int(self.type[1:]) if re.fullmatch(r"i\d+", self.type) else None


@dataclass(frozen=True)
class Instance:
    name: str
    module: str
    parent: str
    op: Operation


class Module:
    def __init__(self, op: Operation):
        self.op = op
        self.name = text_attr(op, "sym_name")
        self.extern = op_name(op) != "hw.module"
        self.rtl = source_refs(op.location)

    @cached_property
    def ports(self) -> tuple[Port, ...]:
        signature = str(attr(self.op, "module_type"))
        inner = signature[signature.index("<") + 1 : signature.rindex(">")]
        args = list(self.op.regions[0].block.args) if self.op.regions and self.op.regions[0].blocks else []
        out_locs = list(attr(self.op, "result_locs").data) if attr(self.op, "result_locs") else []
        ports, n_in, n_out = [], 0, 0
        for entry in _split_top(inner):
            direction, name, type_ = _PORT.match(entry).groups()
            if direction == "output":
                rtl = source_refs(out_locs[n_out]) if n_out < len(out_locs) else ()
                n_out += 1
            else:
                rtl = source_refs(args[n_in].location) if n_in < len(args) else ()
                n_in += 1
            ports.append(Port(name.strip('"'), direction, type_, rtl))
        return tuple(ports)

    @cached_property
    def inputs(self) -> tuple[Port, ...]:
        return tuple(p for p in self.ports if p.direction != "output")

    def ops(self, name: str | None = None):
        if self.extern:
            return
        for op in self.op.regions[0].block.walk():
            if name is None or op_name(op) == name:
                yield op

    def port_of(self, value: SSAValue) -> Port | None:
        """The input port a block argument of this module stands for."""
        if isinstance(value, BlockArgument) and value.owner.parent_op() is self.op:
            return self.inputs[value.index]
        return None


def _drop_hw_parameters(text: str) -> str:
    """Empty ``parameters = [...]`` lists holding ``#hw.param`` attributes.

    xDSL cannot parse CIRCT's parameter attributes (``#hw.param.decl<"W": ui32> : ui32``). Module
    parameters only configure external blackboxes here and no fact reads them.
    """
    key, out, i = "parameters = [", [], 0
    while (start := text.find(key, i)) >= 0:
        j, depth, quoted = start + len(key), 1, False
        while depth:
            c = text[j]
            if quoted:
                if c == "\\":
                    j += 1
                elif c == '"':
                    quoted = False
            elif c == '"':
                quoted = True
            elif c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
            j += 1
        body = text[start + len(key) : j - 1]
        out.append(text[i:start])
        out.append("parameters = []" if "#hw.param" in body else text[start:j])
        i = j
    out.append(text[i:])
    return "".join(out)


class Design:
    def __init__(self, modules: dict[str, Module], top: str):
        if top not in modules:
            raise KeyError(f"top module {top!r} not in IR")
        self.modules, self.top = modules, top

    @classmethod
    def load(cls, path: Path, top: str) -> Design:
        text = _drop_hw_parameters(Path(path).read_text())
        root = Parser(Context(allow_unregistered=True), text, str(path)).parse_module()
        modules = {}
        for op in root.walk():
            if op_name(op) in ("hw.module", "hw.module.extern"):
                module = Module(op)
                modules[module.name] = module
        return cls(modules, top)

    def instances(self, module: str) -> list[Instance]:
        return [
            Instance(text_attr(op, "instanceName"), attr(op, "moduleName").string_value(), module, op)
            for op in self.modules[module].ops("hw.instance")
        ]

    @cached_property
    def module_at(self) -> dict[str, str]:
        """The module instantiated at each instance path."""
        return {path: module for module, paths in self.paths.items() for path in paths}

    @cached_property
    def paths(self) -> dict[str, list[str]]:
        """Every instance path of each module reachable from the top, e.g. ``Top/ctrl/queue``."""
        found: dict[str, list[str]] = {}
        stack = [(self.top, self.top)]
        while stack:
            module, path = stack.pop()
            found.setdefault(module, []).append(path)
            for inst in reversed(self.instances(module)):
                stack.append((inst.module, f"{path}/{inst.name}"))
        return found

    def evidence(self, module: str, op: Operation, instance: str = "") -> Evidence:
        return Evidence(module, ir_text(op), source_refs(op.location), instance)


def ir_text(op: Operation) -> str:
    """The op in generic form without its location or nested regions."""
    if op.regions:
        return f'"{op_name(op)}" @{text_attr(op, "sym_name") or ""}'
    buffer = io.StringIO()
    Printer(stream=buffer).print_op(op)
    return buffer.getvalue().strip()


def constant(value: SSAValue) -> int | None:
    """The unsigned value of an ``hw.constant`` result."""
    if isinstance(value, OpResult) and op_name(value.op) == "hw.constant":
        raw = int_attr(value.op, "value")
        bits = width(value)
        if raw is None or bits is None:
            return None
        return raw & ((1 << bits) - 1)
    return None


def bit_slice(value: SSAValue) -> tuple[SSAValue, int, int | None]:
    """Follow ``comb.extract`` chains: the base value, the low bit and the width read from it."""
    low, bits = 0, width(value)
    while isinstance(value, OpResult) and op_name(value.op) == "comb.extract":
        low += int_attr(value.op, "lowBit") or 0
        value = value.op.operands[0]
    return value, low, bits


def value_name(module: Module, value: SSAValue) -> str:
    port = module.port_of(value)
    if port is not None:
        return port.name
    if isinstance(value, OpResult):
        if op_name(value.op) == "hw.instance":
            names = attr(value.op, "resultNames")
            return f"{text_attr(value.op, 'instanceName')}.{names.data[value.index].data}"
        hint = text_attr(value.op, "sv.namehint") or text_attr(value.op, "name")
        if hint:
            return hint
        return f"%{op_name(value.op)}"
    return "%arg"
