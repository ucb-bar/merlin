"""Replay decoded lane instructions on sparse architectural registers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from merlin.contracts.hardware.divergence import Warp
from merlin.contracts.hardware.families import read_family
from merlin.contracts.hardware.lanes import Activity
from merlin.contracts.indexed import Equation
from merlin.contracts.isa.encoding import decode, encode
from merlin.contracts.isa.exchange import Exchange
from merlin.contracts.isa.lane_ops import LaneBinding, RegisterPorts
from merlin.contracts.isa.policy import form_restrictions, require_form
from merlin.contracts.kernels import kernels
from merlin.contracts.model import Design

Register = tuple[str, int]
Values = tuple[int | None, ...]


@dataclass(frozen=True)
class LaneUpdate:
    instruction: str
    activity: Activity
    reads: tuple[Register, ...]
    destination: Register | None
    values: Values


def warp_of(design: Design) -> Warp:
    """Avoid guessing a warp width for a component with more than one SIMT engine."""
    families = design.software.get("dataflow", {}).get("families", {})
    warps = [w for row in families.values() if isinstance(w := read_family(row), Warp)]
    if len(warps) != 1:
        raise ValueError("lane replay requires one selected SIMT engine")
    return warps[0]


@dataclass(frozen=True)
class FloatingLanes:
    ports: RegisterPorts
    equation: Equation

    def rounding(self, live: int | None) -> int:
        eq = self.equation
        policies = {eq.numerical_policy, *eq.input_policies}
        if (any(t.dtype != "float32" for t in (*eq.inputs, eq.output.tensor))
                or eq.op not in ("add", "sub", "mul", "fma")):
            raise ValueError("unsupported floating register equation")
        if policies == {"fp32_frm"} and eq.op == "fma":
            if type(live) is not int or live not in range(5):
                raise ValueError("dynamic FMA requires a live, legal rounding mode")
            return live
        if policies != {"fp32_rne"} or live is not None:
            raise ValueError("expected a static nearest-even policy without override")
        return 0

    def apply(self, args: tuple[int, ...], rounding: int) -> int:
        from merlin.tools.cca.fp import arith

        if any((raw & 0x7F800000) == 0x7F800000 for raw in args):
            raise ValueError("FP32 witnesses require finite active inputs")
        if self.equation.op == "fma":
            return arith("madd", 0, args[0], args[1], rounding, args[2])
        return arith(self.equation.op, 0, args[0], args[1], rounding)


class LaneRegisters:
    """An instruction reads the old register state and commits all active lanes at once."""

    def __init__(self, design: Design, initial: Mapping[Register, Values] | None = None):
        self.warp = warp_of(design)
        self.xlen: int = design.isa["xlen"]
        self.registers = dict(initial or {})
        self.modes = tuple(design.isa["instructions"])
        self.rules = dict(form_restrictions(design))
        self.bindings = {m["id"]: LaneBinding.read(m) for m in self.modes
                         if "lane_operation" in m and m.get("availability", "available") == "available"}
        self.exchanges = {m["id"]: (RegisterPorts.read(m), Exchange.read(m)) for m in self.modes
                          if "lane_exchange" in m and m.get("availability", "available") == "available"}

        modes = {m["id"]: m for m in self.modes}
        self.floating = {k.instruction: FloatingLanes(RegisterPorts.read(modes[k.instruction]), k.equation)
                         for k in kernels(design) if k.registers and k.equation.output.tensor.dtype == "float32"
                         and modes[k.instruction].get("availability", "available") == "available"}

    def step(self, word: int, mask: int, *, rounding: int | None = None) -> LaneUpdate:
        active = Activity(self.warp.width, mask)
        if not mask:
            raise ValueError("cannot issue with no active threads")
        name, fields = decode(self.modes, word)
        require_form(self.rules, name)
        encode(self.modes, name, fields)  # Reject out-of-domain register indices even if the raw bits decode.
        literal = None
        fp = self.floating.get(name)
        integer = self.bindings.get(name)
        exchange = self.exchanges.get(name)
        if fp:
            rm = fp.rounding(rounding)
            bits = 32
            ports = fp.ports
        elif exchange and rounding is None:
            ports, rule = exchange
            bits = self.xlen
            rule.check(self.warp.width, bits)
        elif integer and rounding is None:
            op = integer.rule
            literal = integer.literal(fields)
            bits = op.bits
            sources = (op.left, op.right) if literal is None else (op.left,)
            ports = RegisterPorts(sources, op.destination, integer.register_file, integer.hardwired_zero)
        else:
            raise ValueError(f"{name}: no available lane equation for this rounding policy")
        reads: list[Register] = []

        def address(key: str) -> Register | None:
            index = fields[key]
            return None if index == 0 and ports.hardwired_zero else (ports.register_file, index)

        def vector(key: str, *, read: bool) -> Values:
            reg = address(key)
            if reg is None:
                return (0,) * active.width
            if read:
                reads.append(reg)
            values = self.registers.get(reg, (None,) * active.width)
            if (len(values) != active.width or any(
                x is not None and (type(x) is not int or not 0 <= x < 1 << bits) for x in values
            )):
                raise ValueError(f"{name}: invalid {bits}-bit lanes at {reg}")
            return values

        inputs = [vector(key, read=True) for key in ports.sources]
        if literal is not None:
            inputs.append((literal,) * active.width)
        exchanged = exchange[1].apply(mask, inputs) if exchange else None
        dest = address(ports.destination)
        result = list(vector(ports.destination, read=False))
        for lane in range(active.width):
            if not mask & (1 << lane):
                continue
            args = tuple(column[lane] for column in inputs)
            values = tuple(x for x in args if x is not None)
            if len(values) != len(args):
                raise ValueError(f"{name}: uninitialized source at active lane {lane}")
            if fp:
                value = fp.apply(values, rm)
            elif exchanged is not None:
                value = exchanged[lane]
            else:
                assert integer is not None
                value = integer.rule.operation.evaluate(values[0], values[1], bits)
            if dest is not None:
                result[lane] = value
        if dest is not None:
            self.registers[dest] = tuple(result)
        return LaneUpdate(name, active, tuple(reads), dest, tuple(result))
