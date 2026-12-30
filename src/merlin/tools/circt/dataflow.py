"""Which bits of a command source each signal may carry, followed across the instance hierarchy.

A source is a set of ports at one instance, for example the RoCC command ports of an accelerator
top or the instruction input of a decoder. Every bit of every signal gets one of three states:
unknown (no source bit reaches it), one source bit ``(field, bit)``, or ``CONFLICT`` when
different source bits can reach it. Bits move unchanged through slicing, concatenation,
replication, multiplexers, masks, registers, arrays, memories and instance ports. Arithmetic
produces new values, so it carries nothing. The result is a may-carry analysis: a compare on a
carried bit tests that bit of the command in at least one execution.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from xdsl.ir import Operation, SSAValue

from merlin.tools.circt.ir import Design, Module, attr, constant, int_attr, op_name, type_bits

CONFLICT = ("conflict", -1)


@dataclass(frozen=True)
class Field:
    """One source port: ``instance`` path, port name and width."""

    instance: str
    port: str
    width: int

    def __str__(self) -> str:
        return f"{self.instance}:{self.port}"


def parse_sources(design: Design, specs: list[str]) -> list[Field]:
    """Resolve ``PATH:PORT`` or ``PATH:PREFIX*`` into source fields."""
    fields = []
    for spec in specs:
        path, _, port = spec.rpartition(":")
        if path not in design.module_at:
            raise KeyError(f"no instance at {path!r} (source {spec!r})")
        module = design.modules[design.module_at[path]]
        prefix = port[:-1] if port.endswith("*") else None
        chosen = [p for p in module.inputs if (p.name.startswith(prefix) if prefix is not None else p.name == port)]
        chosen = [p for p in chosen if p.width]
        if not chosen:
            raise KeyError(f"{spec!r} names no integer input port of {module.name}")
        fields.extend(Field(path, p.name, p.width) for p in chosen)
    return fields


Bits = tuple  # one entry per bit, LSB first: None, (field_index, bit) or CONFLICT


def _merge(a: Bits | None, b: Bits | None) -> Bits | None:
    if a is None:
        return b
    if b is None or a == b:
        return a
    return tuple(x if y is None or x == y else (y if x is None else CONFLICT) for x, y in zip(a, b))


def _known(bits: Bits | None) -> Bits | None:
    return bits if bits is not None and any(b is not None for b in bits) else None


def _segment(op: Operation, index: int) -> list[SSAValue]:
    """Operands of one segment of an op with ``operandSegmentSizes``."""
    sizes = attr(op, "operandSegmentSizes")
    sizes = list(sizes.get_values()) if sizes is not None else [1] * len(op.operands)
    start = sum(sizes[:index])
    return list(op.operands[start : start + sizes[index]])


class Flow:
    def __init__(self, design: Design, fields: list[Field]):
        self.design, self.fields = design, fields
        self.env: dict[str, dict[SSAValue, Bits]] = {}  # instance path -> value -> bits
        self.memories: dict[str, dict[Operation, Bits]] = {}
        self.outputs: dict[str, list[Bits | None]] = {}
        self._run()

    def bits(self, path: str, value: SSAValue) -> Bits | None:
        return self.env.get(path, {}).get(value)

    def contexts(self):
        """Each instance path that sees source bits, with its module, in path order so the first
        instance cited for a module does not depend on the order the worklist reached them."""
        for path in sorted(self.env):
            yield path, self.design.modules[self.design.module_at[path]]

    def _run(self) -> None:
        work = deque()
        for index, field in enumerate(self.fields):
            module = self.design.modules[self.design.module_at[field.instance]]
            arg = module.op.regions[0].block.args[[p.name for p in module.inputs].index(field.port)]
            env = self.env.setdefault(field.instance, {})
            env[arg] = _merge(env.get(arg), tuple((index, b) for b in range(field.width)))
            work.append(field.instance)
        queued = set(work)
        while work:
            path = work.popleft()
            queued.discard(path)
            for nxt in self._evaluate(path):
                if nxt not in queued:
                    queued.add(nxt)
                    work.append(nxt)

    def _set(self, env: dict, value: SSAValue, bits: Bits | None) -> bool:
        bits = _known(bits)
        if bits is None:
            return False
        merged = _merge(env.get(value), bits)
        if merged != env.get(value):
            env[value] = merged
            return True
        return False

    def _evaluate(self, path: str) -> set[str]:
        """Propagate within one instance until stable; return instances whose inputs changed."""
        module = self.design.modules[self.design.module_at[path]]
        env = self.env.setdefault(path, {})
        memories = self.memories.setdefault(path, {})
        changed_next: set[str] = set()
        changed = True
        while changed:
            changed = False
            for op in module.ops():
                name = op_name(op)
                if name == "hw.instance":
                    changed |= self._instance(path, env, op, changed_next)
                elif name == "hw.output":
                    outs = [env.get(v) for v in op.operands]
                    old = self.outputs.get(path)
                    new = outs if old is None else [_merge(a, b) for a, b in zip(old, outs)]
                    if new != old:
                        self.outputs[path] = new
                        if "/" in path:
                            changed_next.add(path.rsplit("/", 1)[0])
                elif name in ("seq.firmem.write_port", "seq.firmem.read_write_port"):
                    mem = op.operands[0].op
                    data = _segment(op, 4)
                    if data:
                        merged = _merge(memories.get(mem), _known(env.get(data[0])))
                        if merged != memories.get(mem):
                            memories[mem] = merged
                            changed = True
                    if name == "seq.firmem.read_write_port":
                        changed |= self._set(env, op.results[0], memories.get(mem))
                elif name == "seq.firmem.read_port":
                    changed |= self._set(env, op.results[0], memories.get(op.operands[0].op))
                elif op.results:
                    changed |= self._set(env, op.results[0], _transfer(op, env))
        return changed_next

    def _instance(self, path: str, env: dict, op: Operation, changed_next: set[str]) -> bool:
        child = f"{path}/{attr(op, 'instanceName').data}"
        child_module = self.design.modules[self.design.module_at[child]]
        changed = False
        if not child_module.extern:
            child_env = self.env.setdefault(child, {})
            args = child_module.op.regions[0].block.args
            for arg, operand in zip(args, op.operands):
                if self._set(child_env, arg, env.get(operand)):
                    changed_next.add(child)
        for result, bits in zip(op.results, self.outputs.get(child, [])):
            changed |= self._set(env, result, bits)
        return changed


def _transfer(op: Operation, env: dict) -> Bits | None:
    """Bits of an op's first result, given the bits of its operands."""
    name = op_name(op)
    ins = [env.get(v) for v in op.operands]
    if not any(b is not None for b in ins):
        return None
    out_bits = type_bits(op.results[0].type)
    if out_bits is None:
        return None

    def full(i: int) -> Bits:
        b = ins[i]
        return b if b is not None else (None,) * (type_bits(op.operands[i].type) or 0)

    if name == "comb.extract":
        low = int_attr(op, "lowBit") or 0
        return full(0)[low : low + out_bits]
    if name in ("comb.concat", "hw.array_create", "hw.array_concat"):
        return tuple(b for i in reversed(range(len(ins))) for b in full(i))
    if name == "comb.replicate":
        return full(0) * (out_bits // max(1, len(full(0))))
    if name == "comb.mux":
        return _merge(ins[1], ins[2])
    if name in ("seq.firreg", "hw.wire", "hw.bitcast"):
        return ins[0] if len(full(0)) == out_bits else None
    if name == "hw.array_get":
        array, step = full(0), out_bits
        result = None
        for k in range(0, len(array), step):
            result = _merge(result, _known(array[k : k + step]))
        return result
    if name in ("comb.and", "comb.or"):
        # A mask keeps the bits it lets through; merging two carried values keeps both.
        result = None
        for i, operand in enumerate(op.operands):
            mask = constant(operand)
            if mask is not None:
                keep = (lambda bit: (mask >> bit) & 1) if name == "comb.and" else (lambda bit: not (mask >> bit) & 1)
                others = [j for j in range(len(ins)) if j != i]
                if len(others) == 1:
                    carried = full(others[0])
                    return tuple(b if keep(k) else None for k, b in enumerate(carried))
        for b in ins:
            result = _merge(result, b)
        return result
    return None


# comb.icmp predicates: eq, ne, slt, sle, sgt, sge, ult, ule, ugt, uge
_RELATION = {0: "==", 1: "==", 2: "<", 3: "<=", 4: ">", 5: ">=", 6: "<", 7: "<=", 8: ">", 9: ">="}
_FLIPPED = {"==": "==", "<": ">", "<=": ">=", ">": "<", ">=": "<="}


def pattern(flow: Flow, path: str, module: Module, op: Operation):
    """A compare of carried bits against a constant: ``(field, mask, match, relation)``.

    ``mask`` and ``match`` place the compared bits and the constant in the source field. An
    inequality (``ne``) tests the same pattern as an equality. Ordered relations are kept only
    when the compared bits are one contiguous run, so the bound is a value of that run.
    """
    if op_name(op) != "comb.icmp" or int_attr(op, "predicate") not in _RELATION:
        return None
    relation = _RELATION[int_attr(op, "predicate")]
    a, b = op.operands
    if constant(b) is not None:
        value, const = a, constant(b)
    else:
        value, const, relation = b, constant(a), _FLIPPED[relation]
    if const is None or constant(value) is not None:
        return None
    bits = flow.bits(path, value)
    if bits is None or any(x is None or x == CONFLICT for x in bits):
        return None
    fields = {x[0] for x in bits}
    if len(fields) != 1:
        return None
    if relation != "==" and any(bits[k][1] != bits[0][1] + k for k in range(len(bits))):
        return None
    mask = match = 0
    for k, (_field, bit) in enumerate(bits):
        if (mask >> bit) & 1 and ((match >> bit) & 1) != ((const >> k) & 1):
            return None  # the same source bit compared against two different values
        mask |= 1 << bit
        match |= ((const >> k) & 1) << bit
    return fields.pop(), mask, match, relation
