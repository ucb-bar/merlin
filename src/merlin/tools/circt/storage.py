"""Memories: depth, word width, banks and capacity of every ``seq.firmem`` below the top.

Memories of one module that share a name stem (``banks_0``, ``banks_1``, ...) and a shape are
banks of one store. The stem drops every trailing index, because Chisel names the copies of
``Seq.fill(n)(SyncReadMem(...))`` ``subs_0``, ``subs_0_1``, ``subs_0_2``, ... Capacity counts every
instance of the module.

Memories of one store whose ports take the same address values, and whose writes the same enable,
are slices of one word laid side by side, not separate banks: every write lands at one address in
all of them, so a row is their widths together. ``width`` is the word width, ``slices`` the number
of memories that hold it, and ``banks`` the independently written arrays of one instance. Reads
may enable the slices separately (a half-word read) and still address them together.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from math import prod

from merlin.common.text import trailing_indices
from merlin.tools.circt.facts import Fact
from merlin.tools.circt.ir import Design, int_attr, op_name, source_refs, text_attr, width as value_width
from merlin.tools.circt.sources import Sources

_PORTS = {"seq.firmem.read_port": "read", "seq.firmem.write_port": "write", "seq.firmem.read_write_port": "read_write"}


def stem(name: str) -> str:
    return trailing_indices(name)[0]


def _shape(type_):
    text = str(type_)
    if not text.startswith("!seq.firmem<") or not text.endswith(">"):
        raise ValueError(f"expected a seq.firmem type, got {text}")
    dimensions, mask_tag, mask = text[len("!seq.firmem<"):-1].partition(", mask ")
    depth, width = dimensions.split(" x ", 1)
    return int(depth), int(width), int(mask) if mask_tag else None


def _addressing(ports) -> tuple | None:
    """The address of every port and the enable of every write, as value identities, or None.

    Two memories with equal addressing are written together at one address. A memory that is never
    written has no addressing, so it is never taken for a slice of another.
    """
    kinds = [_PORTS[op_name(p)] for p in ports]
    if all(kind == "read" for kind in kinds):
        return None
    return tuple(sorted((kind, id(p.operands[1]), id(p.operands[3]) if kind != "read" else 0)
                        for kind, p in zip(kinds, ports)))


def _words(mems, ports) -> list[list]:
    """``mems`` partitioned into words: memories that share their addressing, in IR order.

    When the words do not all hold the same number of memories, each memory is its own word.
    """
    words: dict = {}
    for index, mem in enumerate(mems):
        key = _addressing(ports[mem])
        words.setdefault(key if key is not None else index, []).append(mem)
    groups = list(words.values())
    if len({len(group) for group in groups}) != 1:
        return [[mem] for mem in mems]
    return groups


def register_arrays(design: Design, selectors: list[str]) -> list[Fact]:
    """Recover complete, uniform register arrays explicitly selected by instance and stem."""
    facts = []
    for selector in selectors:
        instance, _, name = selector.rpartition(":")
        if instance not in design.module_at or not name:
            raise ValueError(f"invalid register array selector {selector!r}")
        module = design.modules[design.module_at[instance]]
        registers = {}
        for operation in module.ops("seq.firreg"):
            base, indices = trailing_indices(text_attr(operation, "name") or "")
            if base == name and indices:
                key = tuple(indices)
                if key in registers:
                    raise ValueError(f"{selector}: duplicate register index {key}")
                registers[key] = operation
        lengths = {len(key) for key in registers}
        widths = {value_width(op.results[0]) for op in registers.values()}
        if len(lengths) != 1 or len(widths) != 1 or None in widths:
            raise ValueError(f"{selector}: expected a uniform indexed integer register array")
        axes = list(zip(*registers))
        shape = [max(axis) + 1 for axis in axes]
        if len(registers) != prod(shape):
            raise ValueError(f"{selector}: incomplete register index grid")
        bits, = widths
        corners = product(*[(0,) if n == 1 else (0, n - 1) for n in shape])
        evidence = tuple(design.evidence(module.name, registers[key], instance) for key in corners)
        facts.append(Fact(f"register_array.{instance.replace('/', '.')}.{name}", "register_array",
                          f"{selector} holds {' x '.join(map(str, shape))} registers of {bits} bits",
                          {"module": module.name, "instance": instance, "name": name,
                           "shape": shape, "element_bits": bits, "total_bits": len(registers) * bits}, evidence))
    return facts


def extract(design: Design, sources: Sources) -> list[Fact]:
    facts = []
    for module_name, paths in design.paths.items():
        module = design.modules[module_name]
        groups = defaultdict(list)
        ports = defaultdict(list)
        for op in module.ops():
            if op_name(op) == "seq.firmem":
                depth, width, mask = _shape(op.results[0].type)
                groups[(stem(text_attr(op, "name") or "mem"), depth, width, mask)].append(op)
            elif op_name(op) in _PORTS:
                ports[op.operands[0].op].append(op)
        for (name, depth, width, mask), mems in groups.items():
            words = _words(mems, ports)
            first, slices = words[0], len(words[0])
            port_counts = defaultdict(int)
            for port in ports[first[0]]:
                port_counts[_PORTS[op_name(port)]] += 1
            word = width * slices
            bank_bytes = depth * word // 8
            total = bank_bytes * len(words) * len(paths)
            authored = sources.authored(source_refs(first[0].location))
            sliced = f" (each word {slices} memories of {width} bits at one address)" if slices > 1 else ""
            writes = [p for m in first for p in ports[m] if _PORTS[op_name(p)] != "read"]
            evidence = [*first, *writes] if slices > 1 else first
            facts.append(Fact(
                f"storage.{module_name}.{name}", "storage",
                f"{module_name}.{name}: {len(paths)} instance(s) x {len(words)} bank(s) x {depth} x {word} bits"
                f"{sliced} = {total} bytes",
                {"module": module_name, "memory": name, "instances": len(paths), "paths": paths[:8],
                 "banks": len(words), "slices": slices, "depth": depth, "width": word,
                 "mask_bits": mask * slices if mask else None,
                 "read_latency": int_attr(first[0], "readLatency"), "write_latency": int_attr(first[0], "writeLatency"),
                 "ports_per_bank": dict(port_counts), "bytes_per_bank": bank_bytes, "total_bytes": total,
                 "authored": bool(authored)},
                tuple(design.evidence(module_name, op, paths[0]) for op in evidence)))
    return sorted(facts, key=lambda f: -f.value["total_bytes"])
