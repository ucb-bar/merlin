"""Memories: depth, width, banks and capacity of every ``seq.firmem`` below the top.

Memories of one module that share a name stem (``banks_0``, ``banks_1``, ...) and a shape are
banks of one store. Capacity counts every instance of the module.
"""

from __future__ import annotations

import re
from collections import defaultdict

from merlin.tools.circt.facts import Fact
from merlin.tools.circt.ir import Design, int_attr, op_name, source_refs, text_attr
from merlin.tools.circt.sources import Sources

_SHAPE = re.compile(r"!seq\.firmem<(\d+) x (\d+)(?:, mask (\d+))?>")
_PORTS = {"seq.firmem.read_port": "read", "seq.firmem.write_port": "write", "seq.firmem.read_write_port": "read_write"}


def extract(design: Design, sources: Sources) -> list[Fact]:
    facts = []
    for module_name, paths in design.paths.items():
        module = design.modules[module_name]
        groups = defaultdict(list)
        ports = defaultdict(lambda: defaultdict(int))
        for op in module.ops():
            if op_name(op) == "seq.firmem":
                depth, width, mask = _SHAPE.match(str(op.results[0].type)).groups()
                stem = re.sub(r"_\d+$", "", text_attr(op, "name") or "mem")
                groups[(stem, int(depth), int(width), int(mask) if mask else None)].append(op)
            elif op_name(op) in _PORTS:
                ports[op.operands[0].op][_PORTS[op_name(op)]] += 1
        for (stem, depth, width, mask), mems in groups.items():
            first = mems[0]
            port_counts = dict(ports[first])
            bank_bytes = depth * width // 8
            total = bank_bytes * len(mems) * len(paths)
            authored = sources.authored(source_refs(first.location))
            facts.append(Fact(
                f"storage.{module_name}.{stem}", "storage",
                f"{module_name}.{stem}: {len(paths)} instance(s) x {len(mems)} bank(s) x {depth} x {width} bits"
                f" = {total} bytes",
                {"module": module_name, "memory": stem, "instances": len(paths), "paths": paths[:8],
                 "banks": len(mems), "depth": depth, "width": width, "mask_bits": mask,
                 "read_latency": int_attr(first, "readLatency"), "write_latency": int_attr(first, "writeLatency"),
                 "ports_per_bank": port_counts, "bytes_per_bank": bank_bytes, "total_bytes": total,
                 "authored": bool(authored)},
                tuple(design.evidence(module_name, m, paths[0]) for m in mems[:1])))
    return sorted(facts, key=lambda f: -f.value["total_bytes"])
