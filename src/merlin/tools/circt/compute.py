"""Compute arrays: repeated units that multiply, their arrangement and operand widths.

A unit is a module containing ``comb.mul`` that is instantiated more than once. Instances whose
paths differ only in ``_<n>`` index suffixes form one array; Chisel names repeated instances
``x``, ``x_1``, ``x_2`` or by position (``pe_3_7``), so a missing suffix is index 0. The array
shape counts the distinct values of each index position.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from merlin.tools.circt.facts import Fact
from merlin.tools.circt.ir import Design, type_bits

_SUFFIX = re.compile(r"((?:_\d+)*)$")


def _split(path: str) -> tuple[str, list[list[int]]]:
    """``a/pe_3_7/mul`` -> (``a/pe/mul``, [[], [3, 7], []])."""
    stems, indices = [], []
    for part in path.split("/"):
        m = _SUFFIX.search(part)
        stems.append(part[: m.start()] or part)
        indices.append([int(x) for x in m.group(1).split("_")[1:]] if m.start() else [])
    return "/".join(stems), indices


def _shape(members: list[str]) -> list[int]:
    split = [_split(p)[1] for p in members]
    shape = []
    for position in range(len(split[0])):
        width = max(len(s[position]) for s in split)
        for k in range(width):
            values = {(s[position] + [0] * width)[k] for s in split}
            if len(values) > 1:
                shape.append(len(values))
    return shape


def extract(design: Design) -> list[Fact]:
    facts = []
    for module_name, paths in design.paths.items():
        module = design.modules[module_name]
        muls = list(module.ops("comb.mul"))
        if not muls or len(paths) < 2:
            continue
        arrays = defaultdict(list)
        for path in paths:
            arrays[_split(path)[0]].append(path)
        products = Counter(
            (tuple(type_bits(v.type) for v in op.operands), type_bits(op.results[0].type)) for op in muls)
        ports = [{"name": p.name, "direction": p.direction, "width": p.width}
                 for p in module.ports if p.width is not None and p.name not in ("reset",)]
        for shape_key, members in sorted(arrays.items()):
            shape = _shape(members)
            prefix = members[0].split("/")
            for p in members[1:]:
                parts = p.split("/")
                n = next((k for k, (a, b) in enumerate(zip(prefix, parts)) if a != b), min(len(prefix), len(parts)))
                prefix = prefix[:n]
            container = "/".join(prefix)
            multipliers = [{"operand_bits": list(ins), "result_bits": out, "per_unit": count}
                           for (ins, out), count in products.items()]
            dims = " x ".join(str(n) for n in shape) or str(len(members))
            facts.append(Fact(
                f"compute.{module_name}.{container.replace('/', '.')}", "compute",
                f"{module_name}: {len(members)} unit(s) ({dims}) under {container}, "
                + ", ".join(f"{'x'.join(map(str, m['operand_bits']))}->{m['result_bits']}" for m in multipliers),
                {"unit": module_name, "container": container, "count": len(members), "shape": shape,
                 "path_pattern": shape_key, "multipliers": multipliers, "unit_ports": ports},
                (design.evidence(module_name, muls[0], members[0]),)))
    return sorted(facts, key=lambda f: -f.value["count"])
