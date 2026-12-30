"""The instance tree below the top, each instance tied to the source line that creates it."""

from __future__ import annotations

from collections import defaultdict

from merlin.tools.circt.facts import Fact
from merlin.tools.circt.ir import Design, source_refs
from merlin.tools.circt.sources import Sources

COLLAPSE = 4  # siblings of one module beyond this count are shown as one node with a count


def _node(design: Design, sources: Sources, name: str, module: str, rtl: str | None, count: int = 1) -> dict:
    children = defaultdict(list)
    for inst in design.instances(module):
        children[inst.module].append(inst)
    nodes = []
    for child_module, insts in children.items():
        ref = next(iter(sources.authored(source_refs(insts[0].op.location))), None)
        where = str(ref) if ref else None
        if len(insts) > COLLAPSE:
            label = f"{insts[0].name} … {insts[-1].name}"
            nodes.append(_node(design, sources, label, child_module, where, len(insts)))
        else:
            nodes.extend(_node(design, sources, i.name, child_module, where) for i in insts)
    return {"instance": name, "module": module, "count": count, "rtl": rtl, "children": nodes}


def extract(design: Design, sources: Sources) -> list[Fact]:
    top = design.modules[design.top]
    ref = next(iter(sources.authored(top.rtl)), None)
    tree = _node(design, sources, design.top, design.top, str(ref) if ref else None)
    total = sum(len(p) for p in design.paths.values())
    summary = f"{design.top}: {len(design.paths)} modules, {total} instances"
    return [Fact("hierarchy", "hierarchy", summary, tree, (design.evidence(top.name, top.op, design.top),))]
