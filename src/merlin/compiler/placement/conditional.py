"""Place single-execution SCF branch computations through ordinary compiler discovery."""

from collections import defaultdict

from xdsl.dialects.scf import IfOp

from merlin.compiler.discovery.contraction import dispatch_candidates
from merlin.compiler.discovery.elementwise import regions as elementwise_regions
from merlin.compiler.frontend import ir
from merlin.compiler.interface.materialize import outline
from merlin.contracts.isa.policy import forbidden, instruction_uses


def place_branches(module, designs, plan, kinds, *, supports_region=None):
    """Choose exact regions locally; dispatches never cross a control-flow edge."""
    entry = ir.entry_function(module)
    by_name = {design.name: design for design in designs}
    order = [by_name[name] for name in plan.get("units", by_name)]
    largest = plan.get("prefer", "largest") == "largest"
    placed = []

    def walk(block, path):
        for index, op in enumerate(tuple(block.ops)):
            if not isinstance(op, IfOp):
                continue
            for branch, region in enumerate(op.regions):
                if len(region.blocks) == 1:
                    child = region.block
                    scope = (*path, index, branch)
                    walk(child, scope)
                    admit(child, scope)

    def admit(block, path):
        ops = tuple(block.ops)
        menus = defaultdict(list)
        for design in order:
            products = dispatch_candidates(design, ops, limit=256, regions_only=True)["regions"]
            scalar = elementwise_regions(design, ops)
            prohibited = forbidden(design)
            options = [row for row in (*products, *scalar) if ("retain" not in row["parameters"]
                       and prohibited.keys().isdisjoint(instruction_uses(design, row["mapping"], row["exit"]))
                       and (supports_region is None or supports_region(row)))]
            for row in sorted(options, key=lambda row: len(row["ops"]), reverse=largest):
                root = row["ops"][-1] if "elementwise" in row["parameters"] else row["ops"][0]
                menus[root].append((design.name, row))
        selected, used = [], set()
        for index, choices in sorted(menus.items()):
            for unit, row in choices:
                members = row["ops"]
                if not used.isdisjoint(members):
                    continue
                site = "/".join(str(part) for part in (*path, index))
                selected.append((unit, row, [site]))
                used.update(members)
                placed.append({"site": site, "unit": unit, "mapping": row["mapping"], "exit": row["exit"],
                               "members": [list((*path, member)) for member in members]})
                break
        if selected:
            outline(entry, selected, kinds, module=module, block=block)

    walk(entry.body.block, ())
    return placed
