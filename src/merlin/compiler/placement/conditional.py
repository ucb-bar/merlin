"""Place supported SCF computations through ordinary compiler discovery."""

from collections import defaultdict

from xdsl.dialects.scf import ForOp, IfOp

from merlin.compiler.discovery.contraction import dispatch_candidates, float_products
from merlin.compiler.discovery.elementwise import regions as elementwise_regions
from merlin.compiler.discovery.regions import linear_regions
from merlin.compiler.frontend import ir
from merlin.compiler.interface.materialize import contraction_boundary, outline
from merlin.compiler.normalize.canonical import eliminate_dead_block
from merlin.compiler.placement.loop import eligible_loop, removable_loop_setup
from merlin.compiler.placement.outlined import scalar_loop, supports_device_scope
from merlin.contracts.isa.policy import forbidden, instruction_uses


def place_branches(module, designs, plan, kinds, *, supports_region=None):
    """Choose exact regions locally; dispatches never cross a control-flow edge."""
    entry = ir.entry_function(module)
    by_name = {design.name: design for design in designs}
    order = [by_name[name] for name in plan.get("units", by_name)]
    largest = plan.get("prefer", "largest") == "largest"
    placed = []

    def walk(block, path, *, in_loop=False):
        for index, op in enumerate(tuple(block.ops)):
            loop = (isinstance(op, ForOp) and not in_loop
                    and ((plan.get("loops", False) and scalar_loop(op))
                         or (plan.get("tensor_loops", False) and eligible_loop(op) and not scalar_loop(op))))
            if not isinstance(op, IfOp) and not loop:
                continue
            for branch, region in enumerate(op.regions):
                if len(region.blocks) == 1:
                    child = region.block
                    scope = (*path, index, branch)
                    walk(child, scope, in_loop=in_loop or loop)
                    if in_loop or loop or plan.get("conditional", False):
                        admit(child, scope, in_loop=in_loop or loop)

    def admit(block, path, *, in_loop):
        ops = tuple(block.ops)
        menus = defaultdict(list)
        reports = {design.name: {"regions": dispatch_candidates(design, ops, limit=256, regions_only=True)["regions"],
                                 "float_products": () if in_loop else float_products(design, ops),
                                 "elementwise": () if in_loop else elementwise_regions(design, ops)}
                   for design in order}
        linear = {} if in_loop else linear_regions(order, ops, reports.values(), supports_region)
        for design in order:
            found = reports[design.name]
            prohibited = forbidden(design)
            candidates = (*found["regions"], *found["float_products"], *found["elementwise"], *linear.get(design.name, ()))
            options = [row for row in candidates if ("retain" not in row["parameters"]
                       and prohibited.keys().isdisjoint(instruction_uses(design, row["mapping"], row["exit"]))
                       and (supports_region is None or supports_region(row)))]
            for row in sorted(options, key=lambda row: len(row["ops"]), reverse=largest):
                if in_loop:
                    if row["parameters"] or len(row["ops"]) != 1:
                        continue
                    products, outputs, members = contraction_boundary(ops, row)
                    if len(products) != 1:
                        continue
                    inputs = [value for product in products for value in product[:3] if value is not None]
                    if not supports_device_scope(members[0], entry.body.block, inputs=inputs, results=outputs,
                                                 tensor_loops=plan.get("tensor_loops", False)):
                        continue
                root = row["ops"][-1 if "elementwise" in row["parameters"] or row.get("kind") == "region" else 0]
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
            outline(entry, selected, kinds, module=module, block=block, trace_origins=plan.get("trace_origins", False))
            if in_loop:
                eliminate_dead_block(block, lambda op: removable_loop_setup(op, ()))
            else:
                eliminate_dead_block(block)

    walk(entry.body.block, ())
    return placed
