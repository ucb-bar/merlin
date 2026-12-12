"""Typed interface for an explicitly bound, target-defined reduction instruction.

The source operation already calls the selected numerical contract. Ordinary
framework matrix products require a separate precision decision before export.
"""
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.rewriter import Rewriter

from merlin.common.digest import canonical_sha256
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError

SOURCE = "m2m_contract.tile"
TILE = "merlin_iface.tile"
PINS = ("unit", "mapping", "design_sha256", "contract_sha256")


def contract_digest(design, mapping):
    row = design.software["mappings"][mapping]
    reduction = design.numerics["reductions"][row["reduction"]]
    return canonical_sha256({
        "mapping": row, "reduction": reduction, "policy": design.reduction_policy(mapping),
        "isa": canonical_sha256(design.isa),
        "configuration": design.software["configuration"],
        "memory": {key: design.memory(row[key]) for key in ("operand_storage", "result_storage")},
        "formats": {role: design.numerics["formats"][reduction[role]]
                    for role in ("operand", "partial_sum", "accumulator", "result")},
        "functions": {role: design.numerics["functions"][reduction[role]]
                      for role in ("mac", "add", "readout") if reduction[role] is not None},
    })


def _element(fmt):
    if fmt["kind"] == "signed_integer":
        return builtin.IntegerType(fmt["bits"])
    formats = {("fp8.e4m3.raw", 8): builtin.Float8E4M3FNType, ("bf16.raw", 16): builtin.BFloat16Type}
    constructor = formats.get((fmt.get("name"), fmt["bits"]))
    if constructor is None:
        raise InterfaceError(f"unsupported tensor element format {fmt}")
    return constructor()


def _types(design, mapping, seeded):
    row = design.software["mappings"][mapping]
    reduction = design.numerics["reductions"][row["reduction"]]
    roles = {s["role"] for s in row["stages"]}
    if not {"load_weights", "first_product", "readout"} <= roles or seeded and "load_seed" not in roles:
        raise InterfaceError(f"{mapping} lacks the instruction bindings for this tile")
    m, n, k = row["tile"]
    operand, result = (_element(design.numerics["formats"][reduction[role]]) for role in ("operand", "result"))
    inputs = [builtin.TensorType(operand, (m, k)),
              builtin.TensorType(operand, (n, k) if row["transpose_weights"] else (k, n))]
    output = builtin.TensorType(result, (m, n))
    if seeded:
        inputs.append(output)
    return inputs, output


def _pins(design, mapping):
    return dict(zip(PINS, (design.name, mapping, design.sha256, contract_digest(design, mapping)), strict=True))


def verify_tile(op, design):
    if ir.op_name(op) not in (SOURCE, TILE) or op.regions or op.successors or len(op.operands) not in (2, 3):
        raise InterfaceError("a bound tile has two operands, an optional seed and no regions or successors")
    attrs = {k: getattr(op.attributes.get(k), "data", None) for k in PINS}
    mapping = attrs["mapping"]
    if mapping not in design.software["mappings"] or attrs != _pins(design, mapping):
        raise InterfaceError("tile mapping, unit or contract digest differs from the selected design")
    from merlin.contracts.isa.policy import forbidden, instruction_uses, refuse

    refuse(forbidden(design), instruction_uses(design, mapping), what=f"tile {mapping}")
    inputs, output = _types(design, mapping, len(op.operands) == 3)
    if [v.type for v in op.operands] != inputs or [v.type for v in op.results] != [output]:
        raise InterfaceError(f"{mapping} tile expects {inputs} -> {output}")


def tile_op(design, mapping, operands):
    _, output = _types(design, mapping, len(operands) == 3)
    op = ir.context().get_op(TILE).create(operands=operands, result_types=[output],
            attributes={key: builtin.StringAttr(value) for key, value in _pins(design, mapping).items()})
    verify_tile(op, design)
    return op


def tile_program(design, mapping, *, seeded=False):
    from merlin.compiler.interface.materialize import stamp

    inputs, output = _types(design, mapping, seeded)
    block = Block(arg_types=inputs)
    op = tile_op(design, mapping, block.args)
    block.add_ops((op, func.ReturnOp(op.results[0])))
    module = builtin.ModuleOp([func.FuncOp("forward", (inputs, [output]), Region(block))])
    stamp(module, "forward", {design.name: design.sha256})
    module.verify()
    return ir.print_generic(module)


def reuse_candidates(function, designs, *, tiles=None):
    """Find SSA reuse among materialized tiles or an explicitly verified set of source tiles."""
    units = {d.name: d for d in designs}
    if tiles is None:
        tiles = {op for op in function.body.block.ops if ir.op_name(op) == TILE}
    candidates = []
    last_weight, partials = {}, {}
    site = 0
    for op in function.body.block.ops:
        if op not in tiles:
            # An unknown host operation or a different dispatch can clobber device state.
            last_weight.clear()
            partials.clear()
            continue
        attrs = op.attributes
        unit, mapping = attrs["unit"].data, attrs["mapping"].data
        row = units[unit].software["mappings"][mapping]
        roles = {s["role"] for s in row["stages"]}
        group = (unit, mapping)
        weight = op.operands[1]
        previous = last_weight.get(group)
        if (previous and previous[0] is weight and row["weight_slots"] and "load_weights" in roles
                and all(use.operation in tiles and use.index == 1 for use in weight.uses)):
            candidates.append({"kind": "retain_weight", "producer": previous[1], "consumer": site,
                               "unit": unit, "mapping": mapping})
        if len(op.operands) == 3 and {"load_seed", "next_product"} <= roles:
            seed = op.operands[2]
            if seed in partials and partials[seed][0] == group and seed.has_one_use():
                candidates.append({"kind": "retain_rounded_partial", "producer": partials[seed][1],
                                   "consumer": site, "unit": unit, "mapping": mapping})
        last_weight[group] = (weight, site)
        partials[op.results[0]] = (group, site)
        site += 1
    return candidates


def _source_tiles(module, designs, recipe, mappings=None):
    units = {d.name: d for d in designs}
    for op in module.walk():
        if ir.op_name(op) != SOURCE:
            continue
        attrs = {k: getattr(op.attributes.get(k), "data", None) for k in PINS}
        design = units.get(attrs["unit"])
        if design is None:
            raise InterfaceError("source tile requires a configured design")
        verify_tile(op, design)
        if mappings is not None and attrs["mapping"] not in mappings:
            raise InterfaceError("source tile mapping is unavailable from the selected compiler")
        if not recipe or any(recipe.get(k) != attrs[k] for k in ("design_sha256", "mapping", "contract_sha256")):
            raise InterfaceError("source tile requires its bound numerical recipe")
        yield op, design, attrs


def verified_tile_values(module, designs, recipe, mappings=None):
    """Extend admission only to the SSA values covered by a selected tile contract."""
    return frozenset(value for op, _, _ in _source_tiles(module, designs, recipe, mappings)
                     for value in (*op.operands, *op.results))


def materialize_tiles(module, designs, recipe):
    bound = []
    for op, design, attrs in list(_source_tiles(module, designs, recipe)):
        replacement = tile_op(design, attrs["mapping"], op.operands)
        Rewriter.replace_op(op, replacement)
        bound.append(attrs)
    return bound
