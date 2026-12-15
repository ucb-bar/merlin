"""Typed interface for an explicitly bound, target-defined reduction instruction.

The source operation already calls the selected numerical contract. Ordinary
framework matrix products require a separate precision decision before export.
"""
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.rewriter import Rewriter

from merlin.common.digest import canonical_sha256, is_sha256
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError

SOURCE = "m2m_contract.tile"
TILE = "merlin_iface.tile"
ROW_SOURCE = "m2m_contract.reduction"
ROW = "merlin_iface.reduction"
SOURCES = (SOURCE, ROW_SOURCE)
PINS = ("unit", "mapping", "design_sha256", "contract_sha256")
REUSE = "merlin_iface.tile_reuse"
REUSE_FIELDS = ("id", "kind", "producer", "consumer", "unit", "mapping")
REUSE_INDICES = ("producer", "consumer")


def contract_digest(design, mapping):
    if mapping in design.software.get("tile_operations", {}):
        return canonical_sha256([design.sha256, mapping])
    row = design.software["mappings"][mapping]
    reduction = design.numerics["reductions"][row["reduction"]]
    if row.get("operation") == "row_reduction":
        from merlin.contracts.numerics.staged import digest

        return digest(design, mapping)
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
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    signature = virtual_tile_signatures(design).get(mapping)
    if signature is not None and signature.lane_precision:
        if seeded:
            raise InterfaceError(f"{mapping} does not support a seeded packed block tile")
        lhs, rhs, result = signature.shapes
        return [builtin.TensorType(builtin.i8, shape) for shape in (lhs, rhs)], builtin.TensorType(builtin.bf16, result)
    row = design.software["mappings"][mapping]
    if row.get("operation") == "row_reduction":
        raise InterfaceError("a row requires a typed reduction operand")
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


def reference_recipe(design, mapping):
    """Identity of a tile whose executable semantics the selected spec defines."""
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    row = design.software["mappings"].get(mapping, {}).get("operation") == "row_reduction"
    operation = mapping in design.software.get("tile_operations", {})
    if not row and not operation and mapping not in virtual_tile_signatures(design):
        raise InterfaceError(f"{design.name}.{mapping} has no executable virtual tile")
    identity = _pins(design, mapping)
    del identity["unit"]
    authorization = "bound_reduction" if row else "bound_tile_operation" if operation else "raw_virtual_tile"
    return {"schema": "merlin.oot.tile_recipe.v1", **identity, "precision_authorization": authorization}


def reduction_op(design, mapping, operand, *, source=True):
    row = design.software["mappings"].get(mapping, {})
    if row.get("operation") != "row_reduction" or not isinstance(operand.type, builtin.TensorType):
        raise InterfaceError("expected a row reduction with one tensor operand")
    attrs = {key: builtin.StringAttr(value) for key, value in _pins(design, mapping).items()}
    attrs["axis"] = builtin.StringAttr(str(row["axis"]))
    output = builtin.TensorType(builtin.bf16, operand.type.get_shape())
    op = ir.context().get_op(ROW_SOURCE if source else ROW).create(
        operands=[operand], result_types=[output], attributes=attrs)
    verify_tile(op, design)
    return op


def verify_tile(op, design):
    if ir.op_name(op) in (ROW_SOURCE, ROW):
        from merlin.contracts.isa.policy import forbidden, instruction_uses, refuse

        attrs = {k: getattr(op.attributes.get(k), "data", None) for k in PINS}
        mapping = attrs["mapping"]
        row = design.software["mappings"].get(mapping, {})
        if (row.get("operation") != "row_reduction" or attrs != _pins(design, mapping)
                or op.attributes.get("axis") != builtin.StringAttr(str(row["axis"]))
                or op.regions or op.successors or len(op.operands) != 1 or len(op.results) != 1
                or not isinstance(op.operands[0].type, builtin.TensorType)):
            raise InterfaceError("invalid bound reduction or numerical contract")
        shape = op.operands[0].type.get_shape()
        dtype = builtin.f32 if design.reduction_policy(mapping)["entry"] == "f32_rne" else builtin.bf16
        if (not shape or min(shape) <= 0 or shape[-1] > row["max_width"]
                or op.operands[0].type != builtin.TensorType(dtype, shape)
                or op.results[0].type != builtin.TensorType(builtin.bf16, shape)):
            raise InterfaceError("bound reduction has unsupported types or width")
        refuse(forbidden(design), instruction_uses(design, mapping), what=f"reduction {mapping}")
        return
    if ir.op_name(op) not in (SOURCE, TILE) or op.regions or op.successors:
        raise InterfaceError("a bound tile has no regions or successors")

    attrs = {k: getattr(op.attributes.get(k), "data", None) for k in PINS}
    mapping = attrs["mapping"]
    operations = design.software.get("tile_operations", {})
    if ((mapping not in operations and mapping not in design.software["mappings"])
            or design.software["mappings"].get(mapping, {}).get("operation") == "row_reduction"
            or attrs != _pins(design, mapping)):
        raise InterfaceError("tile mapping, unit or contract digest differs from the selected design")
    from merlin.contracts.isa.policy import forbidden, instruction_uses, refuse

    if mapping in operations:
        from merlin.contracts.numerics.tile_functions import signature

        row = operations[mapping]
        refuse(forbidden(design), row["instructions"], what=f"tile {mapping}")
        if "product" in row:
            refuse(forbidden(design), instruction_uses(design, row["product"]), what=f"tile {mapping}")
        inputs, results, fixed = signature(design, mapping)
        exponent = op.attributes.get("exponent")
        if ((fixed and (not isinstance(exponent, builtin.IntegerAttr) or exponent.type != builtin.i32
                        or not -127 <= exponent.value.data <= 127)) or (not fixed and exponent is not None)):
            raise InterfaceError("only a static quantizer takes an i32 exponent in [-127, 127]")
        if ([str(v.type) for v in op.operands] != inputs or [str(v.type) for v in op.results] != results):
            raise InterfaceError(f"{mapping} tile expects {inputs} -> {results}")
        return
    if len(op.operands) not in (2, 3) or len(op.results) != 1 or "exponent" in op.attributes:
        raise InterfaceError("a raw tile has two operands, an optional seed and one result")
    refuse(forbidden(design), instruction_uses(design, mapping), what=f"tile {mapping}")
    inputs, output = _types(design, mapping, len(op.operands) == 3)
    if [v.type for v in op.operands] != inputs or [v.type for v in op.results] != [output]:
        raise InterfaceError(f"{mapping} tile expects {inputs} -> {output}")


def tile_op(design, mapping, operands, *, exponent=None, source=False):
    attrs = {key: builtin.StringAttr(value) for key, value in _pins(design, mapping).items()}
    if mapping in design.software.get("tile_operations", {}):
        from merlin.contracts.numerics.tile_functions import signature
        from xdsl.parser import Parser

        outputs = [Parser(ir.context(), t).parse_type() for t in signature(design, mapping)[1]]
    else:
        outputs = [_types(design, mapping, len(operands) == 3)[1]]
    if exponent is not None:
        if type(exponent) is not int or not -127 <= exponent <= 127:
            raise InterfaceError("invalid static exponent")
        attrs["exponent"] = builtin.IntegerAttr(exponent, 32)
    op = ir.context().get_op(SOURCE if source else TILE).create(operands=operands, result_types=outputs, attributes=attrs)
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


def reuse_candidates(function, designs):
    """Dataflow eligibility only. A physical backend still checks resource allocation and timing."""
    function = inline_chains(function)
    units = {d.name: d for d in designs}
    candidates = []
    last_weight, partials = {}, {}
    site = 0
    for op in function.body.block.ops:
        if ir.op_name(op) != TILE:
            # An unknown host operation or a different dispatch can clobber device state.
            last_weight.clear()
            partials.clear()
            continue
        attrs = op.attributes
        unit, mapping = attrs["unit"].data, attrs["mapping"].data
        if mapping in units[unit].software.get("tile_operations", {}):
            last_weight.clear()
            partials.clear()
            site += 1
            continue
        row = units[unit].software["mappings"][mapping]
        roles = {s["role"] for s in row["stages"]}
        group = (unit, mapping)
        weight = op.operands[1]
        previous = last_weight.get(group)
        resident = (row["weight_slots"] and "load_weights" in roles) or "rhs" in row.get("retained_inputs", ())
        if (previous and previous[0] is weight and resident
                and all(ir.op_name(use.operation) == TILE and use.index == 1 for use in weight.uses)):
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


def reuse_options(function, designs, program_key):
    """Give each legal residency edge an identity tied to this exact program."""
    return [{"id": canonical_sha256([program_key, row]), **row}
            for row in reuse_candidates(function, designs)]


def select_reuse(module, options, selection):
    """Record backend residency requests without changing the ordered tile computations."""
    from merlin.compiler.placement import PlacementError

    ids = {row["id"]: row for row in options}
    if (not isinstance(selection, list) or any(not isinstance(key, str) or key not in ids for key in selection)
            or len(set(selection)) != len(selection)):
        raise PlacementError("tile reuse selection references unknown or duplicate candidates")
    rows = [ids[key] for key in selection]
    if rows:
        module.attributes[REUSE] = builtin.ArrayAttr([
            builtin.DictionaryAttr({
                key: builtin.IntegerAttr(value, 64) if type(value) is int else builtin.StringAttr(value)
                for key, value in row.items()
            })
            for row in rows
        ])
    return rows


def verify_reuse(module, designs):
    """Recheck every explicit request against the selected design and actual SSA edges."""
    if REUSE not in module.attributes:
        return
    value = module.attributes[REUSE]
    if not isinstance(value, builtin.ArrayAttr):
        raise InterfaceError("tile reuse requires an array of residency requests")
    tiles = [op for op in inline_chains(ir.entry_function(module)).body.block.ops if ir.op_name(op) == TILE]
    rows = []
    for row in value:
        if not isinstance(row, builtin.DictionaryAttr) or set(row.data) != set(REUSE_FIELDS):
            raise InterfaceError("malformed tile reuse request")
        record = {}
        for key, field in row.data.items():
            if key in REUSE_INDICES and isinstance(field, builtin.IntegerAttr):
                record[key] = field.value.data
            elif key not in REUSE_INDICES and isinstance(field, builtin.StringAttr):
                record[key] = field.data
            else:
                raise InterfaceError("malformed tile reuse request")
        if (record["kind"] not in {"retain_weight", "retain_rounded_partial"}
                or not 0 <= record["producer"] < record["consumer"] < len(tiles)):
            raise InterfaceError("invalid tile reuse kind or tile indices")
        for index in REUSE_INDICES:
            attrs = tiles[record[index]].attributes
            if any(attrs[key].data != record[key] for key in ("unit", "mapping")):
                raise InterfaceError("tile reuse request crosses units or mappings")
        rows.append(record)

    if len({row["id"] for row in rows}) != len(rows) or any(not is_sha256(row["id"]) for row in rows):
        raise InterfaceError("tile reuse requests need distinct candidate IDs")
    if designs is not None:
        legal = reuse_candidates(ir.entry_function(module), designs)
        if any({key: row[key] for key in REUSE_FIELDS if key != "id"} not in legal for row in rows):
            raise InterfaceError("tile reuse request does not match a legal residency edge")


def source_tiles(module, designs, recipe, mappings=None):
    """Yield source tiles whose typed computation and capture recipe agree."""
    units = {d.name: d for d in designs}
    for op in module.walk():
        if ir.op_name(op) not in SOURCES:
            continue
        attrs = {k: getattr(op.attributes.get(k), "data", None) for k in PINS}
        design = units.get(attrs["unit"])
        if design is None:
            raise InterfaceError("source tile requires a configured design")
        verify_tile(op, design)
        if mappings is not None and attrs["mapping"] not in mappings:
            raise InterfaceError("source tile mapping is unavailable from the selected compiler")
        recipes = recipe if isinstance(recipe, list) else [recipe]
        if ir.op_name(op) == ROW_SOURCE or attrs["mapping"] in design.software.get("tile_operations", {}):
            admitted = reference_recipe(design, attrs["mapping"]) in recipes
        else:
            admitted = any(isinstance(r, dict) and all(r.get(k) == attrs[k] for k in PINS[1:]) for r in recipes)
        if not admitted:
            raise InterfaceError("source tile requires its bound numerical recipe")
        yield op, design, attrs


def verified_tile_values(module, designs, recipe, mappings=None):
    """Extend admission only to the SSA values covered by a selected tile contract."""
    return frozenset(value for op, _, _ in source_tiles(module, designs, recipe, mappings)
                     for value in (*op.operands, *op.results))


def materialize_tiles(module, designs, recipe):
    bound = []
    for op, design, attrs in list(source_tiles(module, designs, recipe)):
        replacement = ir.context().get_op(ROW if ir.op_name(op) == ROW_SOURCE else TILE).create(
            operands=op.operands, result_types=[r.type for r in op.results],
            attributes={k: v for k, v in op.attributes.items() if k in PINS
                        or k in ("axis", "exponent") or k.startswith("prov.")},
        )
        Rewriter.replace_op(op, replacement)
        bound.append(attrs)
    return bound


def inline_chains(function):
    """Recover the original logical SSA graph, including uses across dispatch boundaries."""
    from . import DISPATCH

    def chains(block):
        return [op for op in block.ops if ir.op_name(op) == DISPATCH
                and getattr(op.attributes.get("schedule"), "data", None) == "chain"]

    if not chains(function.body.block):
        return function
    copy = function.clone()
    for dispatch in chains(copy.body.block):
        body = dispatch.regions[0].block
        values = dict(zip(body.args, dispatch.operands, strict=True))
        *tiles, terminator = body.ops
        replacements = [op.clone(values) for op in tiles]
        Rewriter.replace_op(dispatch, replacements, [values[v] for v in terminator.operands])
    return copy


def verify_chain(dispatch, inner, digest, designs):
    from merlin.compiler.discovery.tile_chain import tile_chains

    unit = dispatch.attributes["unit"].data
    design = next((d for d in designs or () if d.name == unit), None)
    *tiles, terminator = inner
    sites = dispatch.attributes["sites"]
    if (len(tiles) < 2 or len(sites) != len(tiles) or len(set(sites)) != len(tiles)
            or terminator.regions or terminator.successors or terminator.results
            or tuple(terminator.operands) != tuple(tiles[-1].results)
            or "retain" in dispatch.attributes):
        raise InterfaceError("a tile chain must yield all results of its final tile in order")
    available = set(dispatch.regions[0].block.args)
    bound = {}
    for i, tile in enumerate(tiles):
        if (ir.op_name(tile) != TILE or tile.regions or tile.successors or not tile.results
                or not available.issuperset(tile.operands)
                or tile.attributes.get("unit") != dispatch.attributes["unit"]
                or not all(isinstance(tile.attributes.get(k), builtin.StringAttr) for k in PINS)):
            raise InterfaceError("a chain contains only closed tiles of its unit")
        if (tile.attributes["design_sha256"].data != digest or not is_sha256(digest)
                or not is_sha256(tile.attributes["contract_sha256"].data)):
            raise InterfaceError("invalid tile digest in chain")
        if i and not all(v.has_one_use() and next(iter(v.uses)).operation is tile for v in tiles[i - 1].results):
            raise InterfaceError("disconnected tile chain")
        if design is not None:
            verify_tile(tile, design)
        bound[i] = {k: tile.attributes[k].data for k in PINS}
        available.update(tile.results)
    if dispatch.attributes["mapping"] != tiles[0].attributes["mapping"]:
        raise InterfaceError("chain mapping differs from the first tile")
    if designs is not None and (design is None or not any(
            r["ops"] == list(range(len(tiles))) for r in tile_chains(design, tiles, bound))):
        raise InterfaceError("undeclared or disconnected tile chain")
    if design and bound[0]["mapping"] in design.software["tile_chains"].get("program_only", ()):
        if len(dispatch.parent_block().ops) != 2:
            raise InterfaceError("this tile chain requires a complete program")
    operations = design.software.get("tile_operations", {}) if design else {}
    count = sum(row["mapping"] not in operations or "product" in operations[row["mapping"]] for row in bound.values())
    return {"unit": unit, "matmuls": count}
