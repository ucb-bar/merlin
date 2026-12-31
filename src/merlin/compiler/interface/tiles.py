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
PINS = ("unit", "mapping", "design_sha256", "contract_sha256")
RECIPE = "merlin.oot.tile_recipe.v1"
RECIPE_SET = "merlin.oot.tile_recipe_set.v1"
REUSE = "merlin_iface.tile_reuse"
REUSE_FIELDS = ("id", "kind", "producer", "consumer", "unit", "mapping")
REUSE_INDICES = ("producer", "consumer")
REUSE_KINDS = ("retain_weight", "retain_rounded_partial")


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


def float_elements(bundle, designs):
    """The MLIR types of short floats, such as bf16, that an as-authored bundle may have because one of ``designs`` declares them."""
    found = set()
    for fmt in (row for design in designs for row in design.numerics["formats"].values()):
        if fmt["kind"] == "floating" and bundle.format == "as_authored":
            try:
                found.add(str(_element(fmt)))
            except InterfaceError:
                continue
    return frozenset(found)


def product_formats(design):
    """The element types of the operands and the result of each float matmul mapping that MLIR has a type for. A mapping that
    needs a forbidden instruction is left out."""
    from merlin.contracts.isa.policy import forbidden, instruction_uses

    found, prohibited = {}, forbidden(design).keys()
    for name, row in design.software["mappings"].items():
        if prohibited and prohibited & instruction_uses(design, name).keys():
            continue
        rule = design.numerics["reductions"][row["reduction"]]
        formats = [design.numerics["formats"][rule[role]] for role in ("operand", "result")]
        if all(fmt["kind"] == "floating" for fmt in formats):
            try:
                found[name] = tuple(map(_element, formats))
            except InterfaceError:
                continue
    return found


def _types(design, mapping, seeded):
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    signature = virtual_tile_signatures(design).get(mapping)
    if signature is not None and signature.lane_precision:
        if seeded:
            raise InterfaceError(f"{mapping} does not support a seeded packed block tile")
        lhs, rhs, result = signature.shapes
        return [builtin.TensorType(builtin.i8, shape) for shape in (lhs, rhs)], builtin.TensorType(builtin.bf16, result)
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


def reference_recipe(design, mapping):
    """Identity of a raw tile whose executable semantics the selected spec defines."""
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    if mapping not in virtual_tile_signatures(design):
        raise InterfaceError(f"{design.name}.{mapping} has no executable virtual tile")
    identity = _pins(design, mapping)
    del identity["unit"]
    return {"schema": RECIPE, **identity, "precision_authorization": "raw_virtual_tile"}


def recipe_members(recipe):
    """Return the individual authorization records of a tile recipe or set."""
    if recipe is None:
        return ()
    if not isinstance(recipe, dict):
        raise InterfaceError("a tile recipe must be an object")
    if recipe.get("schema") != RECIPE_SET:
        return (recipe,)
    members = recipe.get("contracts")
    if (set(recipe) != {"schema", "contracts"} or not isinstance(members, list)
            or not 2 <= len(members) <= 256):
        raise InterfaceError("a tile recipe set requires 2 to 256 distinct tile contracts")
    keys = set()
    for member in members:
        if (not isinstance(member, dict) or member.get("schema") != RECIPE
                or not all(is_sha256(member.get(key)) for key in ("design_sha256", "contract_sha256"))
                or not isinstance(member.get("mapping"), str) or not member["mapping"]):
            raise InterfaceError("a tile recipe set requires complete individual tile contracts")
        key = tuple(member[name] for name in PINS[1:])
        if key in keys:
            raise InterfaceError("a tile recipe set cannot repeat a tile contract identity")
        keys.add(key)
    return tuple(members)


def verify_tile(op, design, *, attributes=None, expected=None):
    """Check one tile. ``expected`` holds the pins already computed in the caller's pass, by unit and mapping."""
    if attributes is None and (ir.op_name(op) not in (SOURCE, TILE) or op.regions or op.successors):
        raise InterfaceError("a bound tile has two operands, an optional seed and no regions or successors")
    if len(op.operands) not in (2, 3) or len(op.results) != 1:
        raise InterfaceError("a bound tile has two operands, an optional seed and one result")
    metadata = op.attributes if attributes is None else attributes
    attrs = {k: getattr(metadata.get(k), "data", None) for k in PINS}
    mapping = attrs["mapping"]
    expected = {} if expected is None else expected
    key = (design.name, mapping)
    if mapping in design.software["mappings"] and key not in expected:
        expected[key] = _pins(design, mapping)
    if attrs != expected.get(key):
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


def tile_program(design, mapping, *, seeded=False, outlined=False):
    from merlin.compiler.interface.materialize import stamp

    inputs, output = _types(design, mapping, seeded)
    block = Block(arg_types=inputs)
    attributes = {key: builtin.StringAttr(value) for key, value in _pins(design, mapping).items()}
    module = builtin.ModuleOp([func.FuncOp("forward", (inputs, [output]), Region(block))])
    if outlined:
        from merlin.compiler.placement.outlined import UNITS, insert_tile, verify

        module.attributes[UNITS] = builtin.DictionaryAttr({design.name: attributes["design_sha256"]})
        op = insert_tile(module, design, mapping, block.args, output, attributes)
    else:
        op = tile_op(design, mapping, block.args)
        stamp(module, "forward", {design.name: design.sha256})
    block.add_ops((op, func.ReturnOp(op.results[0])))
    module.verify()
    if outlined:
        verify(module, [design])
    return ir.print_generic(module)


def reuse_candidates(function, designs, *, placed=None):
    """Dataflow eligibility only. A physical backend still checks resource allocation and timing."""
    units = {d.name: d for d in designs}
    candidates = []
    last_weight, partials = None, {}
    prior_group = None
    site = 0
    if placed is None:
        placed = {op: op.attributes for op in function.body.block.ops if ir.op_name(op) == TILE}
    for op in function.body.block.ops:
        if op not in placed:
            # An unknown host operation or a different dispatch can clobber device state.
            prior_group = last_weight = None
            partials.clear()
            continue
        attrs = placed[op]
        unit, mapping = attrs["unit"].data, attrs["mapping"].data
        row = units[unit].software["mappings"][mapping]
        roles = {s["role"] for s in row["stages"]}
        group = (unit, mapping)
        if group != prior_group:
            prior_group = group
            last_weight = None
            partials.clear()
        weight = op.operands[1]
        previous = last_weight
        resident = (row["weight_slots"] and "load_weights" in roles) or "rhs" in row.get("retained_inputs", ())
        if (previous and previous[0] is weight and resident
                and all(use.operation in placed and use.index == 1 for use in weight.uses)):
            candidates.append({"kind": "retain_weight", "producer": previous[1], "consumer": site,
                               "unit": unit, "mapping": mapping})
        if len(op.operands) == 3 and {"load_seed", "next_product"} <= roles:
            seed = op.operands[2]
            if seed in partials and partials[seed][0] == group and seed.has_one_use():
                candidates.append({"kind": "retain_rounded_partial", "producer": partials[seed][1],
                                   "consumer": site, "unit": unit, "mapping": mapping})
        last_weight = (weight, site)
        partials[op.results[0]] = (group, site)
        site += 1
    return candidates


def reuse_options(function, designs, program_key, *, placed=None):
    """Give each legal residency edge an identity tied to this exact program."""
    return [{"id": canonical_sha256([program_key, row]), **row}
            for row in reuse_candidates(function, designs, placed=placed)]


def select_reuse(module, options, selection, *, attribute=REUSE):
    """Record backend residency requests without changing the ordered tile computations."""
    from merlin.compiler.placement import PlacementError

    ids = {row["id"]: row for row in options}
    if (not isinstance(selection, list) or any(not isinstance(key, str) or key not in ids for key in selection)
            or len(set(selection)) != len(selection)):
        raise PlacementError("tile reuse selection references unknown or duplicate candidates")
    rows = [ids[key] for key in selection]
    if rows:
        module.attributes[attribute] = builtin.ArrayAttr([
            builtin.DictionaryAttr({
                key: builtin.IntegerAttr(value, 64) if type(value) is int else builtin.StringAttr(value)
                for key, value in row.items()
            })
            for row in rows
        ])
    return rows


def verify_reuse(module, designs, *, placed=None, attribute=REUSE):
    """Recheck every explicit request against the selected design and actual SSA edges."""
    if attribute not in module.attributes:
        return
    value = module.attributes[attribute]
    if not isinstance(value, builtin.ArrayAttr):
        raise InterfaceError("tile reuse requires an array of residency requests")
    entry = ir.entry_function(module)
    if placed is None:
        placed = {op: op.attributes for op in entry.body.block.ops if ir.op_name(op) == TILE}
    tiles = list(placed)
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
        if (record["kind"] not in REUSE_KINDS
                or not 0 <= record["producer"] < record["consumer"] < len(tiles)):
            raise InterfaceError("invalid tile reuse kind or tile indices")
        for index in REUSE_INDICES:
            attrs = placed[tiles[record[index]]]
            if any(attrs[key].data != record[key] for key in ("unit", "mapping")):
                raise InterfaceError("tile reuse request crosses units or mappings")
        rows.append(record)

    if len({row["id"] for row in rows}) != len(rows) or any(not is_sha256(row["id"]) for row in rows):
        raise InterfaceError("tile reuse requests need distinct candidate IDs")
    if designs is not None:
        legal = reuse_candidates(entry, designs, placed=placed)
        if any({key: row[key] for key in REUSE_FIELDS if key != "id"} not in legal for row in rows):
            raise InterfaceError("tile reuse request does not match a legal residency edge")


def source_tiles(module, designs, recipe, mappings=None):
    """Yield source tiles whose typed computation and capture recipe agree."""
    units = {d.name: d for d in designs}
    pins = PINS[1:]
    authorized = [tuple(row.get(k) for k in pins) for row in recipe_members(recipe)]
    expected = {}
    for op in module.walk():
        if ir.op_name(op) != SOURCE:
            continue
        attrs = {k: getattr(op.attributes.get(k), "data", None) for k in PINS}
        design = units.get(attrs["unit"])
        if design is None:
            raise InterfaceError("source tile requires a configured design")
        verify_tile(op, design, expected=expected)
        if mappings is not None and attrs["mapping"] not in mappings:
            raise InterfaceError("source tile mapping is unavailable from the selected compiler")
        if tuple(attrs[k] for k in pins) not in authorized:
            raise InterfaceError("source tile requires its bound numerical recipe")
        yield op, design, attrs


def verified_tile_values(module, designs, recipe, mappings=None):
    """Extend admission only to the SSA values covered by a selected tile contract."""
    return frozenset(value for op, _, _ in source_tiles(module, designs, recipe, mappings)
                     for value in (*op.operands, *op.results))


def verified_contract_values(module, designs, recipe):
    """Admit nonstandard storage types through each verified numerical contract."""
    from merlin.compiler.interface.unary import verified_values

    return verified_tile_values(module, designs, recipe) | verified_values(module, designs)


def materialize_tiles(module, designs, recipe, *, host=(), device=None):
    """Materialize verified recipe-bound computations in source occurrence order."""
    from merlin.compiler.interface import _check_tensor_body
    from merlin.compiler.placement.outlined import tile_region

    bound = list(source_tiles(module, designs, recipe))
    host = set(host)
    if not host <= set(range(len(bound))):
        raise InterfaceError("a host tile placement does not refer to a verified source tile")
    placed = []
    for ordinal, (op, design, attrs) in enumerate(bound):
        mapping = attrs["mapping"]
        if ordinal in host:
            region = tile_region(design, mapping, list(op.operand_types), host=True)
            block = region.block
            _check_tensor_body(block, allow_scalar_loops=True)
            values = dict(zip(block.args, op.operands, strict=True))
            replacement = [child.clone(value_mapper=values) for child in block.ops if child is not block.last_op]
            Rewriter.replace_op(op, replacement, [values[block.last_op.operands[0]]])
        elif device is None:
            Rewriter.replace_op(op, tile_op(design, mapping, op.operands))
        else:
            Rewriter.replace_op(op, device(module, design, mapping, op.operands, op.results[0].type,
                                           {key: builtin.StringAttr(value) for key, value in attrs.items()}))
        placed.append({**attrs, "placement": "host" if ordinal in host else attrs["unit"]})
    return placed
