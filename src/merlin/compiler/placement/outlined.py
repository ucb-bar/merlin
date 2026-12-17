"""Placement carried by standard MLIR calls and private tensor functions."""

from dataclasses import dataclass
from math import prod

from xdsl.dialects import arith, builtin, func, math, scf, tensor
from xdsl.dialects.linalg.ops import FillOp
from xdsl.ir import Block, BlockArgument, ParametrizedAttribute, Region
from xdsl.utils.exceptions import VerifyException

from merlin.common.placed_ir import PLACEMENT, REUSE, UNITS
from merlin.compiler.discovery.convolution_window import Convolution
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, _check_tensor_body, structured


@dataclass(frozen=True)
class Dispatch:
    call: func.CallOp
    function: func.FuncOp

    @property
    def attributes(self):
        return self.function.attributes[PLACEMENT].data

    @property
    def block(self):
        return self.function.body.block

    @property
    def unit(self) -> str:
        return self.attributes["unit"].data

    @property
    def mapping(self) -> str:
        return self.attributes["mapping"].data

    @property
    def sites(self) -> tuple[str, ...]:
        return tuple(site.data for site in self.attributes["sites"])

    @property
    def schedule(self) -> str | None:
        return getattr(self.attributes.get("schedule"), "data", None)

    @property
    def retained_operand(self) -> str | None:
        return getattr(self.attributes.get("retain"), "data", None)

    @property
    def is_tile(self) -> bool:
        return self.attributes.get("kind") == builtin.StringAttr("tile")

    @property
    def is_elementwise(self) -> bool:
        return self.attributes.get("kind") == builtin.StringAttr("elementwise")

    @property
    def requires_command_proof(self) -> bool:
        return self.is_elementwise or (not self.is_tile and bool(
            isinstance(self.call.parent_op(), (scf.IfOp, scf.ForOp)) or self.schedule or self.retained_operand
            or any(product.scale is not None for product in self.projections())))

    def elementwise(self):
        from merlin.compiler.interface.elementwise import scalar

        return scalar(self.block)

    def window(self) -> Convolution:
        return structured.window(self.call, block=self.block, attributes=self.attributes)

    def projections(self) -> list[structured.Product]:
        return structured.projections(self.call, block=self.block, attributes=self.attributes, scaled_only=False)


def insert(module, operands, result_types, region, attributes):
    """Define the private computation and return its detached call site."""
    names = {op.sym_name.data for op in module.ops if isinstance(op, func.FuncOp)}
    index = len(names)
    while (name := f"__merlin_dispatch_{index}") in names:
        index += 1
    function = func.FuncOp(name, ([value.type for value in operands], result_types), region, visibility="private")
    function.attributes[PLACEMENT] = builtin.DictionaryAttr(attributes)
    module.body.block.add_op(function)
    return func.CallOp(name, operands, result_types)


def tile_region(design, mapping, types, *, host=False):
    from merlin.compiler.lower.quant.tile_body import emit

    body = Block(arg_types=types)
    body.add_op(func.ReturnOp(emit(body, design, mapping, host=host)))
    return Region(body)


def insert_tile(module, design, mapping, operands, output, pins):
    attrs = dict(pins, kind=builtin.StringAttr("tile"), sites=builtin.ArrayAttr([]),
                 resident=builtin.DenseArrayBase.from_list(builtin.i64, []),
                 resident_results=builtin.DenseArrayBase.from_list(builtin.i64, []))
    region = tile_region(design, mapping, [value.type for value in operands])
    return insert(module, operands, [output], region, attrs)


def materialize_tiles(module, designs, recipe, *, host=()):
    from merlin.compiler.interface.tiles import materialize_tiles

    return materialize_tiles(module, designs, recipe, host=host, device=insert_tile)


def stamp(module, units, tiles=()):
    selected = units | {tile["unit"]: tile["design_sha256"] for tile in tiles}
    module.attributes[UNITS] = builtin.DictionaryAttr({key: builtin.StringAttr(value) for key, value in selected.items()})


def _symbol_references(attribute):
    if isinstance(attribute, builtin.SymbolRefAttr):
        yield attribute
    elif isinstance(attribute, builtin.DictionaryAttr):
        for value in attribute.data.values():
            yield from _symbol_references(value)
    elif isinstance(attribute, builtin.ArrayAttr):
        for value in attribute:
            yield from _symbol_references(value)
    elif isinstance(attribute, ParametrizedAttribute):
        for value in attribute.parameters:
            yield from _symbol_references(value)


def dispatches(module):
    """Resolve unique placed calls in the entry and its structured conditionals."""
    entry = ir.entry_function(module)
    if len(entry.body.blocks) != 1:
        raise InterfaceError("placed MLIR requires a single entry block")
    definitions = {op.sym_name.data: op for op in module.ops
                   if isinstance(op, func.FuncOp) and PLACEMENT in op.attributes}
    if not definitions:
        return []
    block = entry.body.block
    calls = []
    bound = set()
    for op in module.walk():
        for attr in (*op.attributes.values(), *op.properties.values()):
            for ref in _symbol_references(attr):
                name = ref.root_reference.data
                if name not in definitions:
                    continue
                if (not isinstance(op, func.CallOp) or not supports_device_scope(op, block)
                        or attr is not op.callee or ref.nested_references or name in bound):
                    raise InterfaceError("a placed computation requires one direct entry-block call site or checked SCF scope")
                calls.append(Dispatch(op, definitions[name]))
                bound.add(name)
    if bound != definitions.keys():
        raise InterfaceError("placed computations must have a call in the entry or an scf.if branch")
    return calls


def in_conditional_scope(op, entry):
    """Only single-execution structured branch edges can contain placed calls."""
    while op.parent is not entry:
        block = op.parent
        if block is None or len(block.parent.blocks) != 1 or not isinstance(op.parent_op(), scf.IfOp):
            return False
        op = op.parent_op()
    return True


def scalar_loop(loop):
    """The repeatable scope supported by the native synchronous ABI."""
    step = loop.step.owner
    return (isinstance(loop.lb.type, builtin.IndexType) and not loop.attributes
            and isinstance(step, arith.ConstantOp) and isinstance(step.value, builtin.IntegerAttr)
            and step.value.value.data > 0
            and all(isinstance(value.type, (builtin.IndexType, builtin.IntegerType)) for value in loop.iter_args))


def _dense_matrix(value):
    typ = value.type
    return (isinstance(typ, builtin.TensorType) and typ.get_num_dims() == 2
            and all(size > 0 for size in typ.get_shape()) and isinstance(typ.encoding, builtin.NoneAttr))


def _scalar(value):
    return isinstance(value.type, (builtin.IndexType, builtin.IntegerType, builtin.AnyFloat))


def removable_loop_setup(operation, omitted):
    """The pure tensor constructors which become dead after replacing a raw dot."""
    return (isinstance(operation, (tensor.EmptyOp, tensor.SplatOp, FillOp))
            and all(all(use.operation in omitted for use in value.uses) for value in operation.results))


def _scalar_loop_body(loop, candidate, entry, outputs):
    """For a repeatable device site, leave only host scalar work and borrowed reads."""
    def check(block):
        omitted = {candidate}
        for op in reversed(tuple(block.ops)):
            if op is candidate:
                continue
            if removable_loop_setup(op, omitted):
                omitted.add(op)
                continue
            if isinstance(op, scf.IfOp):
                if (any(not _scalar(value) for value in op.results)
                        or not all(check(region.block) for region in op.regions if region.blocks)):
                    return False
                continue
            if isinstance(op, tensor.ExtractOp):
                source = op.operands[0]
                if source not in outputs and not (isinstance(source, BlockArgument) and source.block is entry):
                    return False
                continue
            if (not (isinstance(op, scf.YieldOp) or type(op).__module__ in (arith.__name__, math.__name__))
                    or any(not _scalar(value) for value in (*op.operands, *op.results))):
                return False
        return True

    return check(loop.body.block)


def supports_device_scope(op, entry, *, inputs=None, results=None):
    """Admit loop calls only with stable input buffers and scalar result uses."""
    owner, loop = op, None
    while owner.parent is not entry:
        block, parent = owner.parent, owner.parent_op()
        if block is None or len(block.parent.blocks) != 1:
            return False
        if isinstance(parent, scf.ForOp) and loop is None and scalar_loop(parent):
            loop = parent
        elif not isinstance(parent, scf.IfOp):
            return False
        owner = parent
    if loop is None:
        return True
    operands = op.operands if inputs is None else inputs
    outputs = op.results if results is None else results
    return (len(operands) == 2 and operands[0] is not operands[1] and len(outputs) == 1
            and all(isinstance(value, BlockArgument) and value.block is entry and _dense_matrix(value)
                    for value in operands)
            and _dense_matrix(outputs[0]) and bool(outputs[0].uses)
            and all(isinstance(use.operation, tensor.ExtractOp) and use.index == 0
                    and use.operation.parent is op.parent and op.is_before_in_block(use.operation)
                    for use in outputs[0].uses)
            and _scalar_loop_body(loop, op, entry, outputs))


def adapt_tile_panel(module, design):
    """Upgrade a validated historical tile panel using the same numerical lowering as captures."""
    from xdsl.rewriter import Rewriter

    from merlin.compiler.interface import verify as verify_legacy
    from merlin.compiler.interface.tiles import PINS, REUSE as LEGACY_REUSE, TILE

    if UNITS in module.attributes:
        verify(module, [design])
        return module
    verify_legacy(module, [design])
    entry = ir.entry_function(module)
    for operation in list(entry.body.block.ops):
        if ir.op_name(operation) == TILE:
            pins = {key: operation.attributes[key] for key in PINS}
            call = insert_tile(module, design, pins["mapping"].data, operation.operands, operation.results[0].type, pins)
            Rewriter.replace_op(operation, call)
    module.attributes.pop("merlin_iface.program")
    module.attributes[UNITS] = module.attributes.pop("merlin_iface.units")
    if (reuse := module.attributes.pop(LEGACY_REUSE, None)) is not None:
        module.attributes[REUSE] = reuse
    verify(module, [design])
    return module


def tile_calls(rows):
    return {row.call: row.attributes for row in rows if row.attributes.get("kind") == builtin.StringAttr("tile")}


def verify(module, designs=None):
    """Verify the isolated functions, placement metadata and target arithmetic."""
    from merlin.common.digest import is_sha256

    units = module.attributes.get(UNITS)
    if not isinstance(units, builtin.DictionaryAttr) or any(
        not isinstance(attr, builtin.StringAttr) or not is_sha256(attr.data) for attr in units.data.values()
    ):
        raise InterfaceError("placed MLIR requires a pinned design table")
    if any(ir.op_name(op).startswith("merlin_iface.") for op in module.walk()):
        raise InterfaceError("placed MLIR cannot contain legacy interface operations")
    selected = {design.name: design for design in designs or ()}
    if designs is not None and any(name not in selected or attr != builtin.StringAttr(selected[name].sha256)
                                   for name, attr in units.data.items()):
        raise InterfaceError("placed MLIR design table does not match the selected designs")
    calls = dispatches(module)
    by_call = {dispatch.call: dispatch for dispatch in calls}
    counts, contractions = {}, {}
    for dispatch in calls:
        owner = dispatch.call.parent_op()
        while not isinstance(owner, (func.FuncOp, scf.ForOp)):
            owner = owner.parent_op()
        function = dispatch.function
        placement = function.attributes[PLACEMENT]
        if (not isinstance(placement, builtin.DictionaryAttr) or function.sym_visibility != builtin.StringAttr("private")
                or len(function.body.blocks) != 1 or not isinstance(dispatch.block.last_op, func.ReturnOp)):
            raise InterfaceError("placed calls require a private, single-block tensor function")
        attrs = dispatch.attributes
        if "kind" in attrs and not (dispatch.is_tile or dispatch.is_elementwise):
            raise InterfaceError("unrecognized placed computation kind")
        unit, mapping = (attrs.get(key) for key in ("unit", "mapping"))
        if (not isinstance(unit, builtin.StringAttr) or unit.data not in units.data
                or not isinstance(mapping, builtin.StringAttr)):
            raise InterfaceError("placed computation requires a declared unit and mapping")
        unit = unit.data
        if attrs.get("kind") == builtin.StringAttr("tile") and attrs.get("design_sha256") != units.data[unit]:
            raise InterfaceError("placed tile design digest differs from the module's unit pin")
        sites = attrs.get("sites")
        if not isinstance(sites, builtin.ArrayAttr) or not all(isinstance(site, builtin.StringAttr) for site in sites):
            raise InterfaceError("placed computation requires source sites")
        if (tuple(dispatch.call.operand_types) != function.function_type.inputs.data
                or tuple(dispatch.call.result_types) != function.function_type.outputs.data
                or tuple(dispatch.block.last_op.operand_types) != function.function_type.outputs.data):
            raise InterfaceError("placed call signature disagrees with its computation")
        for key, arity in (("resident", len(dispatch.call.operands)), ("resident_results", len(dispatch.call.results))):
            ids = attrs.get(key)
            if (not isinstance(ids, builtin.DenseArrayBase) or ids.elt_type != builtin.i64
                    or not set(ids.get_values()) <= set(range(arity))):
                raise InterfaceError(f"invalid placed {key} indices")
        if isinstance(owner, scf.ForOp) and (
                attrs.keys() & {"kind", "schedule", "retain"}
                or attrs["resident_results"].get_values()
                or dispatch.projections() != [structured.Product((0, 1), None, False)]):
            raise InterfaceError("checked loops require a single materialized raw contraction")
        for index in attrs["resident_results"].get_values():
            result = dispatch.call.results[index]
            if not result.uses or any(use.operation not in by_call or use.operation.parent is not dispatch.call.parent
                                     or by_call[use.operation].attributes.get("unit") != attrs["unit"]
                                     for use in result.uses):
                raise InterfaceError("resident result must have only consumers on the same unit")
        is_tile = attrs.get("kind") == builtin.StringAttr("tile")
        _check_tensor_body(dispatch.block, allow_scalar_loops=is_tile)
        try:
            count = _verify_dispatch(dispatch, selected[unit] if designs is not None else None)
        except ValueError as exc:
            raise InterfaceError(str(exc)) from exc
        counts[unit] = counts.get(unit, 0) + 1
        contractions[unit] = contractions.get(unit, 0) + count
    from merlin.compiler.interface.tiles import verify_reuse

    verify_reuse(module, designs, placed=tile_calls(calls), attribute=REUSE)
    try:
        module.verify()
    except VerifyException as exc:
        raise InterfaceError("invalid standard MLIR in placed program") from exc
    entry = ir.entry_function(module).body.block
    return {"dispatches": counts, "contractions": contractions,
            "host_ops": sum(op not in by_call for op in entry.ops) - 1}


def _verify_dispatch(dispatch, design):
    from merlin.compiler.discovery.padded_dot import has_raw_readout
    from merlin.contracts.numerics.arithmetic import bounded_signed_dot

    attrs = dispatch.attributes
    mapping = attrs["mapping"].data
    if dispatch.is_elementwise:
        from merlin.compiler.interface.elementwise import mapping as require_mapping

        if (attrs.keys() - {"unit", "mapping", "sites", "kind", "resident", "resident_results"}
                or any(attrs[key].get_values() for key in ("resident", "resident_results"))):
            raise InterfaceError("elementwise dispatch requires a materialized host boundary and no extra schedule metadata")
        observed = dispatch.elementwise()
        if design is not None:
            require_mapping(design, mapping, observed)
        return 0
    if attrs.get("kind") == builtin.StringAttr("tile"):
        from merlin.common.digest import is_sha256
        from merlin.compiler.interface.tiles import verify_tile

        if not is_sha256(getattr(attrs.get("contract_sha256"), "data", None)):
            raise InterfaceError("placed tile requires a numerical contract digest")
        if design is not None:
            verify_tile(dispatch.call, design, attributes=attrs)
            expected = tile_region(design, mapping, dispatch.block.arg_types).block
            if not ir.same_typed_graph(expected, dispatch.block):
                raise InterfaceError("placed tile body disagrees with the bound numerical contract")
        return 1
    if attrs.get("schedule") is not None:
        if attrs["schedule"] != builtin.StringAttr("direct_convolution") or "retain" in attrs:
            raise InterfaceError("invalid placed convolution schedule")
        geometry = dispatch.window().window
        if design is not None and (
            mapping not in design.software["mappings"] or not has_raw_readout(design, mapping)
            or not bounded_signed_dot(design, mapping, prod(geometry.kernel) * geometry.input_shape[-1])
        ):
            raise InterfaceError("placed convolution requires a bounded signed-dot mapping with a raw readout")
        if design is not None and len(dispatch.call.operands) == 3:
            from merlin.contracts.numerics.readout import SCALED

            bindings = design.software["readout_bindings"][mapping]
            if (not any("bias_preload" in binding for binding in bindings.values())
                    or not any(design.numerics["readouts"][name]["steps"] == SCALED for name in bindings)):
                raise InterfaceError("biased placed convolution requires bias preload and scaled readout")
        return 1
    if "window" in attrs:
        raise InterfaceError("window metadata requires direct convolution")
    products = dispatch.projections()
    if design is not None:
        structured.check_mapping(dispatch.call, products, design, attributes=attrs)
    return len(products)
