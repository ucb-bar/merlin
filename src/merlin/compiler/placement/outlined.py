"""Placement carried by standard MLIR calls and private tensor functions."""

from dataclasses import dataclass
from math import prod

from xdsl.dialects import builtin, func, scf
from xdsl.ir import Block, Region
from xdsl.rewriter import Rewriter
from xdsl.utils.exceptions import VerifyException

from merlin.common.placed_ir import PLACEMENT, REUSE, UNITS
from merlin.compiler.discovery.convolution_window import Convolution
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, _check_tensor_body, structured
from merlin.compiler.placement import loop as loop_scope
from merlin.compiler.placement.loop import (
    in_conditional_scope as in_conditional_scope,
    scalar_loop as scalar_loop,
    supports_device_scope as supports_device_scope,
)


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
    def is_operation(self) -> bool:
        return self.attributes.get("kind") == builtin.StringAttr("operation")

    @property
    def requires_command_proof(self) -> bool:
        return self.is_elementwise or (not self.is_tile and not self.is_operation and bool(
            isinstance(self.call.parent_op(), (scf.IfOp, scf.ForOp)) or self.schedule or self.retained_operand
            or any(product.scale is not None for product in self.projections())))

    def elementwise(self):
        from merlin.compiler.interface.elementwise import recognize

        return recognize(self.block)

    def step(self):
        """What a placed operation of the ISA computes (:class:`merlin.compiler.interface.operation.Step`)."""
        from merlin.compiler.interface.operation import step_of

        return step_of(self.block, self.attributes)

    def window(self) -> Convolution:
        return structured.window(self.call, block=self.block, attributes=self.attributes)

    def projections(self) -> list[structured.Product]:
        return structured.projections(self.call, block=self.block, attributes=self.attributes, scaled_only=False)


def insert(module, operands, result_types, region, attributes):
    """Define the private computation and return its detached call site. ``region`` is one, or a function that returns it. Then
    an equal computation of the module is called instead, and its function is not made again."""
    signature = func.FunctionType.from_lists([value.type for value in operands], result_types)
    if callable(region):
        for op in module.ops:
            if (isinstance(op, func.FuncOp) and op.function_type == signature
                    and op.attributes.get(PLACEMENT) == builtin.DictionaryAttr(attributes)):
                return func.CallOp(op.sym_name.data, operands, result_types)
        region = region()
    names = {op.sym_name.data for op in module.ops if isinstance(op, func.FuncOp)}
    index = len(names)
    while (name := f"__merlin_dispatch_{index}") in names:
        index += 1
    function = func.FuncOp(name, signature, region, visibility="private")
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
    return insert(module, operands, [output], lambda: tile_region(design, mapping, [value.type for value in operands]), attrs)


def erase_functions(rows):
    """Remove the functions of placed calls that are gone. Several calls can share one."""
    for function in dict.fromkeys(row.function for row in rows):
        Rewriter.erase_op(function)


def materialize_tiles(module, designs, recipe, *, host=()):
    from merlin.compiler.interface.tiles import materialize_tiles

    return materialize_tiles(module, designs, recipe, host=host, device=insert_tile)


def stamp(module, units, tiles=()):
    selected = units | {tile["unit"]: tile["design_sha256"] for tile in tiles}
    module.attributes[UNITS] = builtin.DictionaryAttr({key: builtin.StringAttr(value) for key, value in selected.items()})


def dispatches(module):
    """Resolve unique placed calls in the entry and its checked SCF scopes."""
    ir.entry_function(module)
    try:
        return [Dispatch(call, function) for call, function in loop_scope.placed_calls(module)]
    except ValueError as exc:
        raise InterfaceError(str(exc)) from exc


def adapt_tile_panel(module, design):
    """Upgrade a validated historical tile panel using the same numerical lowering as captures."""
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
    counts, contractions, verified = {}, {}, {}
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
        if "kind" in attrs and not (dispatch.is_tile or dispatch.is_elementwise or dispatch.is_operation):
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
        if function not in verified:
            _check_tensor_body(dispatch.block, allow_scalar_loops=dispatch.is_tile)
            try:
                verified[function] = _verify_dispatch(dispatch, selected[unit] if designs is not None else None)
            except ValueError as exc:
                raise InterfaceError(str(exc)) from exc
        count = verified[function]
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
        from merlin.compiler.interface.elementwise import mapping as require_mapping, recognize

        if (attrs.keys() - {"unit", "mapping", "sites", "kind", "resident", "resident_results"}
                or any(attrs[key].get_values() for key in ("resident", "resident_results"))):
            raise InterfaceError("elementwise dispatch requires a materialized host boundary and no extra schedule metadata")
        if design is None:
            dispatch.elementwise()
        else:
            declared = design.software.get("elementwise_mappings", {}).get(mapping)
            if declared is None:
                raise InterfaceError("elementwise dispatch requires a declared elementwise mapping")
            operations = design.numerics["elementwise"][declared["semantics"]]["operations"]
            require_mapping(design, mapping, recognize(dispatch.block, operations))
        return 0
    if dispatch.is_operation:
        from merlin.compiler.interface.operation import check
        from merlin.contracts.isa.realize import Device

        step = dispatch.step()
        if design is not None:
            check(step, Device(design).offers)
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
