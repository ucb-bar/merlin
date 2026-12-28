"""Placement carried by standard MLIR calls and private tensor functions."""

from dataclasses import dataclass
from functools import partial
from math import prod

from xdsl.dialects import builtin, func, scf, tensor
from xdsl.ir import Block, ParametrizedAttribute, Region
from xdsl.utils.exceptions import VerifyException

from merlin.common.placed_ir import PLACEMENT, REUSE, UNITS
from merlin.compiler.discovery.convolution_window import Convolution
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, _check_tensor_body, structured
from merlin.compiler.interface.tiles import PINS
from merlin.compiler.placement import loop as loop_scope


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
    def is_move(self) -> bool:
        return self.attributes.get("kind") == builtin.StringAttr("move")

    @property
    def is_device_float(self) -> bool:
        return self.attributes.get("kind") == builtin.StringAttr("device_float")

    @property
    def is_boundary(self) -> bool:
        """A computation whose operands and results all cross the host boundary."""
        return self.is_elementwise or self.is_move or self.is_device_float

    @property
    def requires_command_proof(self) -> bool:
        return self.is_boundary or (not self.is_tile and bool(
            isinstance(self.call.parent_op(), (scf.IfOp, scf.ForOp)) or self.schedule or self.retained_operand
            or any(product.scale is not None for product in self.projections())))

    def elementwise(self):
        from merlin.compiler.interface.elementwise import recognize

        return recognize(self.block)

    def moves(self):
        from merlin.compiler.interface.moves import recognize

        return recognize(self.block)

    def device_float(self):
        from merlin.compiler.interface.device_float import recognize

        return recognize(self.block)

    def window(self) -> Convolution:
        return structured.window(self.call, block=self.block, attributes=self.attributes)

    def window_readout(self) -> structured.WindowReadout:
        return structured.window_readout(self.block)

    def projections(self) -> list[structured.Product]:
        """Expose one product contract for every output, including original-window DMA."""
        if self.schedule:
            readout = self.window_readout()
            bias = 2 if len(self.call.operands) == 3 else None
            return [structured.Product((0, 1), readout.scale, readout.relu, bias)]
        return structured.projections(self.call, block=self.block, attributes=self.attributes, scaled_only=False)


def function_names(module):
    return {op.sym_name.data for op in module.ops if isinstance(op, func.FuncOp)}


def insert(module, operands, result_types, region, attributes, *, names=None):
    """Define the private computation, named outside ``names``, and return its detached call site."""
    names = function_names(module) if names is None else names
    index = len(names)
    while (name := f"__merlin_dispatch_{index}") in names:
        index += 1
    names.add(name)
    function = func.FuncOp(name, ([value.type for value in operands], result_types), region, visibility="private")
    function.attributes[PLACEMENT] = builtin.DictionaryAttr(attributes)
    module.body.block.add_op(function)
    return func.CallOp(name, operands, result_types)


def insert_boundary(module, operands, region, unit, mapping, kind, sites=(), *, names=None, sha256=None):
    """Place a computation whose operands and results all cross the host boundary, with the digest of its moves."""
    empty = builtin.DenseArrayBase.from_list(builtin.i64, [])
    attributes = {"unit": builtin.StringAttr(unit), "mapping": builtin.StringAttr(mapping),
                  "kind": builtin.StringAttr(kind), "sites": builtin.ArrayAttr(map(builtin.StringAttr, sites)),
                  "resident": empty, "resident_results": empty}
    if sha256 is not None:
        attributes["sha256"] = builtin.StringAttr(sha256)
    return insert(module, operands, region.block.last_op.operand_types, region, attributes, names=names)


def tile_region(design, mapping, types, *, host=False):
    from merlin.compiler.lower.quant.tile_body import emit

    body = Block(arg_types=types)
    body.add_op(func.ReturnOp(emit(body, design, mapping, host=host)))
    return Region(body)


def insert_tile(module, design, mapping, operands, output, pins, *, names=None, shared=None):
    """Place one bound tile. ``shared`` maps pins and types to the definition an equal earlier tile made."""
    key = (*pins.items(), *(value.type for value in operands), output)
    if shared is not None and key in shared:
        return func.CallOp(shared[key], operands, [output])
    attrs = dict(pins, kind=builtin.StringAttr("tile"), sites=builtin.ArrayAttr([]),
                 resident=builtin.DenseArrayBase.from_list(builtin.i64, []),
                 resident_results=builtin.DenseArrayBase.from_list(builtin.i64, []))
    region = tile_region(design, mapping, [value.type for value in operands])
    call = insert(module, operands, [output], region, attrs, names=names)
    if shared is not None:
        shared[key] = call.callee
    return call


def materialize_tiles(module, designs, recipe, *, host=(), shared_tiles=False):
    """Place the bound tiles. With ``shared_tiles``, equal tiles of straight code share one definition."""
    from merlin.compiler.interface.tiles import materialize_tiles

    # Later placement can add calls inside control flow, where each definition keeps one call.
    straight = shared_tiles and not host and not any(isinstance(op, (scf.IfOp, scf.ForOp)) for op in ir.entry_function(module).walk())
    return materialize_tiles(module, designs, recipe, host=host, device=partial(
        insert_tile, names=function_names(module), shared={} if straight else None))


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


def _shareable(function):
    """Only a bound tile without source sites or residency can serve several calls."""
    attrs, empty = function.attributes[PLACEMENT], builtin.DenseArrayBase.from_list(builtin.i64, [])
    return (isinstance(attrs, builtin.DictionaryAttr) and attrs.data.get("kind") == builtin.StringAttr("tile")
            and attrs.data.get("sites") == builtin.ArrayAttr([])
            and all(attrs.data.get(key) == empty for key in ("resident", "resident_results")))


def dispatches(module):
    """Resolve placed calls in lexical order from the entry and its checked SCF scopes."""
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
        for field, attr in (*((None, attr) for attr in op.attributes.values()), *op.properties.items()):
            for ref in _symbol_references(attr):
                name = ref.root_reference.data
                if name not in definitions:
                    continue
                if (not isinstance(op, func.CallOp) or not supports_device_scope(op, block)
                        or field != "callee" or ref.nested_references
                        or name in bound and not _shareable(definitions[name])):
                    raise InterfaceError("a placed computation requires one direct entry-block call site or checked SCF scope")
                calls.append(Dispatch(op, definitions[name]))
                bound.add(name)
    if len(calls) > len(bound) and any(row.call.parent is not block for row in calls):
        raise InterfaceError("a repeated placed tile requires one direct entry-block call site for each call")
    if bound != definitions.keys():
        raise InterfaceError("placed computations must have a call in the entry or a checked SCF scope")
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
    """Admit existing synchronous scalar recurrences."""
    return (loop_scope.eligible_loop(loop)
            and all(isinstance(value.type, (builtin.IndexType, builtin.IntegerType)) for value in loop.iter_args))


def supports_device_scope(op, entry, *, inputs=None, results=None, tensor_loops=True):
    """Check a static call scope and prove every live value across a loop backedge."""
    structured, loop = loop_scope.enclosing_loop(op, entry)
    if not structured:
        return False
    if loop is None:
        return True
    if not loop_scope.eligible_loop(loop):
        return False
    operands = op.operands if inputs is None else inputs
    outputs = op.results if results is None else results
    if not scalar_loop(loop):
        return tensor_loops and loop_scope.recurrence(loop, op, entry, operands, outputs) is not None
    return (len(operands) == 2 and operands[0] is not operands[1] and len(outputs) == 1
            and all(loop_scope.borrowed(value, entry) and loop_scope.dense_matrix(value) for value in operands)
            and loop_scope.dense_matrix(outputs[0]) and bool(outputs[0].uses)
            and all(isinstance(use.operation, tensor.ExtractOp) and use.index == 0
                    and use.operation.parent is op.parent and op.is_before_in_block(use.operation)
                    for use in outputs[0].uses)
            and loop_scope.pure_host_loop(loop, candidate=op, entry=entry, outputs=outputs))


def adapt_tile_panel(module, design):
    """Upgrade a validated historical tile panel using the same numerical lowering as captures."""
    from xdsl.rewriter import Rewriter

    from merlin.compiler.interface import verify as verify_legacy
    from merlin.compiler.interface.tiles import REUSE as LEGACY_REUSE, TILE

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


def verify(module, designs=None, *, tiles=None):
    """Verify the isolated functions, placement metadata, target arithmetic, and the order of the source ``tiles``."""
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
    counts, contractions, pins, checked = {}, {}, {}, {}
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
        if "kind" in attrs and not (dispatch.is_tile or dispatch.is_boundary):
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
        if function not in checked:
            _check_tensor_body(dispatch.block, allow_scalar_loops=dispatch.is_tile)
            try:
                checked[function] = _verify_dispatch(dispatch, selected[unit] if designs is not None else None, pins)
            except ValueError as exc:
                raise InterfaceError(str(exc)) from exc
        counts[unit] = counts.get(unit, 0) + 1
        contractions[unit] = contractions.get(unit, 0) + checked[function]
    from merlin.compiler.interface.tiles import verify_reuse

    placed = tile_calls(calls)
    if tiles is not None and ([[attrs[key].data for key in PINS] for attrs in placed.values()]
                  != [[row[key] for key in PINS] for row in tiles if row["placement"] != "host"]):
        raise InterfaceError("placed tiles differ from the source tiles")
    verify_reuse(module, designs, placed=placed, attribute=REUSE)
    try:
        ir.verify(module)
    except VerifyException as exc:
        raise InterfaceError("invalid standard MLIR in placed program") from exc
    entry = ir.entry_function(module).body.block
    return {"dispatches": counts, "contractions": contractions,
            "host_ops": sum(op not in by_call for op in entry.ops) - 1}


def _verify_dispatch(dispatch, design, pins):
    from merlin.compiler.discovery.padded_dot import has_raw_readout
    from merlin.contracts.numerics.arithmetic import bounded_signed_dot

    attrs = dispatch.attributes
    mapping = attrs["mapping"].data
    if dispatch.is_boundary:
        known = {"unit", "mapping", "sites", "kind", "resident", "resident_results"}
        if (attrs.keys() - (known | {"sha256"} if dispatch.is_move else known)
                or any(attrs[key].get_values() for key in ("resident", "resident_results"))):
            raise InterfaceError(f"{attrs['kind'].data} dispatch requires a materialized host boundary and no extra "
                                 "schedule metadata")
    if dispatch.is_move:
        from merlin.compiler.interface.moves import mapping as require_moves

        moves = dispatch.moves()
        if attrs.get("sha256") != builtin.StringAttr(moves.sha256):
            raise InterfaceError("a move dispatch differs from the moves that the backend marked")
        if design is not None:
            require_moves(design, mapping, moves)
        return 0
    if dispatch.is_device_float:
        from merlin.compiler.interface.device_float import FloatProduct, mapping as require_float

        found = dispatch.device_float() if design is None else require_float(design, mapping, dispatch.block)
        return int(isinstance(found, FloatProduct))
    if dispatch.is_elementwise:
        from merlin.compiler.interface.elementwise import mapping as require_mapping, recognize

        if design is None:
            dispatch.elementwise()
        else:
            declared = design.software.get("elementwise_mappings", {}).get(mapping)
            if declared is None:
                raise InterfaceError("elementwise dispatch requires a declared elementwise mapping")
            operations = design.numerics["elementwise"][declared["semantics"]]["operations"]
            require_mapping(design, mapping, recognize(dispatch.block, operations))
        return 0
    if attrs.get("kind") == builtin.StringAttr("tile"):
        from merlin.common.digest import is_sha256
        from merlin.compiler.interface.tiles import verify_tile

        if not is_sha256(getattr(attrs.get("contract_sha256"), "data", None)):
            raise InterfaceError("placed tile requires a numerical contract digest")
        if attrs.keys() != {*PINS, "kind", "sites", "resident", "resident_results"}:
            raise InterfaceError("placed tile requires its pins and no extra schedule metadata")
        if design is not None:
            verify_tile(dispatch.call, design, attributes=attrs, expected=pins)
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
        if design is not None:
            from merlin.contracts.numerics.readout import SCALED, GroupedScale

            bindings = design.software["readout_bindings"][mapping]
            readout = dispatch.window_readout()
            if len(dispatch.call.operands) == 3 and not any("bias_preload" in row for row in bindings.values()):
                raise InterfaceError("a biased convolution requires a bias preload")
            if readout.scale is not None and not any(design.numerics["readouts"][name]["steps"] == SCALED
                               and (not readout.relu or "relu_after_narrow" in binding)
                               and (not isinstance(readout.scale, GroupedScale)
                                    or readout.scale.fits(binding["scale_columns"]))
                               for name, binding in bindings.items()):
                raise InterfaceError("a narrowed convolution requires a scaled readout")
        return 1
    if "window" in attrs:
        raise InterfaceError("window metadata requires direct convolution")
    products = dispatch.projections()
    if design is not None:
        structured.check_mapping(dispatch.call, products, design, attributes=attrs)
    return len(products)
