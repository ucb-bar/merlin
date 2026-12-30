"""Make each placed region a ``merlin_iface.dispatch`` and record what crosses the boundary.

A region's operations are replaced at a verified insertion point by one dispatch
whose operands are the values the region reads (activations, stored weights, a bias) and
whose results are the values the rest of the program reads. Its body states the region's
computation in standard MLIR for opt-in window and scaled projection dispatches, or
in ``merlin_iface`` operations for the original format. Everything else stays on the host.

A region is outlined only when that is exact as a program transformation: none of its
intermediate values is read outside it, and every reader of its results comes after it. A
region that fails this is refused before anything is changed.
"""

from __future__ import annotations

from dataclasses import replace
from math import isfinite, prod
from typing import Any

from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import (
    ArrayAttr,
    DenseArrayBase,
    DenseIntOrFPElementsAttr,
    DictionaryAttr,
    Float32Type,
    FloatAttr,
    IntegerType,
    StringAttr,
    TensorType,
    i64,
)
from xdsl.ir import Block, BlockArgument, Operation, Region
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.interface import COMMIT, CONV2D, DISPATCH, MATMUL, YIELD, op_name
from merlin.compiler.interface.window import attributes as window_attributes
from merlin.compiler.normalize.canonical import eliminate_dead
from merlin.contracts.numerics.readout import GroupedScale

#: Bundle argument kinds stored in the bundle. A program is a pure function (state such as a
#: cache arrives as an ``input`` through a session binding), so these never change between calls.
STORED = ("parameter", "buffer", "constant")
ANCHOR = "prov.int8_conversion"
PACKING = {"row_stack", "column_stack", "batch_products", "row_batches"}


class OutlineError(ValueError):
    """A placed region whose outlining would not be exact."""


_CONTEXT = None


def _op(name: str, **fields: Any) -> Operation:
    global _CONTEXT
    if _CONTEXT is None:
        _CONTEXT = ir.context()
    return _CONTEXT.get_op(name).create(**fields)


def _strings(values: list[str]) -> ArrayAttr:
    return ArrayAttr([StringAttr(v) for v in values])


def contraction_boundary(ops: list[Any], region: dict[str, Any]) -> tuple[list[list[Any]], list[Any], list[Any]]:
    """Per product (lhs, rhs, bias or None, epilogue, scale, anchor), the region's outputs, and its operations."""
    members = [ops[i] for i in region["ops"]]
    parameters = region["parameters"]
    if "products" in region:
        entries = [contraction_boundary(ops, product) for product in region["products"]]
        return [entry[0][0] for entry in entries], [entry[1][0] for entry in entries], members
    if parameters.keys() & (PACKING | {"retain"}):
        products = [[m.inputs[0], m.inputs[1], None, [], None, None] for m in members]
        return products, [m.results[0] for m in members], members
    contraction = members[0]
    bias = None
    if "bias_argument" in parameters:
        if "direct_convolution" in parameters:
            from merlin.compiler.discovery.convolution_epilogue import epilogue
            from merlin.compiler.discovery.convolution_window import match, whole_window

            window = whole_window(contraction) or match(*contraction.inputs, contraction.results[0])
            if window is not None and not window.transpose_output:
                bias = next(op for op in members[1:] if op.name == "linalg.generic").inputs[1]
            else:
                fused = epilogue(window, contraction.results[0]) if window is not None else None
                if fused is None or fused.members != tuple(members[1:]):
                    raise OutlineError("selected convolution epilogue no longer matches")
                bias = fused.bias
        else:
            bias = members[1].inputs[1]
    epilogue = (["relu"] if parameters.get("relu") else []) + (["scale"] if "scale" in parameters else [])
    anchor = members[-1].attributes.get(ANCHOR) if "scale" in parameters else None
    scale = parameters.get("scale")
    if isinstance(scale, dict):
        scale = GroupedScale(scale["columns"], tuple(scale["values"]))
    product = [contraction.inputs[0], contraction.inputs[1], bias, epilogue, scale, anchor]
    return [product], [members[-1].results[0]], members


def _attributes(unit, region, sites, operands, kinds):
    resident = [i for i, v in enumerate(operands) if kinds.get(_argument_index(v)) in STORED]
    attrs = {"unit": StringAttr(unit), "mapping": StringAttr(region["mapping"]), "sites": _strings(sites),
             "resident": DenseArrayBase.from_list(i64, resident),
             "resident_results": DenseArrayBase.from_list(i64, []),
             "prov.original_sites": _strings(region["original_sites"])}
    if "direct_convolution" in region["parameters"]:
        attrs["schedule"] = StringAttr("direct_convolution")
    if "retain" in region["parameters"]:
        attrs["retain"] = StringAttr(region["parameters"]["retain"])
    return attrs


def _dispatch(unit: str, region: dict[str, Any], sites: list[str], products, output_types, kinds, *, convolution=None) -> Operation:
    operands: list[Any] = []
    for value in (v for p in products for v in p[:3] if v is not None):
        if all(value is not o for o in operands):
            operands.append(value)
    block = Block(arg_types=[v.type for v in operands])
    inner = {id(v): a for v, a in zip(operands, block.args, strict=True)}
    compute, geometry = (MATMUL, {}) if convolution is None else (CONV2D, window_attributes(convolution))
    yielded = []
    for (lhs, rhs, bias, epilogue, scale, anchor), output_type in zip(products, output_types, strict=True):
        acc_type = _with_element(output_type, "i32")
        args = [inner[id(lhs)], inner[id(rhs)]] + ([inner[id(bias)]] if bias is not None else [])
        accumulator = _op(compute, operands=args, result_types=[acc_type], attributes=geometry)
        attributes: dict[str, Any] = {"epilogue": _strings(epilogue)}
        if scale is not None:
            if not isinstance(scale, float):
                raise OutlineError("one scale per output group requires a placed function")
            attributes["scale"] = FloatAttr(scale, Float32Type())
        if anchor is not None:
            attributes[ANCHOR] = anchor
        commit = _op(COMMIT, operands=[accumulator.results[0]], result_types=[output_type], attributes=attributes)
        block.add_ops([accumulator, commit])
        yielded.append(commit.results[0])
    block.add_op(_op(YIELD, operands=yielded))
    return _op(DISPATCH, operands=operands, result_types=output_types,
               attributes=_attributes(unit, region, sites, operands, kinds),
               regions=[Region(block)])


def _window_view(result, output, convolution, point):
    """View positions by filters as the NHWC or NCHW image that ``output`` was."""
    from xdsl.dialects.builtin import IntegerAttr
    from xdsl.dialects.linalg.ops import TransposeOp

    n, h, w, f = image = (convolution.window.input_shape[0], *convolution.window.output_spatial, convolution.filters)
    element = output.type.element_type
    groups = ArrayAttr([ArrayAttr([IntegerAttr(i, i64) for i in axes]) for axes in ((0, 1, 2), (3,))])
    view = tensor.ExpandShapeOp(result, [], groups, image, TensorType(element, image))
    Rewriter.insert_op(view, point)
    if isinstance(output.owner, TransposeOp):
        return view.result
    empty = tensor.EmptyOp([], TensorType(element, (n, f, h, w)))
    channels_first = TransposeOp(view.result, empty.tensor, DenseArrayBase.from_list(i64, [0, 3, 1, 2]), output.type)
    Rewriter.insert_op([empty, channels_first], point)
    return channels_first.results[0]


def _column_constant(value):
    """Use one dense literal for joined FP32 columns proved constant by discovery."""
    from merlin.compiler.discovery.contraction import literal_columns

    if (not isinstance(value.owner, tensor.ConcatOp)
            or not isinstance(value.type.element_type, Float32Type)
            or not value.type.has_static_shape()):
        return None
    columns = literal_columns(value)
    if columns is None or not all(map(isfinite, columns)):
        return None
    constant = arith.ConstantOp(DenseIntOrFPElementsAttr.from_list(value.type, columns))
    constant.attributes.update(value.owner.attributes)
    return constant


def _structured_dispatch(unit, region, sites, products, outputs, result_types, members, kinds, convolution, *,
                         module=None, names=None):
    from merlin.compiler.interface.structured import canonicalize_projection_exits, window_body
    from merlin.compiler.normalize.canonical import eliminate_dead_block, pure

    operands = list(dict.fromkeys(v for product in products for v in product[:3] if v is not None))
    block = Block(arg_types=[v.type for v in operands])
    attrs = _attributes(unit, region, sites, operands, kinds)

    def end(values):
        if module is not None:
            from xdsl.dialects.func import ReturnOp

            return ReturnOp(*values)
        return _op(YIELD, operands=values)

    if convolution is not None:
        *_, epilogue, scale, _ = products[0]
        attrs["window"] = window_body(block, convolution, end, rectified="relu" in epilogue, scale=scale)
    else:
        mapper = dict(zip(operands, block.args, strict=True))
        selected = set(members)

        def clone(op):
            for child in op.walk():
                for value in child.operands:
                    if value in mapper or op.is_ancestor(value.owner):
                        continue
                    owner = value.owner
                    if owner not in selected and (literal := _column_constant(value)) is not None:
                        block.add_op(literal)
                        mapper[value] = literal.result
                        continue
                    if owner in selected or getattr(owner, "name", None) in {
                        "arith.constant", "tensor.concat", "tensor.empty", "tensor.splat", "linalg.fill",
                    }:
                        clone(owner)
                    else:
                        raise OutlineError(f"{sites}: structured projection has an unexpected captured operand")
            block.add_op(op.clone(mapper))

        for member in members:
            if any(value not in mapper for value in member.results):
                clone(member)
        block.add_op(end([mapper[value] for value in outputs]))
        if any(product[4] == 1.0 for product in products):
            canonicalize_projection_exits(block)
            eliminate_dead_block(block, pure)
    if module is not None:
        from merlin.compiler.placement.outlined import insert

        return insert(module, operands, result_types, Region(block), attrs, names=names)
    attrs["body"] = StringAttr("structured")
    return _op(DISPATCH, operands=operands, result_types=result_types,
               attributes=attrs, regions=[Region(block)])


def _group_products(unit, region, sites, products, outputs, kinds, point, *, module=None, names=None):
    from xdsl.dialects.builtin import IntegerAttr

    def insert(op):
        Rewriter.insert_op(op, point)
        return op.results[0]

    parameters = region["parameters"]
    # Concatenation changes the row domain only. A single pointwise
    # readout can serve every slice iff the epilogues agree exactly.
    _, _, _, epilogue, scale, _ = products[0]
    for _, _, bias, steps, factor, anchor in products:
        if (bias is not None or anchor is not None or steps != epilogue or factor != scale
                or (scale is not None and ("row_stack" not in parameters or not isinstance(scale, float)))):
            raise OutlineError(f"{sites}: packed projections require a common, unanchored row readout")
    row_batches = parameters.get("row_batches")
    batch = len(row_batches) if row_batches else len(products)
    batched = "batch_products" in parameters or row_batches is not None
    columns = "column_stack" in parameters
    groups = ArrayAttr([ArrayAttr([IntegerAttr(i, i64) for i in axes]) for axes in ((0,1), (2,))])

    def pack(values, axis=0, expand=batched):
        first = values[0].type
        shape = list(first.get_shape())
        shape[axis] = sum(v.type.get_shape()[axis] for v in values)
        flat = TensorType(first.element_type, shape)
        packed = insert(tensor.ConcatOp(values, axis, flat))
        if expand:
            shape = (batch, shape[0] // batch, shape[1])
            return insert(tensor.ExpandShapeOp(packed, [], groups, shape, TensorType(first.element_type, shape)))
        return packed

    lhs = products[0][0] if columns else pack([product[0] for product in products])
    weights = [product[1] for product in products]
    if row_batches:
        weights = weights[::row_batches[0]]
    rhs = pack(weights, int(columns)) if batched or columns else weights[0]
    output_shape = (*lhs.type.get_shape()[:-1], rhs.type.get_shape()[-1])
    output_type = TensorType(outputs[0].type.element_type, output_shape)
    if module is None:
        dispatch = _dispatch(unit, region, sites, [[lhs, rhs, None, epilogue, scale, None]], [output_type], kinds)
    else:
        from xdsl.dialects.func import ReturnOp

        from merlin.compiler.interface.structured import relu, scaled_readout, signed_dot
        from merlin.compiler.placement.outlined import insert as define_dispatch

        operands = [lhs, rhs]
        block = Block(arg_types=[value.type for value in operands])
        result = signed_dot(block, *block.args)
        if "relu" in epilogue:
            result = relu(block, result)
        if scale is not None:
            result = scaled_readout(block, result, scale)
        block.add_op(ReturnOp(result))
        dispatch = define_dispatch(module, operands, [output_type], Region(block),
                                   _attributes(unit, region, sites, operands, kinds), names=names)
    flat = insert(dispatch)
    if batched:
        flat_type = TensorType(output_type.element_type, (batch*output_shape[1], output_shape[2]))
        flat = insert(tensor.CollapseShapeOp.create(operands=[flat], result_types=[flat_type],
                                                   properties={"reassociation": groups}))
    results = []
    offset = 0
    for output in outputs:
        size = output.type.get_shape()
        results.append(insert(tensor.ExtractSliceOp.from_static_parameters(flat, [0, offset] if columns else [offset, 0],
                                                                          size)))
        offset += size[int(columns)]
    return dispatch, results


def _with_element(value_type: Any, element: str) -> Any:
    return TensorType(IntegerType(int(element[1:])), value_type.get_shape())


def _argument_index(value: Any) -> int | None:
    return value.index if isinstance(value, BlockArgument) else None


def _elementwise_dispatch(module, unit, region, sites, members, positions, names, trace_origins, designs):
    from merlin.compiler.discovery.elementwise import computation
    from merlin.compiler.interface.elementwise import emit_binary
    from merlin.compiler.placement.outlined import insert_boundary

    sources, recovered, body = computation(members[-1], positions, shared_setup=trace_origins)
    if recovered != tuple(members):
        raise OutlineError(f"{sites}: the selected elementwise region changed before outlining")
    lane = region["parameters"]["elementwise"]
    binary = lane.get("nan") is not None and lane["operation"] in ("add", "multiply")
    if members[-1].doc is None and (binary or lane.get("rounding") == "function"):
        block = Block(arg_types=[source.type for source in sources])
        if binary:
            rhs = lane.get("immediate_bits")
            empty, compute = emit_binary({"operations": [lane["operation"]], **lane}, block.args[0],
                                         block.args[-1] if rhs is None else rhs)
        else:
            from merlin.compiler.interface.functions import emit_function

            design = next((d for d in designs if d.name == unit), None)
            if design is None:
                raise OutlineError(f"{sites}: a lane function requires the selected design")
            rule = design.software["elementwise_mappings"][region["mapping"]]["semantics"]
            empty, compute = emit_function(design, rule, *block.args)
        compute.attributes.update(members[-1].attributes)
        if trace_origins:
            original = dict.fromkeys(site for op in members for site in op.attributes.get("prov.original_sites", ()))
            if original:
                compute.attributes["prov.original_sites"] = ArrayAttr(original)
        block.add_ops([empty, compute, func.ReturnOp(*compute.results)])
        body = Region(block)
    return insert_boundary(module, sources, body, unit, region["mapping"], "elementwise", sites, names=names)


def outline(function: Any, placed: list[tuple[str, dict[str, Any], list[str]]], kinds: dict[int, str],
            *, structured=False, module=None, block=None, trace_origins=False, designs=()) -> list[Operation]:
    """Replace every placed region of ``function`` by a dispatch; returns the dispatches in program order.

    ``placed`` holds (unit, region, site names), with region op indices into the function's
    top-level operations as they are now; ``kinds`` maps an argument index to its bundle kind.
    ``trace_origins`` says that a setup operation names every site that shares it.
    """
    from merlin.compiler.placement.outlined import function_names

    entry = function.body.block
    block = entry if block is None else block
    ops = list(block.ops)
    position = {op: i for i, op in enumerate(ops)}

    def computation(region):
        if not region["parameters"].keys() & {"elementwise", "moves"}:
            return contraction_boundary(ops, region)
        if module is None:
            raise OutlineError("elementwise and move dispatches require the placed-function representation")
        members = [ops[index] for index in region["ops"]]
        if "moves" in region["parameters"]:
            from merlin.compiler.discovery.moves import marked_outputs

            return (), marked_outputs(members), members
        return (), list(members[-1].results), members

    plans = []
    for unit, region, sites in placed:
        products, outputs, members = computation(region)
        inside = set(members)
        anchor = max(members, key=position.__getitem__)
        if region.get("derivation", {}).get("insert_before_first"):
            from xdsl.traits import is_side_effect_free

            first = min(members, key=position.__getitem__)
            if (not region["parameters"].keys() & (PACKING | {"retain"}) or "products" in region
                    or any(not is_side_effect_free(op) for op in ops[position[first]:position[anchor]]
                           if op not in inside)
                    or any(v.owner is not block and position.get(v.owner, len(ops)) >= position[first]
                           for product in products for v in product[:2])):
                raise OutlineError(f"{sites}: unsafe early dispatch insertion")
            anchor = first
        for member in members:
            for result in member.results:
                readers = [use.operation for use in result.uses]
                outside = [r for r in readers if _top(r, block) not in inside]
                if outside and all(result is not o for o in outputs):
                    raise OutlineError(f"{sites}: {member.name} is read outside its region")
                if any(position[_top(r, block)] < position[anchor] for r in outside):
                    raise OutlineError(f"{sites}: a result is read before the dispatch insertion point")
        plans.append((unit, region, sites, anchor))
    names = None if module is None else function_names(module)
    dispatches = []
    for unit, region, sites, anchor in plans:
        # Earlier dispatches may have replaced inputs of this region.
        products, outputs, members = computation(region)
        point = InsertPoint.before(anchor)
        if "elementwise" in region["parameters"]:
            dispatch = _elementwise_dispatch(module, unit, region, sites, members, position, names, trace_origins, designs)
            Rewriter.insert_op(dispatch, point)
            results = dispatch.results
        elif "moves" in region["parameters"]:
            from merlin.compiler.discovery.moves import computation as clone
            from merlin.compiler.placement.outlined import insert_boundary

            sources, body = clone(members, outputs)
            dispatch = insert_boundary(module, sources, body, unit, region["mapping"], "move", sites, names=names,
                                       sha256=region["parameters"]["moves"]["sha256"])
            Rewriter.insert_op(dispatch, point)
            results = dispatch.results
        elif region["parameters"].keys() & PACKING:
            dispatch, results = _group_products(unit, region, sites, products, outputs, kinds, point, module=module,
                                                  names=names)
        else:
            convolution = None
            if "direct_convolution" in region["parameters"]:
                from merlin.compiler.discovery.convolution_window import match, whole_window

                lhs, rhs, *tail = products[0]
                convolution = whole_window(members[0]) or match(lhs, rhs, members[0].results[0])
                if convolution is None:
                    raise OutlineError(f"{sites}: selected convolution window no longer matches")
                if tail[0] is not None or tail[2] is not None:
                    # The narrowing chain already exposes spatial rows by filter.
                    convolution = replace(convolution, transpose_output=False)
                products = [[convolution.image, convolution.weights, *tail]]
            types = [output.type for output in outputs]
            if convolution is not None and len(types[0].get_shape()) == 4:
                # A device writes positions by filters; the host views them as the image it had.
                positions = convolution.window.input_shape[0] * prod(convolution.window.output_spatial)
                types = [TensorType(types[0].element_type, (positions, convolution.filters))]
            params = region["parameters"]
            window_body = convolution is not None and (
                module is not None or not params.keys() & {"bias_argument", "scale", "relu"})
            projection_body = convolution is None and (
                module is not None or "scale" in params and "bias_argument" not in params
            )
            if (structured or module is not None) and (window_body or projection_body):
                dispatch = _structured_dispatch(unit, region, sites, products, outputs, types, members, kinds,
                                                convolution, module=module, names=names)
            else:
                if module is not None:
                    raise OutlineError(f"{sites}: placed functions do not yet support this dispatch form")
                dispatch = _dispatch(unit, region, sites, products, types, kinds, convolution=convolution)
            Rewriter.insert_op(dispatch, point)
            results = dispatch.results
            if types != [output.type for output in outputs]:
                results = [_window_view(result, output, convolution, point)
                           for result, output in zip(results, outputs, strict=True)]
        for output, result in zip(outputs, results, strict=True):
            output.replace_all_uses_with(result)
        for member in sorted(members, key=position.__getitem__, reverse=True):
            Rewriter.erase_op(member)
        dispatches.append(dispatch)
    if block is entry:
        eliminate_dead(function)
    attrs = {dispatch: dispatch.attributes for dispatch in dispatches}
    definitions, boundaries = {}, (StringAttr("elementwise"), StringAttr("move"))
    if module is not None:
        from merlin.compiler.placement.outlined import PLACEMENT, dispatches as outlined_dispatches

        definitions = {row.call: row.function for row in outlined_dispatches(module)}
        attrs = {call: dict(definition.attributes[PLACEMENT].data) for call, definition in definitions.items()}
    for dispatch, attributes in attrs.items():
        if attributes.get("kind") in boundaries:
            continue
        unit = attributes["unit"].data
        kept = [i for i, result in enumerate(dispatch.results)
                if result.uses and all(use.operation in attrs and attrs[use.operation]["unit"].data == unit
                                       and attrs[use.operation].get("kind") not in boundaries
                                       for use in result.uses)]
        attributes["resident_results"] = DenseArrayBase.from_list(i64, kept)
        if module is not None:
            definitions[dispatch].attributes[PLACEMENT] = DictionaryAttr(attributes)
    return dispatches


def _top(op: Any, block: Block) -> Any:
    while op.parent_block() is not block:
        op = op.parent_op()
    return op


def stamp(module: Any, program: str, units: dict[str, str]) -> None:
    """The module attributes of a ``merlin_iface`` module."""
    module.attributes["merlin_iface.program"] = StringAttr(program)
    module.attributes["merlin_iface.units"] = DictionaryAttr({u: StringAttr(s) for u, s in units.items()})


__all__ = ["OutlineError", "outline", "stamp"]
