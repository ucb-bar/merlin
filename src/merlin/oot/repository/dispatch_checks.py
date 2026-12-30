"""Check that specialized interface dispatches reach callable device routines."""

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from xdsl.dialects import bufferization, builtin, func, llvm, memref
from xdsl.ir import BlockArgument
from xdsl.utils.exceptions import VerifyException

from merlin.common.digest import sha256_text
from merlin.compiler.frontend import ir
from merlin.compiler.interface import COMMIT, CONV2D, DISPATCH, MATMUL, op_name
from merlin.compiler.interface import verify as verify_interface
from merlin.compiler.interface import structured
from merlin.compiler.interface.window import decode
from merlin.compiler.placement import outlined
from merlin.contracts.numerics.elementwise import SUM
from merlin.contracts.numerics.readout import GroupedScale
from merlin.runtime.device_calls import native_axes

#: The layout of a sum's buffers: any, as long as they share it, for the sum is the same in each.
SHARED = "shared"


def requirements(text, *, dialects=(), contracts=None, placement=None):
    """Index dispatches in lexical order, including ordinary and bound dispatches."""
    module = ir.parse(text, dialects=dialects)
    placed = {}
    entry = ir.entry_function(module).body.block
    if outlined.UNITS in module.attributes:
        outlined.verify(module)
        placed = {row.call: row for row in outlined.dispatches(module)}
        if placement is not None:
            placement["conditional"] = any(call.parent is not entry for call in placed)
        dispatches = list(placed)
    else:
        dispatches = [op for op in entry.ops if op_name(op) in (DISPATCH, "merlin_iface.tile")]
        if dispatches:
            verify_interface(module)
    found = {}
    for index, dispatch in enumerate(dispatches):
        definition = placed.get(dispatch)
        if definition is None and op_name(dispatch) != DISPATCH:
            continue
        body = definition.block if definition is not None else dispatch.regions[0].block
        attrs = definition.attributes if definition is not None else dispatch.attributes
        if getattr(attrs.get("kind"), "data", None) == "tile":
            continue
        if definition is not None and not definition.requires_command_proof:
            continue
        if definition is not None and (definition.is_elementwise or definition.is_move or definition.is_region):
            axes = None
            if definition.is_region:
                contract = {"region": True}
            else:
                key = "moves" if definition.is_move else "elementwise"
                computed = getattr(definition, key)()
                contract = {key: asdict(computed)}
            if definition.is_elementwise:
                axes = SHARED
                if computed.operation != SUM and (axes := native_axes(dispatch, computed.operation)):
                    axes = tuple(axes.index(axis) for axis in range(len(axes)))
            inputs = [(value.type, axes, value.index if isinstance(value, BlockArgument) and value.block is entry else None)
                      for value in dispatch.operands]
            outputs = [(value.type, axes, None) for value in dispatch.results]
            found[index] = (inputs, outputs, None, False, False)
            if contracts is not None:
                contracts[index] = {"mapping": definition.mapping, **contract}
            continue
        standard = definition is not None or "body" in attrs
        commits = [op for op in body.ops if op_name(op) == COMMIT]
        retained = "retain" in attrs
        schedule = attrs.get("schedule")
        products = []
        if schedule is None and standard:
            products = definition.projections() if definition is not None else structured.projections(dispatch)
        scaled_window = standard and schedule is not None and structured.window_readout(body).scale is not None
        scaled = (scaled_window or any(product.scale is not None for product in products)
                  or any("scale" in op.attributes for op in commits))
        if definition is None and not (schedule or scaled or retained):
            continue
        conv = None
        if schedule:
            if standard:
                conv = structured.window(dispatch, block=body, attributes=attrs)
            elif op_name(body.first_op) == CONV2D:
                conv = decode(body.first_op, dispatch.operands)
            else:
                from merlin.compiler.discovery.convolution_window import match

                conv = match(*dispatch.operands, dispatch.results[0])
        if conv:
            operands = (conv.image, conv.weights, *dispatch.operands[2:])
        elif len(products) == 1:
            product = products[0]
            indices = product.operands if product.bias is None else (*product.operands, product.bias)
            operands = tuple(dispatch.operands[i] for i in indices)
        else:
            operands = dispatch.operands
        layouts = (None,) * len(operands)
        if conv:
            layouts = (conv.image_permutation, conv.weight_permutation, *layouts[2:])
        inputs = [(value.type, axes, value.index if isinstance(value, BlockArgument) and value.block is entry else None)
                  for value, axes in zip(operands, layouts, strict=True)]
        result_axes = (1, 0) if conv and conv.transpose_output else None
        outputs = [(value.type, result_axes, None) for value in dispatch.results]
        found[index] = (inputs, outputs, schedule.data if schedule else None, scaled, retained)
        if contracts is not None:
            held = attrs.get("retain")
            retained_port = None
            if held is not None:
                slot = int(held.data == "rhs")
                if products:
                    retained_port = products[0].operands[slot]
                else:
                    first = next(op for op in body.ops if op_name(op) == MATMUL)
                    retained_port = first.operands[slot].index
            readouts = [{"scale": asdict(product.scale) if isinstance(product.scale, GroupedScale) else product.scale,
                         "relu": product.relu} for product in products]
            if standard and conv:
                readouts = [asdict(structured.window_readout(body))]
            elif not standard:
                readouts = [{"scale": op.attributes["scale"].value.data if "scale" in op.attributes else None,
                             "relu": any(step.data == "relu" for step in op.attributes["epilogue"])}
                            for op in commits]
            contracts[index] = {
                "mapping": attrs["mapping"].data,
                "window": asdict(conv.window) if conv else None,
                "retained_port": retained_port,
                "readouts": readouts,
            }
            if definition is not None:
                from merlin.compiler.placement.loop import enclosing_loop, recurrence

                _, loop = enclosing_loop(dispatch, entry)
                if loop is not None and not outlined.scalar_loop(loop):
                    checked = recurrence(loop, dispatch, entry, dispatch.operands, dispatch.results)
                    contracts[index]["owned_carry"] = checked.port
            if (definition is not None and held is not None and held.data == "rhs" and products
                    and all(product.scale is None and product.bias is None for product in products)
                    and all(len(typ.get_shape()) == 2 for typ, _, _ in (*inputs, *outputs))):
                contracts[index]["result_lhs_ports"] = [product.operands[0] for product in products]
    return found


def verify(needed, host_graph, record, device_ir, *, device_sha256=None):
    """Bind required ABI shapes to actual host calls and defined LLVM symbols.

    One synchronous call per dispatch preserves all live results. The optional
    convolution layout adaptations may permute an operand or transpose the result.
    """
    if not needed:
        return []
    evidence = record.get("dispatch_lowerings", {})
    if not isinstance(evidence, dict) or set(evidence) != {str(index) for index in needed}:
        raise ValueError(f"dispatch_lowerings must bind special dispatch indices {list(needed)} to device symbols")
    if (any(not isinstance(symbol, str) or not symbol for symbol in evidence.values())
            or len(set(evidence.values())) != len(evidence)):
        raise ValueError("dispatch_lowerings requires distinct device symbols")
    host = ir.parse(host_graph, dialects=(bufferization.Bufferization, memref.MemRef))
    entry = ir.entry_function(host)
    if isinstance(device_ir, str):
        device = ir.parse(device_ir, dialects=(llvm.LLVM,))
        device_sha256 = device_sha256 or sha256_text(device_ir)
    else:
        device = device_ir
        if device_sha256 is None:
            raise ValueError("a parsed device module needs its source digest")
    definitions = {op.sym_name.data: op for op in device.ops if isinstance(op, llvm.FuncOp) and op.body.blocks}
    calls = [op for op in entry.walk() if isinstance(op, func.CallOp)]
    selected = set(evidence.values())
    if [op.callee.root_reference.data for op in calls if op.callee.root_reference.data in selected] != [
        evidence[str(index)] for index in needed
    ]:
        raise ValueError("checked device calls differ from the scheduled host graph order")
    hashes = {"host_graph_sha256": sha256_text(host_graph), "device_ir_sha256": device_sha256}
    verified = []
    for index, (inputs, outputs, schedule, scaled, retained) in needed.items():
        symbol = evidence[str(index)]
        ports = inputs + outputs
        matches = [op for op in calls if op.callee.root_reference.data == symbol]
        if (symbol not in definitions or len(matches) != 1 or matches[0].results
                or len(matches[0].operands) != len(ports)):
            raise ValueError(f"dispatch {index}: expected one host call to defined device routine {symbol!r}")
        routine = definitions[symbol]
        signature = routine.function_type
        pointer = llvm.LLVMPointerType()
        if (tuple(signature.inputs.data) != (pointer,) * len(ports)
                or not isinstance(signature.output, llvm.LLVMVoidType) or signature.is_variadic
                or routine.CConv.cconv_name != "ccc"):
            raise ValueError(f"dispatch {index}: {symbol} requires an ordinary bare-pointer ABI")
        if not _has_command(routine, definitions, set()):
            raise ValueError(f"dispatch {index}: {symbol} contains no device command")
        for value, (tensor, axes, origin) in zip(matches[0].operands, ports, strict=True):
            shape = tensor.get_shape()
            if axes is SHARED:
                shared = matches[0].operands[0].type.get_shape()
                layouts, axes = (shared,) if sorted(shared) == sorted(shape) else (), None
            else:
                layouts = (shape,) if axes is None else (shape, tuple(shape[axis] for axis in axes))
            if not any(value.type == memref.MemRefType(tensor.element_type, layout) for layout in layouts):
                raise ValueError(f"dispatch {index}: {symbol} has a host buffer outside the interface ABI")
            if origin is not None and _entry_argument(value, axes) is not entry.args[origin]:
                raise ValueError(f"dispatch {index}: {symbol} does not use interface argument {origin}")
        call = matches[0]
        for buffer in call.operands[len(inputs):]:
            if not any(isinstance(use.operation, bufferization.ToTensorOp)
                       and any(call.is_before_in_block(top) for reader in use.operation.tensor.uses
                               if (top := _entry_op(reader.operation, call.parent)) is not None)
                       for use in buffer.uses):
                raise ValueError(f"dispatch {index}: {symbol} does not expose a live device output buffer")
        verified.append({"index": index, "symbol": symbol, "schedule": schedule, "scaled": scaled, "retained": retained,
                         "inputs": [_buffer(value) for value in call.operands[:len(inputs)]],
                         "outputs": [_buffer(value) for value in call.operands[len(inputs):]], **hashes})
    return verified



def materialize_program(source, symbols, *, device_symbols, dialects=()):
    """Build the canonical host graph inside Merlin from the checked device bindings."""
    from merlin.compiler.schedule import program
    from merlin.oot.placement import PlacedProgram
    from merlin.runtime.device_calls import connect

    placed = ir.parse(source, dialects=dialects)
    schedule = program.build(placed)
    dispatches = outlined.dispatches(placed)
    indices = {str(index) for index in range(len(dispatches))}
    if (not isinstance(symbols, dict) or set(symbols) != indices
            or any(not isinstance(name, str) or name not in device_symbols for name in symbols.values())
            or len(set(symbols.values())) != len(symbols)):
        raise ValueError("program bindings require one distinct defined device symbol per placed call")
    bindings = {index: symbols[str(index)] for index in range(len(dispatches))}
    contracts = [PlacedProgram._contract(index, row) for index, row in enumerate(dispatches)]
    plan = schedule.record()
    specialized = connect(placed, contracts, bindings, program_schedule=plan)
    return placed, schedule, bindings, specialized


def verify_program(source, host_graph, symbols, *, device_symbols, dialects=()):
    """Reconstruct the checked host materialization and verify all region edges.

    Use this capability when the backend follows Merlin's canonical host ABI.
    A backend with custom host adapters can still use the per-dispatch proof.
    """
    placed, schedule, bindings, _ = materialize_program(
        source, symbols, device_symbols=device_symbols, dialects=dialects
    )
    actual = ir.parse(host_graph, dialects=(bufferization.Bufferization, memref.MemRef, *dialects))
    actual.verify()
    if not ir.same_typed_graph(actual, placed):
        raise ValueError("host graph disagrees with the scheduled placement, SSA ports, or effects")
    return {"schema": "merlin.oot.program_schedule_lowering.v1", "program_schedule_sha256": schedule.sha256,
            "host_graph_sha256": sha256_text(host_graph),
            "bindings": [{"index": index, "symbol": symbol} for index, symbol in bindings.items()]}


def verify_grouped_program(source: str, host_graph: str, groups: Mapping[tuple[int, ...], str],
                           symbols: Mapping[int, str], *, design, device_ir: str, dialects=()):
    """Check the canonical grouped host graph and the emitted device entry ABI.

    This establishes logical routing and symbol identity. Target command effects,
    numerical equivalence and completion require a separate execution proof.
    """
    from merlin.compiler.schedule.program import group_ports
    from merlin.oot.placement import PlacedProgram

    expected = PlacedProgram(source, design, dialects=dialects)
    device = ir.parse_stage(device_ir)
    try:
        device.verify()
    except VerifyException:
        # The LLVM dialect in upstream MLIR can carry properties that the
        # xDSL schema does not yet recognize. Verify the original with mlir-opt.
        ir.generic_form(device_ir)
    definitions = {op.sym_name.data: op for op in device.ops if isinstance(op, llvm.FuncOp) and op.body.blocks}
    names = [*symbols.values(), *groups.values()]
    if (any(not isinstance(name, str) or name not in definitions for name in names)
            or len(names) != len(set(names)) or not groups):
        raise ValueError("grouped program bindings require distinct defined device symbols")
    # Host declarations use original dispatch order regardless of the supplied
    # mapping's insertion order. Group and singleton memberships must be disjoint.
    grouped = {}
    for indices, symbol in groups.items():
        if not indices or any(type(index) is not int for index in indices) or indices[0] in grouped:
            raise ValueError("invalid grouped binding indices")
        grouped[indices[0]] = (indices, symbol)
    if any(type(index) is not int for index in symbols) or symbols.keys() & grouped.keys():
        raise ValueError("invalid or overlapping singleton binding indices")
    proof, obligations = [], {}
    for index in sorted(symbols.keys() | grouped.keys()):
        if index in symbols:
            symbol = symbols[index]
            expected.bind(index, symbol)
            if (expected.dispatches[index].requires_command_proof
                    and not _has_command(definitions[symbol], definitions, set())):
                raise ValueError(f"{symbol}: singleton device routine contains no device command")
            continue
        indices, symbol = grouped[index]
        group = expected.bind_group(indices, symbol)
        ports = group_ports(expected.schedule, group)
        obligations[symbol] = {"private_values": ports["required_lifetimes"], "completion": ports["completion"]}
        if not _has_command(definitions[symbol], definitions, set()):
            raise ValueError(f"{symbol}: grouped device routine contains no device command")
        row = asdict(group)
        if not group.path:
            row.pop("path")
        proof.append({**row, "symbol": symbol})
    canonical, _ = expected.host_graph()
    bound_names = set(names)
    for op in expected.module.ops:
        if isinstance(op, func.FuncOp) and (name := op.sym_name.data) in bound_names:
            _check_grouped_device_abi(definitions[name], len(op.function_type.inputs))
    host_dialects = (bufferization.Bufferization, memref.MemRef, *dialects)
    actual = ir.parse(host_graph, dialects=host_dialects)
    actual.verify()
    if not ir.same_typed_graph(actual, ir.parse(canonical, dialects=host_dialects)):
        raise ValueError("host graph disagrees with the grouped schedule, SSA ports, or effects")
    return {"schema": "merlin.oot.grouped_program_lowering.v1", "scope": "host_routing_and_device_abi",
            "program_schedule_sha256": expected.schedule.sha256, "host_graph_sha256": sha256_text(host_graph),
            "device_ir_sha256": sha256_text(device_ir), "groups": proof,
            "storage_obligations": obligations,
            "bindings": [{"index": index, "symbol": symbols[index]} for index in sorted(symbols)]}


def verify_image_graph(source: str, selection: Mapping[tuple[int, ...], str], linked, *, design, dialects=(),
                       program=None):
    """Check that each linked call runs its canonical slice or host region with the source ports.

    With ``program``, the one whose slices and host regions were compiled, the source has to be that whole module.

    Image and receipt integrity at execution remain with ``link_image_calls``.
    """
    from merlin.oot.placement import PlacedProgram
    from merlin.runtime.device_image import IMAGE, RECEIPT, RECEIPT_DIGEST, load_image

    placed = PlacedProgram(source, design, dialects=dialects)
    if program is not None and not ir.same_typed_graph(placed.module, program.module):
        raise ValueError("the placed source does not read back as the program that was compiled")
    graph, slices, hosts = placed.image_graph(selection)
    linked = Path(linked).resolve()
    actual = ir.parse(linked.read_text())
    actual.verify()
    declarations = {op.sym_name.data: op for op in actual.ops if isinstance(op, func.FuncOp) and not op.body.blocks}
    if declarations.keys() != slices.keys() | hosts.keys():
        raise ValueError("linked image graph declares different calls than its placed source")
    images = []
    for symbol, declaration in declarations.items():
        binary, receipt, digest = (declaration.attributes.pop(key, None) for key in (IMAGE, RECEIPT, RECEIPT_DIGEST))
        if symbol in hosts:
            if any(field is not None for field in (binary, receipt, digest)):
                raise ValueError(f"@{symbol} is a host region but links a device image")
            continue
        if not all(isinstance(field, builtin.StringAttr) for field in (binary, receipt, digest)):
            raise ValueError(f"@{symbol} is not linked to a device image")
        image = load_image(linked.parent / receipt.data, design, binary=(linked.parent / binary.data).resolve(),
                           digest=digest.data)
        if image.record["input_sha256"] != sha256_text(slices[symbol]):
            raise ValueError(f"@{symbol} links an image compiled from a different slice")
        images.append({"symbol": symbol, "input_sha256": image.record["input_sha256"],
                       "compile_sha256": image.compile_sha256})
    if not ir.same_typed_graph(actual, ir.parse(graph)):
        raise ValueError("linked image graph disagrees with the canonical calls, symbols, or ports")
    return {"schema": "merlin.oot.image_graph", "source_sha256": sha256_text(source),
            "graph_sha256": sha256_text(graph), "images": images, "hosts": sorted(hosts)}


def _check_grouped_device_abi(routine, arity):
    pointer_attributes = {
        "llvm.align", "llvm.dereferenceable", "llvm.dereferenceable_or_null", "llvm.noalias",
        "llvm.nocapture", "llvm.nonnull", "llvm.noundef", "llvm.readnone", "llvm.readonly", "llvm.writeonly",
    }
    signature = routine.function_type
    if (tuple(signature.inputs.data) != (llvm.LLVMPointerType(),) * arity
            or not isinstance(signature.output, llvm.LLVMVoidType) or signature.is_variadic
            or routine.CConv.cconv_name != "ccc" or routine.linkage.linkage.data != "external"
            or (routine.sym_visibility is not None and routine.sym_visibility.data != "public")
            or any(attrs.data.keys() - pointer_attributes for attrs in routine.arg_attrs or ())):
        raise ValueError(f"{routine.sym_name.data}: device routine requires the exact bare-pointer ABI")


def _buffer(value):
    return {"shape": list(value.type.get_shape()), "element": str(value.type.element_type)}


def _entry_op(op, block):
    while op is not None and op.parent is not block:
        op = op.parent_op()
    return op


def _entry_argument(value, axes):
    from xdsl.dialects.linalg.ops import TransposeOp

    while True:
        op = value.owner
        if isinstance(op, bufferization.ToBufferOp):
            value = op.tensor
        elif isinstance(op, TransposeOp) and tuple(op.permutation.get_values()) == axes:
            value, = op.inputs
            axes = None
        else:
            return value


def _has_command(function, definitions, visited):
    if function in visited:
        return False
    visited.add(function)
    for op in function.walk():
        if op_name(op) == "llvm.inline_asm":
            assembly = op.get_attr_or_prop("asm_string")
            if assembly is not None and any(line.lstrip().startswith((".insn", ".word"))
                                            for line in assembly.data.splitlines()):
                return True
        if op_name(op) == "llvm.call" and (callee := op.get_attr_or_prop("callee")) is not None:
            target = definitions.get(callee.root_reference.data)
            if target is not None and _has_command(target, definitions, visited):
                return True
    return False
