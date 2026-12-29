"""Construct host-to-device calls using only standard xDSL operations."""

from hashlib import sha256
from io import StringIO

from xdsl.dialects import bufferization, builtin, func, memref, scf, tensor
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp
from xdsl.printer import Printer
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.contracts.numerics.elementwise import MAX_POOL, SUM

# Native output buffers and the host scratch arena use the same alignment.
HOST_TEMPORARY_ALIGNMENT = 64


def replace_with_call(module, entry, operation, symbol, *, arguments=None, result_types=None, restore=None):
    """Replace a tensor operation with a bare-pointer output-parameter call."""
    from merlin.compiler.placement import loop as loop_scope
    from merlin.compiler.placement.outlined import scalar_loop, supports_device_scope

    block = entry.body.block
    if not supports_device_scope(operation, block, inputs=arguments):
        raise ValueError("native device calls require an entry operation or a checked SCF scope")
    arguments = operation.operands if arguments is None else arguments
    _, loop = loop_scope.enclosing_loop(operation, block)
    if loop is not None and not scalar_loop(loop):
        if result_types is not None or restore is not None:
            raise ValueError("tensor recurrence requires a raw native call without layout adapters")
        recurrence = loop_scope.recurrence(loop, operation, block, arguments, operation.results)
        _bind_recurrence(module, entry, operation, symbol, arguments, recurrence)
        return
    expected = [value.type for value in operation.results]
    result_types = expected if result_types is None else result_types
    declaration, ops, values = _native_call(module, symbol, arguments, result_types)
    adapters, results = ([], values) if restore is None else restore(values)
    if [value.type for value in results] != expected:
        raise ValueError("native call results must preserve the operation's logical types")
    if operation.parent is not entry.body.block:
        # Each lexical site has one output slot. Hoist allocation only so
        # reads, calls and adapters remain under the owning SCF operation.
        ancestor = operation.parent_op()
        while ancestor.parent is not entry.body.block:
            ancestor = ancestor.parent_op()
        allocs = [op for op in ops if isinstance(op, memref.AllocOp)]
        Rewriter.insert_op(allocs, InsertPoint.before(ancestor))
        ops = [op for op in ops if op not in allocs]
    module.body.block.add_op(declaration)
    Rewriter.replace_op(operation, [*ops, *adapters], results)


def _dense_buffer(typ):
    if (not isinstance(typ, builtin.TensorType) or any(size < 0 for size in typ.get_shape())
            or not isinstance(typ.encoding, builtin.NoneAttr)):
        raise ValueError("native device calls require statically shaped dense tensors")
    return memref.MemRefType(typ.element_type, typ.get_shape())


def _alloc(typ):
    return memref.AllocOp([], [], _dense_buffer(typ), alignment=builtin.IntegerAttr(HOST_TEMPORARY_ALIGNMENT, 64))


def borrow_tensor(value):
    """Use the input's dense tensor storage without writing through it."""
    return bufferization.ToBufferOp.build(operands=[value], result_types=[_dense_buffer(value.type)],
                                          properties={"read_only": builtin.UnitAttr()})


def _bind_recurrence(module, entry, operation, symbol, arguments, recurrence):
    """Retain SCF SSA while bufferizing the carried destination in place."""
    rhs = borrow_tensor(arguments[1])

    def lower_product(packed, raw):
        declaration, call = _declare_call(module, symbol, [packed.results[0], rhs.results[0], raw.results[0]])
        module.body.block.add_op(declaration)
        return [call]

    materialize_recurrence(entry, operation, arguments[0], recurrence, rhs, lower_product)


def materialize_recurrence(entry, operation, staged, recurrence, invariant, lower_product):
    """Materialize a checked carry using a disjoint input and raw product buffer."""
    loop, port, staging, branch = recurrence.loop, recurrence.port, recurrence.staging, recurrence.branch
    carry = loop.body.block.args[port + 1]
    carry_type = carry.type
    seed = borrow_tensor(loop.iter_args[port])
    state, packed, raw = (_alloc(t) for t in (carry_type, staged.type, operation.results[0].type))
    product = lower_product(packed, raw)
    bound = loop
    while bound.parent is not entry.body.block:
        bound = bound.parent_op()
    Rewriter.insert_op([seed, state, packed, raw, invariant, memref.CopyOp(seed, state)], InsertPoint.before(bound))
    buffer = Rewriter.replace_value_with_new_type(carry, state.results[0].type)
    loop_values = list(loop.operands)
    loop_values[3 + port] = state.results[0]
    loop.operands = loop_values
    final = Rewriter.replace_value_with_new_type(loop.results[port], buffer.type)
    result_view = bufferization.ToTensorOp(final, restrict=True, writable=True)
    final.replace_uses_with_if(result_view.results[0], lambda use: use.operation is not result_view)
    Rewriter.insert_op(result_view, InsertPoint.after(loop))

    staged_init = staging.outputs[0].owner
    transform = GenericOp([buffer], [packed.results[0]], staging.body.clone(),
                          staging.indexing_maps, staging.iterator_types, doc=staging.doc)
    Rewriter.insert_op(transform, InsertPoint.before(staging))
    view = bufferization.ToTensorOp(raw, restrict=True, writable=True)
    # Keep the raw output read in the host graph for native ABI proof. Explicit
    # destination materialization becomes a full buffer copy after the call.
    copy = bufferization.MaterializeInDestinationOp.create(
        operands=[view.results[0], buffer],
        properties={"restrict": builtin.UnitAttr(), "writable": builtin.UnitAttr()},
    )
    output = operation.results[0]
    use, = output.uses
    edge = list(use.operation.operands)
    edge[use.index] = buffer
    use.operation.operands = edge
    if branch is not None:
        Rewriter.replace_value_with_new_type(branch.results[use.index], buffer.type)
    Rewriter.replace_op(operation, [*product, view, copy], [None])
    Rewriter.erase_op(staging)
    Rewriter.erase_op(staged_init)


def _declare_call(module, symbol, parameters):
    if any(op.sym_name.data == symbol for op in module.ops if isinstance(op, func.FuncOp)):
        raise ValueError("native device calls require a fresh symbol")
    return (func.FuncOp.external(symbol, [value.type for value in parameters], []),
            func.CallOp(symbol, parameters, []))


def _native_call(module, symbol, arguments, result_types):
    inputs = [borrow_tensor(value) for value in arguments]
    outputs = [_alloc(typ) for typ in result_types]
    views = [bufferization.ToTensorOp(output, restrict=True, writable=True) for output in outputs]
    parameters = [op.results[0] for op in (*inputs, *outputs)]
    declaration, call = _declare_call(module, symbol, parameters)
    return declaration, [*inputs, *outputs, call, *views], [op.results[0] for op in views]


def _transpose(value, axes):
    shape = tuple(value.type.get_shape()[axis] for axis in axes)
    empty = tensor.EmptyOp([], builtin.TensorType(value.type.element_type, shape))
    transpose = TransposeOp(value, empty.tensor, builtin.DenseArrayBase.from_list(builtin.i64, axes))
    return [empty, transpose], list(transpose.results)


def native_axes(call, operation):
    """The axes that turn the buffers a sum or a pool is called with into its body's tensors; None if they are the same.

    A pool's body is NCHW and its unit reads NHWC. A sum takes operands that share a transpose without it.
    """
    if operation == MAX_POOL:
        return 0, 3, 1, 2
    if operation != SUM:
        return None
    axes = {tuple(value.owner.permutation.get_values()) if isinstance(value.owner, TransposeOp) else None for value in call.operands}
    return axes.pop() if len(axes) == 1 else None


def bind_dispatch(module, entry, call, symbol, *, contract, arguments=None, result_types=None, restore=None):
    """Bind a placed call, with default layout adapters for a verified window or projection."""
    window = contract.get("window")
    if arguments is None and window is not None:
        arguments = list(call.operands)
        for index, field in enumerate(("image_permutation", "weight_permutation")):
            if axes := window[field]:
                ops, values = _transpose(arguments[index], axes)
                Rewriter.insert_op(ops, InsertPoint.before(call))
                arguments[index], = values
    elif arguments is None and len(products := contract.get("projections", ())) == 1:
        product = products[0]
        indices = product["operands"]
        if product["bias"] is not None:
            indices = (*indices, product["bias"])
        arguments = [call.operands[index] for index in indices]
    elif arguments is None and (work := contract.get("elementwise")):
        if axes := native_axes(call, work["operation"]):
            inverse, arguments = tuple(map(axes.index, range(len(axes)))), []
            for value in call.operands:
                source = value.owner
                if isinstance(source, TransposeOp) and tuple(source.permutation.get_values()) == axes:
                    arguments.append(source.inputs[0])
                    continue
                ops, values = _transpose(value, inverse)
                Rewriter.insert_op(ops, InsertPoint.before(call))
                arguments += values
            typ = call.results[0].type
            result_types = [builtin.TensorType(typ.element_type, [typ.get_shape()[axis] for axis in inverse])]

            def restore(values):
                return _transpose(values[0], axes)
    if restore is None and result_types is None and window and window["transpose_output"]:
        typ = call.results[0].type
        result_types = [builtin.TensorType(typ.element_type, typ.get_shape()[::-1])]

        def restore(values):
            return _transpose(values[0], (1, 0))

    replace_with_call(module, entry, call, symbol, arguments=arguments, result_types=result_types, restore=restore)


def group_ports(calls):
    """Return the operands from outside, one for each use, and the results that something outside reads."""
    members, local = set(calls), {value for call in calls for value in call.results}
    return ([value for call in calls for value in call.operands if value not in local],
            [value for call in calls for value in call.results
             if not value.uses or any(use.operation not in members for use in value.uses)])


def typed_call(module, before, symbol, inputs, outputs):
    """Declare a function with the types of its ports and call it before an operation."""
    types = [value.type for value in inputs], [value.type for value in outputs]
    module.body.block.add_op(func.FuncOp.external(symbol, *types))
    Rewriter.insert_op(call := func.CallOp(symbol, inputs, types[1]), InsertPoint.before(before))
    return call.results


def bind_group(module, entry, calls, symbol, *, image_ports=None, native=False):
    """Replace an adjacent group inside the same entry or branch block.

    With ``image_ports``, the inputs and outputs of a device image, the calls become one
    call on tensors, or a bare-pointer call with the same ports for native host compilation.
    An image can have one member.
    """
    from merlin.compiler.placement.outlined import in_conditional_scope

    members = set(calls)
    if (len(calls) < 2 and image_ports is None or not in_conditional_scope(calls[0], entry.body.block)
            or any(left.next_op is not right for left, right in zip(calls[:-1], calls[1:], strict=True))):
        raise ValueError("grouped calls must still be adjacent in one entry or scf.if block")
    arguments, exported = image_ports or group_ports(calls)
    if image_ports and not native:
        results = typed_call(module, calls[-1], symbol, arguments, exported)
    else:
        declaration, ops, results = _native_call(module, symbol, arguments, [value.type for value in exported])
        module.body.block.add_op(declaration)
        Rewriter.insert_op(ops, InsertPoint.before(calls[-1]))
    for old, new in zip(exported, results, strict=True):
        old.replace_uses_with_if(new, lambda use: use.operation not in members)
    for call in reversed(calls):
        Rewriter.erase_op(call)


def _scheduled_calls(module, entry, calls, schedule):
    from merlin.compiler.schedule.program import dispatch_steps

    source = StringIO()
    Printer(stream=source, print_generic_format=True).print_op(module)
    if (schedule.get("schema") != "merlin.program_schedule.v1"
            or schedule.get("source_sha256") != sha256(source.getvalue().encode()).hexdigest()
            or schedule.get("entry") != entry.sym_name.data):
        raise ValueError("program schedule describes a different host payload")
    scheduled = []
    for step in dispatch_steps(schedule):
        block = entry.body.block
        path = step.get("path", [step.get("operation")])
        if (not path or len(path) % 2 != 1 or any(type(index) is not int or index < 0 for index in path)
                or path[-1] != step.get("operation")):
            raise ValueError("invalid scheduled device call path")
        for index, branch in zip(path[:-1:2], path[1::2], strict=True):
            operations = tuple(block.ops)
            if (index >= len(operations) or not isinstance(conditional := operations[index], (scf.IfOp, scf.ForOp))
                    or branch >= len(conditional.regions) or not conditional.regions[branch].blocks):
                raise ValueError("scheduled device call path is outside its SCF region")
            block = conditional.regions[branch].block
        operations = tuple(block.ops)
        if path[-1] >= len(operations):
            raise ValueError("scheduled device call index is outside its host block")
        call = operations[path[-1]]
        if (step.get("completion") != "host" or not isinstance(call, func.CallOp)
                or step["callee"] != call.callee.root_reference.data):
            raise ValueError("scheduled call does not match the host-materialized ABI")
        scheduled.append(call)
    if calls != scheduled:
        raise ValueError("program schedule changed or omitted a placed call")
    return scheduled


def connect(module, contracts, symbols, *, program_schedule=None):
    """Build host calls in lexical order from compiler-provided device symbols."""
    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined

    if set(symbols) != {row["index"] for row in contracts}:
        raise ValueError("device symbols must cover each placed dispatch index exactly once")
    entry = ir.entry_function(module)
    dispatches = outlined.dispatches(module)
    calls = [dispatch.call for dispatch in dispatches]
    if program_schedule is not None:
        calls = _scheduled_calls(module, entry, calls, program_schedule)
    if ([(row["index"], row["function"]) for row in contracts]
            != [(index, call.callee.root_reference.data) for index, call in enumerate(calls)]):
        raise ValueError("placed dispatch descriptors disagree with lexical order")
    bindings = {}
    for call, row in zip(calls, contracts, strict=True):
        bind_dispatch(module, entry, call, symbols[row["index"]], contract=row)
        if row["command_proof"]:
            bindings[str(row["index"])] = symbols[row["index"]]
    for function in dict.fromkeys(dispatch.function for dispatch in dispatches):
        Rewriter.erase_op(function)
    return bindings

