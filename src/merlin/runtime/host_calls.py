"""Lower tensor graphs with synchronous calls to native device routines."""

from xdsl.dialects import bufferization, builtin, func, memref
from xdsl.parser import Parser
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.runtime.static import HOST_TEMPORARY_ALIGNMENT


def replace_with_call(module, operation, symbol, *, arguments=None, result_types=None, restore=None):
    """Replace a tensor operation with a bare-pointer output-parameter call."""
    if (operation.parent is not ir.entry_function(module).body.block
            or any(op.sym_name.data == symbol for op in module.ops if isinstance(op, func.FuncOp))):
        raise ValueError("native device calls require a top-level operation and a fresh symbol")

    def buffer_type(typ):
        if (not isinstance(typ, builtin.TensorType) or any(size < 0 for size in typ.get_shape())
                or not isinstance(typ.encoding, builtin.NoneAttr)):
            raise ValueError("native device calls require statically shaped dense tensors")
        return memref.MemRefType(typ.element_type, typ.get_shape())

    arguments = operation.operands if arguments is None else arguments
    expected = [value.type for value in operation.results]
    result_types = expected if result_types is None else result_types
    inputs = [bufferization.ToBufferOp.build(operands=[value], result_types=[buffer_type(value.type)],
                                            properties={"read_only": builtin.UnitAttr()})
              for value in arguments]
    outputs = [memref.AllocOp([], [], buffer_type(typ),
                             alignment=builtin.IntegerAttr(HOST_TEMPORARY_ALIGNMENT, 64)) for typ in result_types]
    views = [bufferization.ToTensorOp(output, restrict=True, writable=True) for output in outputs]
    parameters = [op.results[0] for op in (*inputs, *outputs)]
    call = func.CallOp(symbol, parameters, [])
    values = [op.results[0] for op in views]
    adapters, results = ([], values) if restore is None else restore(values)
    if [value.type for value in results] != expected:
        raise ValueError("native call results must preserve the operation's logical types")
    module.body.block.add_op(func.FuncOp.external(symbol, [value.type for value in parameters], []))
    Rewriter.replace_op(operation, [*inputs, *outputs, call, *views, *adapters], results)


def _reserve_globals(text):
    """Key upstream generic global declarations by their parsed symbol and type."""
    globals_ = {}
    other = []
    context = ir.context(dialects=(memref.MemRef,))
    for line in text.splitlines():
        if not line.startswith('  "memref.global"()'):
            if '"arith.trunci"' in line:
                # This xDSL revision has no truncation overflow properties.
                # Only remove LLVM's default, which attaches no promise.
                line = line.replace(' <{overflowFlags = #arith.overflow<none>}>', '')
            other.append(line)
            continue
        op = Parser(context, line).parse_operation()
        if not isinstance(op, memref.GlobalOp) or op.sym_name.data in globals_:
            raise ValueError("a host constant must have one tracked global declaration")
        globals_[op.sym_name.data] = op.type, line
    return globals_, "\n".join(other)


def bufferize(module, source, directory, *, timeout=300):
    """Keep fixed host temporaries in a caller-owned arena and lower all remaining host IR."""
    from merlin.infra.mlir import tensor_to_llvm
    from merlin.infra.processes import run
    from merlin.runtime.artifact import llvm_tool
    from merlin.runtime.host_phase import place_host_temporaries

    function = ir.entry_function(module)
    if any(not isinstance(arg.type, builtin.TensorType) for arg in function.args):
        raise ValueError("native host assembly requires a tensor-only input ABI")
    readonly = builtin.BoolAttr.from_bool(False)
    function.arg_attrs = builtin.ArrayAttr([
        builtin.DictionaryAttr({**attributes.data, "bufferization.writable": readonly})
        for attributes in (function.arg_attrs or [builtin.DictionaryAttr({}) for _ in function.args])
    ])
    module.verify()
    source.write_text(ir.print_generic(module))

    pipeline = tensor_to_llvm(bare_pointers=True)
    boundary = "buffer-deallocation-pipeline,"
    ahead, tail = pipeline.split(boundary, 1)
    buffered = directory / "buffers.mlir"
    tool = llvm_tool("mlir-opt")
    run([tool, source, f"--pass-pipeline={ahead}canonicalize)", "--mlir-print-op-generic", "-o", buffered],
        timeout=timeout, log=directory / "bufferize.log")
    # Preserve upstream constant bits across the xDSL rewrite. Its dense parser
    # converts hexadecimal floating-point splats to integer magnitudes.
    globals_, body = _reserve_globals(buffered.read_text())
    module = ir.parse(body, dialects=(memref.MemRef,))
    externals = {op.sym_name.data: op for op in module.ops if isinstance(op, func.FuncOp) and not op.body.blocks}
    for op in module.walk():
        if isinstance(op, memref.GlobalOp):
            raise ValueError("a host global declaration was not tracked")
        if isinstance(op, memref.GetGlobalOp):
            definition = globals_.get(op.name_.root_reference.data)
            if definition is None or definition[0] != op.memref.type or op.name_.nested_references:
                raise ValueError("a host constant reference differs from its global declaration")
        if isinstance(op, func.CallOp) and op.callee.root_reference.data in externals:
            if any(not isinstance(value.type, memref.MemRefType)
                   or not isinstance(value.type.layout, builtin.NoneAttr)
                   or any(size < 0 for size in value.type.get_shape()) for value in op.operands):
                raise ValueError("a native device call requires static, contiguous buffers")
    function = ir.entry_function(module)
    symbol, public = function.sym_name, function.sym_visibility
    temporary_bytes = place_host_temporaries(function)
    if temporary_bytes:
        function.properties["sym_name"] = builtin.StringAttr(f"{symbol.data}_with_scratch")
        function.properties["sym_visibility"] = builtin.StringAttr("private")
    if any(isinstance(op, (memref.AllocOp, memref.DeallocOp)) for op in module.walk()):
        raise ValueError("native host assembly did not eliminate all heap operations")
    module.verify()
    header, body = ir.print_generic(module).split("\n", 1)
    buffered.write_text("\n".join((header, *(line for _, line in globals_.values()), body)))
    final = directory / "host.llvm.mlir"
    run([tool, buffered, f"--pass-pipeline=builtin.module({tail}", "-o", final],
        timeout=timeout, log=directory / "host-lowering.log")
    if temporary_bytes and public is not None and public.data != "public":
        raise ValueError("a native entry using scratch must be public")
    return final, temporary_bytes
