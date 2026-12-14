"""Lower tensor graphs with synchronous calls to native device routines."""

from pathlib import Path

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
            if '"memref.load"' in line:
                # xDSL does not model these upstream defaulted properties.
                line = line.replace(' <{invariant = false, nontemporal = false}>', '')
            if '"memref.store"' in line:
                line = line.replace(' <{nontemporal = false}>', '')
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


def bufferize(module, source, directory, *, expand_bf16=False, timeout=300):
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

    pipeline = tensor_to_llvm(bare_pointers=True, expand_bf16=expand_bf16, fuse_host=True)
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


def compile_host_graph(module, directory: Path, tools, *, timeout=300):
    """Compile the host of a mixed graph after replacing device operations with typed calls.

    Device symbols remain external. A private scratch arena backs the fixed
    buffers used by one invocation of the public bare-pointer entry.
    """
    from merlin.infra.processes import run
    from merlin.runtime.artifact import assemble_llvm
    from merlin.runtime.host_phase import HostProfile

    function = ir.entry_function(module)
    if function.sym_name.data != "forward":
        raise ValueError("the host graph entry must be forward")
    inputs, outputs = function.function_type.inputs, function.function_type.outputs
    count = len(inputs) + len(outputs)
    profile = tools.profile or HostProfile()
    final, scratch = bufferize(module, directory / "host.mlir", directory, expand_bf16=profile.expand_bf16,
                               timeout=timeout)
    name = "forward_with_scratch" if scratch else "forward"
    host = assemble_llvm(final, directory / "host.o", parameter_count=count + bool(scratch), entry=name,
                         target_triple=profile.target_triple, object_flags=profile.object_flags,
                         compatible_triples=profile.compatible_triples, timeout=timeout)
    if not scratch:
        return host, scratch

    declarations = [f"void *arg{i}" for i in range(count)]
    arguments = [f"arg{i}" for i in range(count)]
    source = directory / "host-entry.c"
    source.write_text(
        f"static _Alignas({HOST_TEMPORARY_ALIGNMENT}) unsigned char scratch[{scratch}];\n"
        f"extern void {name}({', '.join([*declarations, 'void *scratch'])});\n"
        f"void forward({', '.join(declarations) or 'void'}) {{\n"
        f"    {name}({', '.join([*arguments, 'scratch'])});\n"
        "}\n"
    )
    entry = source.with_suffix(".o")
    run([tools.cc, *tools.cflags, "-c", source, "-o", entry], timeout=timeout)
    artifact = directory / "host-graph.o"
    run([tools.cc, "-nostdlib", "-r", host, entry, "-o", artifact], timeout=timeout)
    return artifact, scratch


def finish_host_graph(directory: Path, record, tools, *, source_text: str, timeout):
    """Compile the standard host IR of a checked backend record and link its target object."""
    from merlin.infra.processes import run
    from merlin.runtime.artifact import assemble_llvm, check_artifact
    from merlin.runtime.host_phase import HostProfile

    stages = record["stages"]
    if stages[-1].get("level") != "llvm" or "host_graph" not in record:
        raise ValueError("shared host compilation requires a host graph and a final LLVM stage")
    graph = Path(record["host_graph"])
    source = (directory / graph).resolve(strict=True)
    if graph.is_absolute() or not source.is_relative_to(directory.resolve()) or not source.is_file():
        raise ValueError("the host graph must be a file inside the compile directory")
    module = ir.parse(source.read_text())
    original = ir.entry_function(ir.parse(source_text)).function_type
    if ir.entry_function(module).function_type != original:
        raise ValueError("the host graph signature differs from the compile input")
    error = check_artifact(record, directory)
    if error:
        raise ValueError(error)
    device = directory / record["artifact"] if "artifact" in record else None
    work = directory / "host"
    work.mkdir()
    if device is None:
        final = Path(stages[-1]["ir"])
        device_ir = (directory / final).resolve(strict=True)
        if final.is_absolute() or not device_ir.is_relative_to(directory.resolve()):
            raise ValueError("the device LLVM IR must be inside the compile directory")
        profile = tools.profile or HostProfile()
        device = assemble_llvm(device_ir, work / "device.o", entry=None, parameter_count=None,
                               target_triple=profile.target_triple, object_flags=profile.object_flags,
                               compatible_triples=profile.compatible_triples, timeout=timeout)
    host, scratch = compile_host_graph(module, work, tools, timeout=timeout)
    if device.suffix != ".o":
        device_object = work / "device.o"
        run([tools.cc, *tools.cflags, "-c", device, "-o", device_object], timeout=timeout)
        device = device_object
    artifact = work / "linked.o"
    run([tools.cc, "-nostdlib", "-r", host, device, "-o", artifact], timeout=timeout, log=work / "link.log")
    record["artifact"] = artifact.relative_to(directory).as_posix()
    record["host_compilation"] = {"source": record["host_graph"], "temporary_bytes": scratch,
                                  "device_artifact": device.relative_to(directory).as_posix()}
    return record
