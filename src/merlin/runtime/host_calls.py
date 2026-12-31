"""Lower tensor graphs with synchronous calls to native device routines."""

from dataclasses import asdict
from math import prod
from pathlib import Path

from xdsl.dialects import builtin, func, memref
from xdsl.rewriter import Rewriter

from merlin.common.xdsl_parse import DenseFloatParser
from merlin.compiler.frontend import ir
from merlin.compiler.normalize.canonical import eliminate_dead
from merlin.compiler.normalize.cse import eliminate_common
from merlin.compiler.normalize.fusion import ANCHOR, fuse_pointwise, permuted_copy, read_constants
from merlin.runtime.device_calls import HOST_TEMPORARY_ALIGNMENT, replace_with_call as _replace_with_call


def replace_with_call(module, operation, symbol, *, arguments=None, result_types=None, restore=None):
    """Replace a tensor operation with a bare-pointer output-parameter call."""
    _replace_with_call(module, ir.entry_function(module), operation, symbol, arguments=arguments,
                       result_types=result_types, restore=restore)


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
            other.append(line)
            continue
        op = DenseFloatParser(context, line).parse_operation()
        if not isinstance(op, memref.GlobalOp) or op.sym_name.data in globals_:
            raise ValueError("a host constant must have one tracked global declaration")
        globals_[op.sym_name.data] = op.type, line
    return globals_, "\n".join(other)


def _host_work(function):
    """Elements visited by the host's tensor loops, copies included."""
    total = 0
    for op in function.walk():
        if op.name in ("linalg.transpose", "linalg.reduce"):
            total += prod(op.operands[0].type.get_shape())
        elif op.name == "linalg.generic":
            total += prod(op.get_static_loop_ranges())
        elif op.name in ("tensor.insert_slice", "tensor.pad"):
            total += prod(op.results[0].type.get_shape())
    return total


def remove_layout_copies(module):
    """Cancel the transposes that meet once device calls fix the layouts at their boundaries.

    Each call may want its operands in another order than the program carries, so inverse
    permutations surround the host operations between two calls. Carrying them through is exact.
    The rewrite is kept when it leaves the host less to visit.
    """
    from merlin.compiler.global_opt.layout.propagation import LayoutBudgetExceeded, rewrite_module

    candidate = module.clone()
    try:
        rewrite_module(candidate)
    except LayoutBudgetExceeded:
        return module
    eliminate_common(ir.entry_function(candidate))
    eliminate_dead(ir.entry_function(candidate))
    candidate.verify()
    before, after = (_host_work(ir.entry_function(program)) for program in (module, candidate))
    return candidate if after < before else module


def merge_loops(function):
    """Run each chain of elementwise operations and transposes the device did not take as one loop.

    Until placement they stay apart, because a device may absorb some of them into its readout, and a
    marked conversion is where the framework's value is compared.
    """
    for op in list(function.body.block.ops):
        op.attributes.pop(ANCHOR, None)
        if op.name == "linalg.transpose":
            Rewriter.replace_op(op, permuted_copy(op))
    fuse_pointwise(function)
    read_constants(function)
    eliminate_dead(function)


def bufferize(module, source, directory, *, expand_bf16=False, contraction_lanes=1, data_cache=None,
              reuse_host_temporaries=False, join_in_place=False, timeout=300, contractions=None, stats=None):
    """Keep fixed host temporaries in a caller-owned arena and lower all remaining host IR."""
    from merlin.infra.mlir import separate_results, tensor_to_llvm
    from merlin.infra.processes import run
    from merlin.compiler.global_opt.host_contraction import block_host_contractions
    from merlin.compiler.global_opt.host_permute import block_host_permutes
    from merlin.compiler.global_opt.host_views import fold_repeated_reads, lower_pitched_copies
    from merlin.compiler.ir.certificates import ir_text
    from merlin.runtime.artifact import llvm_tool
    from merlin.runtime.host_math import (
        cast_fp8_once, clamp_before_rounding, move_bf16_as_integers, widen_strict_exp,
    )
    from merlin.runtime.host_phase import place_host_temporaries
    from merlin.runtime.host_recurrence import lower_tensor_recurrences

    module = remove_layout_copies(module)
    function = ir.entry_function(module)
    if any(not isinstance(arg.type, builtin.TensorType) for arg in function.args):
        raise ValueError("native host assembly requires a tensor-only input ABI")
    merge_loops(function)
    lower_tensor_recurrences(module, entry_symbol=function.sym_name.data)
    block_host_contractions(function, lanes=contraction_lanes, stats=contractions)
    if fold_repeated_reads(function):
        eliminate_dead(function)
    readonly = builtin.BoolAttr.from_bool(False)
    function.arg_attrs = builtin.ArrayAttr([
        builtin.DictionaryAttr({**attributes.data, "bufferization.writable": readonly})
        for attributes in (function.arg_attrs or [builtin.DictionaryAttr({}) for _ in function.args])
    ])
    widen_strict_exp(module)
    clamp_before_rounding(module)
    cast_fp8_once(module)
    separate_results(module)
    module.verify()
    source.write_text(ir_text(module))

    pipeline = tensor_to_llvm(bare_pointers=True, expand_bf16=expand_bf16, fuse_host=True, join_in_place=join_in_place)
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
    copies = lower_pitched_copies(function)
    if copies and stats is not None:
        stats["pitched_copies"] = copies
    temporary_bytes = place_host_temporaries(function, reuse=reuse_host_temporaries)
    if temporary_bytes:
        function.properties["sym_name"] = builtin.StringAttr(f"{symbol.data}_with_scratch")
        function.properties["sym_visibility"] = builtin.StringAttr("private")
    if any(isinstance(op, (memref.AllocOp, memref.DeallocOp)) for op in module.walk()):
        raise ValueError("native host assembly did not eliminate all heap operations")
    module.verify()
    header, body = ir.print_generic(module).split("\n", 1)
    buffered.write_text("\n".join((header, *(line for _, line in globals_.values()), body)))
    # Tile after arena assignment, when each host move has fixed backing storage.
    # Device calls keep their original operands and order.
    if data_cache is not None:
        buffered, count = block_host_permutes(module, buffered, directory, data_cache, timeout=timeout, fused=True)
        if count and stats is not None:
            stats["blocked_permutes"] = count
    final = directory / "host.llvm.mlir"
    run([tool, buffered, f"--pass-pipeline=builtin.module({tail}", "-o", final],
        timeout=timeout, log=directory / "host-lowering.log")
    if expand_bf16:
        final.write_text(move_bf16_as_integers(final.read_text()))
    if temporary_bytes and public is not None and public.data != "public":
        raise ValueError("a native entry using scratch must be public")
    return final, temporary_bytes


def compile_host_graph(module, directory: Path, tools, *, timeout=300, contractions=None, stats=None):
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
                               contraction_lanes=profile.contraction_lanes, contractions=contractions,
                               data_cache=profile.data_cache, stats=stats,
                               reuse_host_temporaries=profile.reuse_host_temporaries,
                               join_in_place=profile.join_in_place, timeout=timeout)
    name = "forward_with_scratch" if scratch else "forward"
    host = assemble_llvm(final, directory / "host.o", parameter_count=count + bool(scratch), entry=name,
                         target_triple=profile.target_triple, object_flags=profile.object_flags,
                         compatible_triples=profile.compatible_triples, timeout=timeout,
                         optimize_host_ir=profile.optimize_host_ir, default_startup=profile.target_triple is None and tools.native is None)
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
        entries = {op.callee.root_reference.data for op in ir.entry_function(module).walk()
                   if isinstance(op, func.CallOp)}
        device = assemble_llvm(device_ir, work / "device.o", entry=None, parameter_count=None,
                               target_triple=profile.target_triple, object_flags=profile.object_flags,
                               compatible_triples=profile.compatible_triples, timeout=timeout,
                               stack_entries=entries, default_startup=profile.target_triple is None and tools.native is None)
    from merlin.compiler.global_opt.host_contraction import HostContractions

    contractions = HostContractions()
    stats = {}
    host, scratch = compile_host_graph(module, work, tools, timeout=timeout, contractions=contractions, stats=stats)
    if device.suffix != ".o":
        device_object = work / "device.o"
        run([tools.cc, *tools.cflags, "-c", device, "-o", device_object], timeout=timeout)
        device = device_object
    artifact = work / "linked.o"
    run([tools.cc, "-nostdlib", "-r", host, device, "-o", artifact], timeout=timeout, log=work / "link.log")
    record["artifact"] = artifact.relative_to(directory).as_posix()
    record["host_compilation"] = {"source": record["host_graph"], "temporary_bytes": scratch,
                                  "device_artifact": device.relative_to(directory).as_posix(), **stats}
    if contractions.sites:
        record["host_compilation"]["static_fp_contractions"] = asdict(contractions)
    if tools.profile and tools.profile.optimize_host_ir:
        record["host_compilation"]["llvm_opt_pipeline"] = "default<O2>"
    if tools.profile and tools.profile.contraction_lanes > 1:
        record["host_compilation"]["contraction_lanes"] = tools.profile.contraction_lanes
    if tools.profile and tools.profile.reuse_host_temporaries:
        record["host_compilation"]["reuse_host_temporaries"] = True
    return record
