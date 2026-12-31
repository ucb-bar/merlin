"""Compile a host-placed phase with the common C ABI."""

import json
from dataclasses import asdict, dataclass, fields
from math import prod
from pathlib import Path

from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.builtin import (
    ArrayAttr, BoolAttr, CompileTimeFixedBitwidthType, DictionaryAttr, IndexType, ModuleOp, NoneAttr,
    TensorType, i8,
)
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.dialects.memref import AllocOp, LoadOp, MemRefType, ViewOp
from xdsl.ir import Block, Region
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.common.paths import env as config_env
from merlin.compiler.discovery import discover
from merlin.compiler.frontend.ir import parse_stage, print_generic
from merlin.infra.mlir import separate_results, tensor_to_llvm
from merlin.infra.processes import run

from .artifact import assemble_llvm, llvm_tool
from .host_math import cast_fp8_once, clamp_before_rounding, move_bf16_as_integers, widen_strict_exp
from .static import HOST_TEMPORARY_ALIGNMENT
from .toolchain import NativeToolchain


@dataclass(frozen=True)
class DataCache:
    """The first data cache of the host core."""

    bytes: int
    line_bytes: int


@dataclass(frozen=True)
class HostProfile:
    """Options and ordered link inputs supplied by the compiler repository."""

    expand_bf16: bool = False
    target_triple: str | None = None
    object_flags: tuple[str, ...] = ()
    link_inputs: tuple[str | Path, ...] | None = None
    compatible_triples: tuple[str, ...] = ()
    toolchain: NativeToolchain | None = None
    cycle_reader: Path | None = None
    device_link_inputs: tuple[str | Path, ...] | None = None
    optimize_host_ir: bool = True
    contraction_lanes: int = 1
    reuse_host_temporaries: bool = True
    data_cache: DataCache | None = None
    join_in_place: bool = False

    @classmethod
    def load(cls, repo: Path) -> "HostProfile":
        path = repo / "runtime" / "host.json"
        if not path.is_file():
            return cls()
        record = json.loads(path.read_text())
        keys = {field.name for field in fields(cls)}
        if not isinstance(record, dict) or set(record) - keys:
            raise ValueError(f"{path}: invalid host profile")
        expand = record.get("expand_bf16", False)
        triple = record.get("target_triple")
        flags = record.get("object_flags", [])
        compatible = record.get("compatible_triples", [])
        optimize_host_ir = record.get("optimize_host_ir", True)
        contraction_lanes = record.get("contraction_lanes", 1)
        reuse_host_temporaries = record.get("reuse_host_temporaries", True)
        data_cache = record.get("data_cache")
        join_in_place = record.get("join_in_place", False)
        if (type(expand) is not bool or (triple is not None and (not isinstance(triple, str) or not triple))
                or not _string_list(flags)
                or not _string_list(compatible) or (compatible and triple is None)
                or type(optimize_host_ir) is not bool or type(contraction_lanes) is not int
                or not 1 <= contraction_lanes <= 8 or type(reuse_host_temporaries) is not bool
                or (data_cache is not None and not _cache_record(data_cache)) or type(join_in_place) is not bool):
            raise ValueError(f"{path}: invalid host profile options")

        def source(name):
            if not isinstance(name, str) or not name or Path(name).is_absolute():
                raise ValueError(f"{path}: invalid runtime source {name!r}")
            resolved = (path.parent / name).resolve()
            if not resolved.is_relative_to(repo.resolve()) or not resolved.is_file():
                raise ValueError(f"{path}: invalid runtime source {name!r}")
            return resolved

        def links(key):
            if key not in record:
                return None
            values = record[key]
            if not isinstance(values, list):
                raise ValueError(f"{path}: invalid {key}")
            inputs = []
            for value in values:
                if isinstance(value, str) and value:
                    inputs.append(value)
                elif isinstance(value, dict) and value.keys() == {"file"}:
                    inputs.append(source(value["file"]))
                else:
                    raise ValueError(f"{path}: invalid {key}")
            return tuple(inputs)

        runtime = None
        if "toolchain" in record:
            options = record["toolchain"]
            paths = ("cc", "objcopy", "bin_dir", "runtime_root", "linker_script")
            lists = ("cflags", "includes", "startup")
            if (not isinstance(options, dict) or set(options) - {"checkout_env"} != set(paths + lists)
                    or not all(_relative(options[key]) for key in paths)
                    or not all(_string_list(options[key]) for key in lists)
                    or not all(_relative(name) for key in ("includes", "startup") for name in options[key])
                    or triple is None or not {"cycle_reader", "link_inputs", "device_link_inputs"} <= record.keys()):
                raise ValueError(f"{path}: invalid native toolchain options")
            checkout = repo.resolve()
            if "checkout_env" in options:
                key = options["checkout_env"]
                if not isinstance(key, str) or not key.isidentifier():
                    raise ValueError(f"{path}: invalid toolchain checkout_env")
                value = config_env(key)
                checkout = Path(value).resolve() if value else None
            runtime = NativeToolchain(checkout=checkout, **{key: options[key] for key in paths},
                                      **{key: tuple(options[key]) for key in lists})
        cycle = source(record["cycle_reader"]) if "cycle_reader" in record else None
        return cls(expand_bf16=expand, target_triple=triple, object_flags=tuple(flags), link_inputs=links("link_inputs"),
                   compatible_triples=tuple(compatible), toolchain=runtime, cycle_reader=cycle,
                   device_link_inputs=links("device_link_inputs"), optimize_host_ir=optimize_host_ir,
                   contraction_lanes=contraction_lanes, reuse_host_temporaries=reuse_host_temporaries,
                   data_cache=DataCache(**data_cache) if data_cache else None, join_in_place=join_in_place)


def _cache_record(value):
    return (isinstance(value, dict) and value.keys() == {"bytes", "line_bytes"}
            and all(type(size) is int and size > 0 for size in value.values()))


def _string_list(values):
    return isinstance(values, list) and all(isinstance(value, str) and value for value in values)


def _relative(name):
    return isinstance(name, str) and bool(name) and not Path(name).is_absolute() and ".." not in Path(name).parts


def phase_placement(program, contract, forms):
    """Use selected interface dispatches when available; prepared compilers may perform further rewrites."""
    if forms is not None:
        return {"executor": "oot" if forms else "host", "dispatch_forms": forms}
    if contract is None:
        return {"executor": "oot", "reason": "placement delegated to prepared-input compiler"}
    report = discover(contract, program.module, limit=1, regions_only=True)
    counts = {kind: len(report.get(kind, ())) for kind in ("regions", "rewrite_candidates", "conditional_candidates")}
    return {"executor": "oot" if any(counts.values()) else "host", "design_sha256": contract.sha256,
            "dispatch_candidates": counts}


def compile_host(source, directory, count, timeout, *, profile=HostProfile(), stack_limit=None,
                 entry="forward", destination=None, abi="merlin.c"):
    """Compile standard MLIR, with the bare-pointer buffer ABI when count is given. Record that ABI by its name.

    A program with a result whose size is known only at run time exports MLIR's C wrapper instead. The wrapper takes
    one pointer to the result descriptors, then one pointer to each argument descriptor.
    """
    from merlin.compiler.global_opt.host_contraction import HostContractions, block_host_contractions
    from merlin.compiler.global_opt.host_permute import block_host_permutes
    from merlin.compiler.global_opt.host_views import fold_repeated_reads
    from merlin.compiler.normalize.canonical import eliminate_dead
    from merlin.compiler.ir.certificates import ir_text
    from merlin.runtime.host_recurrence import lower_tensor_recurrences

    module = parse_stage(source.read_text(), timeout=timeout)
    signature = next((op.function_type for op in module.ops if isinstance(op, FuncOp) and op.sym_name.data == entry), None)
    sized = count is not None and signature is not None and any(
        extent < 0 for kind in signature.outputs if isinstance(kind, TensorType) for extent in kind.get_shape())
    recurrences = lower_tensor_recurrences(module, entry_symbol=entry) if count is not None else 0
    if sized:
        entry, count, abi = f"_mlir_ciface_{entry}", 1 + len(signature.inputs), "mlir.ciface"
    rewritten_math = widen_strict_exp(module) + clamp_before_rounding(module) + cast_fp8_once(module)
    contractions = HostContractions()
    blocked = folded = 0
    for func in module.ops:
        if isinstance(func, FuncOp) and len(func.body.blocks) == 1:
            blocked += block_host_contractions(func, lanes=profile.contraction_lanes, stats=contractions)
            if changes := fold_repeated_reads(func):
                folded += changes
                eliminate_dead(func)
    separated = separate_results(module)
    if rewritten_math or blocked or folded or recurrences or separated:
        module.verify()
        restructured = blocked or folded or recurrences or separated
        rewritten = directory / ("host-rewritten.mlir" if restructured else "widened-math.mlir")
        if rewritten == source:
            rewritten = directory / "host-math.mlir"
        rewritten.write_text(ir_text(module))
        source = rewritten
    permutes = 0
    if profile.data_cache:
        source, permutes = block_host_permutes(module, source, directory, profile.data_cache, timeout=timeout)
    llvm = directory / "host.llvm.mlir"
    pipeline = tensor_to_llvm(bare_pointers=True, expand_bf16=profile.expand_bf16, stack_limit=stack_limit,
                              join_in_place=profile.join_in_place, sized_results=sized)
    run([llvm_tool("mlir-opt"), source, f"--pass-pipeline={pipeline}", "-o", llvm], timeout=timeout,
        log=directory / "mlir-opt.log")
    if profile.expand_bf16:
        llvm.write_text(move_bf16_as_integers(llvm.read_text()))
    destination = destination or directory.parent / (directory.name + ".merlin.o")
    artifact = assemble_llvm(llvm, destination, parameter_count=count, entry=entry,
                             target_triple=profile.target_triple, object_flags=profile.object_flags,
                             compatible_triples=profile.compatible_triples, timeout=timeout,
                             optimize_host_ir=profile.optimize_host_ir, default_startup=profile.toolchain is None)
    record = {"schema": "merlin.runtime.host-phase.v1", "abi": abi if count is not None else "target.c",
              "entry": entry,
              "pipeline": pipeline, "stages": [{"level": "llvm", "ir": llvm.name}]}
    if profile.optimize_host_ir:
        record["llvm_opt_pipeline"] = "default<O2>"
    if contractions.sites:
        record["static_fp_contractions"] = asdict(contractions)
    if profile.contraction_lanes > 1:
        record["contraction_lanes"] = profile.contraction_lanes
    if permutes:
        record["blocked_permutes"] = permutes
    if recurrences:
        record["owned_tensor_recurrences"] = recurrences
    if artifact.is_relative_to(directory):
        record["artifact"] = artifact.relative_to(directory).as_posix()
    (directory / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
    return artifact


def outline_host(inputs, outputs, operations, *, join_in_place=False):
    """Outline a placed tensor region in its ordered graph ABI.

    With ``join_in_place``, its static joins and slices are rewritten for a host profile of that name.
    """
    block = Block(arg_types=[value.type for value in inputs])
    values = dict(zip(inputs, block.args, strict=True))
    for op in operations:
        block.add_op(op.clone(value_mapper=values))
    block.add_op(ReturnOp(*(values[value] for value in outputs)))
    if join_in_place:
        from merlin.compiler.global_opt.host_slices import simplify_host_slices

        simplify_host_slices(block)
    # Graph arguments are borrowed values. Bufferization must preserve them when a
    # destination-style operation creates the next version of a tensor.
    read_only = DictionaryAttr({"bufferization.writable": BoolAttr.from_bool(False)})
    function = FuncOp("forward", ([v.type for v in inputs], [v.type for v in outputs]), Region(block),
                      arg_attrs=ArrayAttr(read_only for _ in inputs))
    module = ModuleOp([function])
    module.verify()
    return print_generic(module)


def list_pointers(function: FuncOp) -> None:
    """Give a bufferized phase the signature of POINTER_LIST_ABI, a base and one list in place of its arguments.

    Each operation of the entry block loads the pointers that it uses. A load at the entry would keep every pointer
    live, and the compiler would spill them all to the stack. One operation that uses many arguments still keeps its
    own pointers live, at about 8 stack bytes for each. The base is an argument, so LLVM knows nothing about it. A
    null constant here would let it treat every access as undefined.
    """
    block, index = function.body.block, IndexType()
    arguments = list(block.args)
    base = block.insert_arg(MemRefType(i8, ((1 << 63) - 1,)), len(arguments))
    pointers = block.insert_arg(MemRefType(index, (len(arguments),)), len(arguments) + 1)
    for position, argument in enumerate(arguments):
        views = {}
        for use in list(argument.uses):
            user = use.operation
            while user.parent is not block:
                user = user.parent_op()
            if user not in views:
                place = ConstantOp.from_int_and_width(position, index)
                pointer = LoadOp.get(pointers, [place])
                views[user] = ViewOp(base, pointer, [], argument.type)
                Rewriter.insert_op([place, pointer, views[user]], InsertPoint.before(user))
            use.operation.operands[use.index] = views[user].results[0]
        block.erase_arg(argument)
    function.arg_attrs = None
    function.update_function_type()


def place_host_temporaries(function: FuncOp, *, reuse=False) -> int:
    """Replace fixed allocations in a bufferized phase with a caller-owned temporary arena."""
    from merlin.compiler.placement.outlined import in_conditional_scope

    from .host_arena import allocate

    block = function.body.block
    allocations = []
    alignment = HOST_TEMPORARY_ALIGNMENT
    for op in function.walk():
        if not isinstance(op, AllocOp):
            continue
        typ = op.memref.type
        required = op.alignment.value.data if op.alignment is not None else 1
        element = typ.element_type
        if (not in_conditional_scope(op, block) or op.operands or not isinstance(typ.layout, NoneAttr)
                or not isinstance(typ.memory_space, NoneAttr) or any(n < 0 for n in typ.get_shape())
                or not isinstance(element, CompileTimeFixedBitwidthType)
                or required < 1 or alignment % required):
            raise ValueError("host temporary requires a static dense allocation in the entry or an scf.if branch")
        allocations.append((op, max(1, prod(typ.get_shape()) * element.compile_time_size)))
    if not allocations:
        return 0

    for op, _ in allocations:
        if op.parent is block:
            continue
        ancestor = op.parent_op()
        while ancestor.parent is not block:
            ancestor = ancestor.parent_op()
        # One allocation per lexical site lives for the whole invocation. The
        # arena pins every slot whose address is used or forwarded in a region.
        op.detach()
        block.insert_op_before(op, ancestor)
    offsets, size = allocate(block, allocations, reuse=reuse)
    scratch = block.insert_arg(MemRefType(i8, (size,)), len(block.args))
    if function.arg_attrs is not None:
        function.arg_attrs = ArrayAttr([*function.arg_attrs, DictionaryAttr({})])
    function.update_function_type()
    for op, _ in allocations:
        offset = offsets[op]
        displacement = ConstantOp.from_int_and_width(offset, IndexType())
        view = ViewOp(scratch, displacement, [], op.memref.type)
        Rewriter.replace_op(op, [displacement, view])
    return size
