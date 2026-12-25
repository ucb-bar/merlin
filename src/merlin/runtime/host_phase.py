"""Compile a host-placed phase with the common C ABI."""

import json
from dataclasses import dataclass, fields
from math import prod
from pathlib import Path

from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.builtin import (
    ArrayAttr,
    BoolAttr,
    CompileTimeFixedBitwidthType,
    DictionaryAttr,
    IndexType,
    ModuleOp,
    NoneAttr,
    i8,
)
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.dialects.memref import (
    AllocOp,
    DeallocOp,
    GlobalOp,
    MemRef,
    MemRefType,
    ViewOp,
)
from xdsl.ir import Block, Region
from xdsl.rewriter import Rewriter

from merlin.common.paths import env as config_env
from merlin.compiler.discovery import discover
from merlin.compiler.frontend.ir import entry_function, parse, print_generic
from merlin.infra.mlir import BUFFERIZE, tensor_to_llvm
from merlin.infra.processes import run

from .artifact import link_input, llvm_tool
from .static import HOST_TEMPORARY_ALIGNMENT
from .toolchain import NativeToolchain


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
    optimize_host_ir: bool = False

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
        optimize = record.get("optimize_host_ir", False)
        if (type(expand) is not bool or (triple is not None and (not isinstance(triple, str) or not triple))
                or type(optimize) is not bool or not _string_list(flags)
                or not _string_list(compatible) or (compatible and triple is None)):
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
                   device_link_inputs=links("device_link_inputs"), optimize_host_ir=optimize)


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


def compile_host(source, directory, count, timeout, *, profile=None, static=False):
    """Compile the prepared host computation, preserving the same bare-pointer ABI as OOT regions."""
    if profile is None:
        profile = HostProfile()
    llvm = directory / "host.llvm.mlir"
    pipeline = tensor_to_llvm(bare_pointers=True, expand_bf16=profile.expand_bf16, bufferized=static)
    record = {"schema": "merlin.runtime.host-phase.v1", "abi": "merlin.c",
              "pipeline": pipeline, "stages": [{"level": "llvm", "ir": llvm.name}]}
    if static:
        # Bare-metal callers can supply one arena instead of linking an allocator.
        buffered = directory / "host.memref.mlir"
        record["bufferization"] = f"builtin.module({BUFFERIZE})"
        run([llvm_tool("mlir-opt"), source, f"--pass-pipeline={record['bufferization']}", "--mlir-print-op-generic",
             "-o", buffered], timeout=timeout, log=directory / "bufferize.log")
        size = _buffer_workspace(buffered)
        record["temporary_bytes"] = size
        count += int(size > 0)
        source = buffered
    run([llvm_tool("mlir-opt"), source, f"--pass-pipeline={pipeline}", "-o", llvm], timeout=timeout,
        log=directory / "mlir-opt.log")
    if profile.optimize_host_ir:
        record["llvm_opt_pipeline"] = "default<O2>"
    (directory / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
    return link_input(directory, record, parameter_count=count, target_triple=profile.target_triple,
                      object_flags=profile.object_flags, compatible_triples=profile.compatible_triples,
                      optimize_host_ir=profile.optimize_host_ir)


def _buffer_workspace(path):
    """Keep the constants printed by upstream MLIR while assigning a static workspace."""
    # As in incremental-migration@1f0e21cce runtime/host_calls.py, reserve globals
    # verbatim. xDSL parses dense<0xFF800000> as an integer magnitude, losing -inf.
    globals_, lines = [], []
    for line in path.read_text().splitlines():
        (globals_ if line.startswith('  "memref.global"()') else lines).append(line)
    module = parse("\n".join(lines), dialects=(MemRef,))
    size = place_host_temporaries(entry_function(module))
    if any(isinstance(op, (AllocOp, DeallocOp, GlobalOp)) for op in module.walk()):
        raise ValueError("unexpected allocation or global in static host computation")
    module.verify()
    header, body = print_generic(module).split("\n", 1)
    path.write_text("\n".join((header, *globals_, body)))
    return size


def outline_host(inputs, outputs, operations):
    """Outline a placed tensor region in its ordered graph ABI."""
    block = Block(arg_types=[value.type for value in inputs])
    values = dict(zip(inputs, block.args, strict=True))
    for op in operations:
        block.add_op(op.clone(value_mapper=values))
    block.add_op(ReturnOp(*(values[value] for value in outputs)))
    # Graph arguments are borrowed values. Bufferization must preserve them when a
    # destination-style operation creates the next version of a tensor.
    read_only = DictionaryAttr({"bufferization.writable": BoolAttr.from_bool(False)})
    function = FuncOp("forward", ([v.type for v in inputs], [v.type for v in outputs]), Region(block),
                      arg_attrs=ArrayAttr(read_only for _ in inputs))
    module = ModuleOp([function])
    module.verify()
    return print_generic(module)


def place_host_temporaries(function: FuncOp) -> int:
    """Replace fixed allocations in a bufferized phase with a caller-owned temporary arena."""
    block = function.body.block
    allocations = []
    size = 0
    alignment = HOST_TEMPORARY_ALIGNMENT
    for op in function.walk():
        if not isinstance(op, AllocOp):
            continue
        typ = op.memref.type
        required = op.alignment.value.data if op.alignment is not None else 1
        element = typ.element_type
        if (op.parent is not block or op.operands or not isinstance(typ.layout, NoneAttr)
                or not isinstance(typ.memory_space, NoneAttr) or any(n < 0 for n in typ.get_shape())
                or not isinstance(element, CompileTimeFixedBitwidthType)
                or required < 1 or alignment % required):
            raise ValueError("host temporary requires a static dense entry-block allocation")
        size = -(-size // alignment) * alignment
        allocations.append((op, size))
        size += max(1, prod(typ.get_shape()) * element.compile_time_size)
    if not allocations:
        return 0

    scratch = block.insert_arg(MemRefType(i8, (size,)), len(block.args))
    if function.arg_attrs is not None:
        function.arg_attrs = ArrayAttr([*function.arg_attrs, DictionaryAttr({})])
    function.update_function_type()
    for op, offset in allocations:
        displacement = ConstantOp.from_int_and_width(offset, IndexType())
        view = ViewOp(scratch, displacement, [], op.memref.type)
        Rewriter.replace_op(op, [displacement, view])
    return size
