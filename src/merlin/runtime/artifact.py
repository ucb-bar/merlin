"""Resolve a checked OOT compile result for the bare-pointer C ABI."""

import re
import tempfile
from pathlib import Path

from merlin.common.paths import env
from merlin.infra.processes import ToolError, run
from merlin.infra.toolchains import ToolNotFound, resolve

ARTIFACT_SUFFIXES = (".o", ".s", ".S")
ABIS = ("merlin.c",)


def check_artifact(record: dict, out: Path) -> str:
    """The optional ``artifact`` must be an object or assembly file in ``out`` with a known ``abi``."""
    if "artifact" not in record:
        return ""
    artifact = record.get("artifact")
    if not isinstance(artifact, str) or Path(artifact).suffix not in ARTIFACT_SUFFIXES:
        return f"artifact {artifact!r} is not an object or assembly file ({', '.join(ARTIFACT_SUFFIXES)})"
    path = (out / artifact).resolve()
    if not path.is_relative_to(out.resolve()) or not path.is_file() or path.stat().st_size == 0:
        return f"artifact {artifact!r} is missing, empty or outside the output directory"
    if record.get("abi") not in ABIS:
        return f"artifact abi {record.get('abi')!r} is not one of {', '.join(ABIS)}"
    return ""


def llvm_tool(name: str) -> Path:
    configured = env("MERLIN_" + name.upper().replace("-", "_"))
    if not configured:
        root = env("MERLIN_MLIR_INSTALL")
        bin_dir = env("LLVM_BIN") or (Path(root) / "bin" if root else None)
        if bin_dir:
            configured = Path(bin_dir) / name
    return resolve(name, configured).path


def _check_signature(llvm_ir: str, count: int | None, *, entry: str = "forward") -> None:
    """Read canonical mlir-translate output. The bare-pointer C ABI admits no hidden arguments."""
    # Function names, argument types and attributes come from the verified LLVM module printer.
    # Require the ordinary C argument convention. Attributes like byval, inalloca or a
    # nonzero address space alter the ABI, even though the underlying LLVM type is a pointer.
    if count is None:
        definition = re.search(rf'^define ([^\n]+) @{re.escape(entry)}\(', llvm_ir, re.MULTILINE)
        if definition and {"internal", "private"}.isdisjoint(definition[1].split()):
            return
        raise ValueError(f"host program requires an external definition of {entry}")
    signature = re.search(
        rf'^define (?:(?:dso_local|hidden|protected|ccc|external) )*void @{re.escape(entry)}\(([^\n]*?)\)'
        r'(?: [^\n]*)? \{$', llvm_ir, re.MULTILINE)
    if signature:
        arguments = signature.group(1).split(",") if signature.group(1) else []
        pointer = (r'ptr(?: (?:nocapture|noalias|nonnull|noundef|readonly|readnone|writeonly|'
                   r'align \d+|dereferenceable(?:_or_null)?\(\d+\)|captures\(none\)))*'
                   r' %(?:[-a-zA-Z$._0-9]+|"[^"]+")')
        if len(arguments) == count and all(re.fullmatch(pointer, arg.strip()) for arg in arguments):
            return
    raise ValueError(f"merlin.c requires an external C void {entry} with {count} ordinary pointer parameters")


def link_input(out: Path, record: dict, *, parameter_count: int, target_triple: str | None = None,
               object_flags: tuple[str, ...] = (), compatible_triples: tuple[str, ...] = (),
               destination: Path | None = None) -> Path:
    """Return an OOT link input or compile its declared final LLVM-dialect MLIR to an object.

    The compile record and stage chain must already have passed the OOT probe. Compilers
    emitting their own object or assembly retain responsibility for the declared ABI.
    """
    out = Path(out).resolve()
    if record.get("abi") != "merlin.c":
        raise ValueError("compile.json must declare abi merlin.c for native execution")
    if "artifact" in record:
        error = check_artifact(record, out)
        if error:
            raise ValueError(error)
        return (out / record["artifact"]).resolve()
    stages = record.get("stages")
    if not stages or stages[-1].get("level") != "llvm" or not isinstance(stages[-1].get("ir"), str):
        raise ValueError("compile.json needs a final LLVM-dialect stage to assemble")
    source = (out / stages[-1]["ir"]).resolve()
    if not source.is_relative_to(out) or not source.is_file():
        raise ValueError("final LLVM-dialect stage is missing or outside the compile directory")
    # Stage in the runtime's directory, then publish the complete object atomically.
    destination = destination or out.parent / (out.name + ".merlin.o")
    return assemble_llvm(source, destination, parameter_count=parameter_count, target_triple=target_triple,
                         object_flags=object_flags, compatible_triples=compatible_triples)


def assemble_llvm(source: Path, destination: Path, *, parameter_count: int | None, entry: str | None = "forward",
                  target_triple: str | None = None, object_flags: tuple[str, ...] = (),
                  compatible_triples: tuple[str, ...] = (), timeout: float | None = None) -> Path:
    """Assemble LLVM-dialect MLIR after checking the entry and any declared buffer ABI."""
    with tempfile.TemporaryDirectory(prefix=".assemble-", dir=destination.parent) as work:
        ir, obj = Path(work) / "forward.ll", Path(work) / "forward.o"
        try:
            run([llvm_tool("mlir-translate"), "--mlir-to-llvmir", source, "-o", ir], timeout=timeout)
            text = ir.read_text()
            if entry is not None:
                _check_signature(text, parameter_count, entry=entry)
            triple = re.search(r'^target triple = "([^"]+)"$', text, re.MULTILINE)
            if target_triple is None:
                target_triple = "riscv64-unknown-elf"
                compatible_triples = ("riscv64", "riscv64-unknown-unknown", "riscv64-unknown-none-elf")
                object_flags = ("-mattr=+m,+a,+f,+d,+c", "-target-abi=lp64d", "-code-model=medium", *object_flags)
                target_description = "the RV64 bare-metal linker"
            else:
                target_description = str((target_triple, *compatible_triples))
            if triple and triple[1] not in (target_triple, *compatible_triples):
                raise ValueError(f"target triple {triple[1]} is incompatible with {target_description}")
            run([llvm_tool("llc"), "-O2", f"-mtriple={target_triple}", *object_flags,
                 "-filetype=obj", ir, "-o", obj], timeout=timeout)
        except (ToolNotFound, ToolError) as error:
            raise ValueError(f"assembling OOT LLVM dialect: {error}") from error
        obj.replace(destination)
    return destination
