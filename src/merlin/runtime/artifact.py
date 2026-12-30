"""Resolve a checked OOT compile result for the bare-pointer C ABI."""

import struct
import tempfile
from pathlib import Path
from string import ascii_letters, digits

from merlin.common.digest import sha256_file
from merlin.common.paths import env
from merlin.infra import build_receipts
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


_POINTER_FLAGS = {
    "nocapture", "noalias", "nonnull", "noundef", "readonly", "readnone", "writeonly", "captures(none)",
}
_C_LINKAGE = {"dso_local", "hidden", "protected", "ccc", "external"}


def _fields(text):
    """Split a canonical LLVM parameter list while preserving quoted SSA names."""
    arguments, start, quoted = [], 0, False
    for index, char in enumerate(text):
        if char == '"':
            quoted = not quoted
        elif char == "," and not quoted:
            arguments.append(text[start:index].strip())
            start = index + 1
    if text.strip():
        arguments.append(text[start:].strip())
    return arguments


def _ordinary_pointer(argument: str) -> bool:
    words = argument.split(maxsplit=1)
    if len(words) != 2 or words[0] != "ptr":
        return False
    attrs, percent, name = words[1].partition("%")
    if not percent or not name or not (name.startswith('"') and name.endswith('"')
                                      or all(ch in ascii_letters + digits + "-$._" for ch in name)):
        return False
    flags = iter(attrs.split())
    for flag in flags:
        if flag in _POINTER_FLAGS:
            continue
        if flag == "align" and next(flags, "").isdecimal():
            continue
        base, paren, value = flag.partition("(")
        if (paren and base in {"dereferenceable", "dereferenceable_or_null"}
                and value.endswith(")") and value[:-1].isdecimal()):
            continue
        return False
    return True


def _check_signature(llvm_ir: str, count: int | None, *, entry: str = "forward") -> None:
    """Read canonical mlir-translate output. The bare-pointer C ABI admits no hidden arguments."""
    from merlin.compiler.ir.mlir_query import _closing

    symbol = f" @{entry}("
    for line in llvm_ir.splitlines():
        if not line.startswith("define "):
            continue
        header, found, rest = line.partition(symbol)
        if not found:
            continue
        attributes = header.removeprefix("define ").split()
        if count is None:
            if {"internal", "private"}.isdisjoint(attributes):
                return
            break
        if not attributes or attributes[-1] != "void" or set(attributes[:-1]) - _C_LINKAGE:
            break
        end = _closing("(" + rest, 0, "(", ")")
        if end > 0 and line.endswith(" {"):
            arguments = _fields(rest[:end - 2])
            if len(arguments) == count and all(_ordinary_pointer(arg) for arg in arguments):
                return
        break
    if count is None:
        raise ValueError(f"host program requires an external definition of {entry}")
    raise ValueError(f"merlin.c requires an external C void {entry} with {count} ordinary pointer parameters")


def link_input(out: Path, record: dict, *, parameter_count: int, target_triple: str | None = None,
               object_flags: tuple[str, ...] = (), compatible_triples: tuple[str, ...] = (),
               destination: Path | None = None, abi: str = "merlin.c", default_startup: bool = True) -> Path:
    """Return an OOT link input or compile its declared final LLVM-dialect MLIR to an object.

    The compile record and stage chain must already have passed the OOT probe. Compilers
    emitting their own object or assembly retain responsibility for the declared ABI.
    """
    out = Path(out).resolve()
    if record.get("abi") != abi:
        raise ValueError(f"compile.json must declare abi {abi} for native execution")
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
                         object_flags=object_flags, compatible_triples=compatible_triples,
                         default_startup=default_startup)


def assemble_llvm(source: Path, destination: Path, *, parameter_count: int | None, entry: str | None = "forward",
                  target_triple: str | None = None, object_flags: tuple[str, ...] = (),
                  compatible_triples: tuple[str, ...] = (), timeout: float | None = None,
                  optimize_host_ir: bool = False, stack_entries: set[str] | None = None,
                  default_startup: bool = True) -> Path:
    """Assemble LLVM-dialect MLIR after checking the entry and any declared buffer ABI."""
    with tempfile.TemporaryDirectory(prefix=".assemble-", dir=destination.parent) as work:
        ir, obj = Path(work) / "forward.ll", Path(work) / "forward.o"
        try:
            run([llvm_tool("mlir-translate"), "--mlir-to-llvmir", source, "-o", ir], timeout=timeout)
            text = ir.read_text()
            if entry is not None:
                _check_signature(text, parameter_count, entry=entry)
            prefix = 'target triple = "'
            triple = next((line[len(prefix):-1] for line in text.splitlines()
                           if line.startswith(prefix) and line.endswith('"')), None)
            # Only Merlin's built-in startup has the fixed riscv-tests stack.
            checked = ({entry} if entry is not None else set()) if stack_entries is None else stack_entries
            frame_report = Path(work) / "frames.su"
            check_stack = bool(default_startup and target_triple is None and checked)
            reusable = build_receipts.enabled() and default_startup and target_triple is None and not object_flags
            if target_triple is None:
                # Clang expands the bare-metal shorthand to arch-vendor-os-environment.
                target_triple = "riscv64-unknown-elf"
                compatible_triples = ("riscv64", "riscv64-unknown-unknown",
                                      "riscv64-unknown-unknown-elf", "riscv64-unknown-none-elf")
                object_flags = ("-mattr=+m,+a,+f,+d,+c", "-target-abi=lp64d", "-code-model=medium", *object_flags)
                target_description = "the RV64 bare-metal linker"
            else:
                target_description = str((target_triple, *compatible_triples))
            if triple and triple not in (target_triple, *compatible_triples):
                raise ValueError(f"target triple {triple} is incompatible with {target_description}")
            if optimize_host_ir:
                optimized = ir.with_suffix(".bc")
                run([llvm_tool("opt"), f"-mtriple={target_triple}", "-passes=default<O2>", ir, "-o", optimized],
                    timeout=timeout, log=source.parent / "llvm-optimize.log")
                ir = optimized
            llc = llvm_tool("llc")
            flags = ["-O2", f"-mtriple={target_triple}", *object_flags, "-filetype=obj"]

            def emit():
                report = [f"-stack-usage-file={frame_report}"] if check_stack else []
                run([llc, *flags, *report, ir, "-o", obj], timeout=timeout)
                if reusable and obj.stat().st_size <= build_receipts.MAX_BYTES:
                    frames = frame_report.read_bytes() if check_stack else b""
                    return struct.pack(">Q", len(frames)) + frames + obj.read_bytes()

            # ABI and stack checks stay outside the cached emission. Inline
            # assembly can read external files, so always reassemble it.
            reusable = reusable and "asm" not in text
            if reusable:
                inputs = [build_receipts.tool(llc), flags, check_stack, sha256_file(ir)]
                data, hit = build_receipts.reuse("object", inputs, emit)
                if hit:
                    end = 8 + struct.unpack_from(">Q", data)[0]
                    if check_stack:
                        frame_report.write_bytes(data[8:end])
                    obj.write_bytes(data[end:])
            else:
                emit()
            if check_stack:
                from merlin.runtime.rv64_stack import check_frames

                check_frames(frame_report, checked)
        except (ToolNotFound, ToolError) as error:
            raise ValueError(f"assembling OOT LLVM dialect: {error}") from error
        obj.replace(destination)
    return destination
