"""Merlin's bare-metal merlin.c session harness and exact output readback."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import subprocess
from typing import TYPE_CHECKING

import numpy as np

from merlin.common import cpu_pool
from merlin.common.digest import sha256_file
from merlin.common.text import hexadecimal
from merlin.compiler.frontend.bundle import stored_element
from merlin.compiler.normalize.weights import STORED
from merlin.oot.engines import MARKER, STACK_OVERRUN_EXIT
from merlin.runtime import rv64_stack
from merlin.verification.numerical import FloatPolicy, read_npz, read_safetensors
from merlin.verification.reference import storage_dtype

from .abi import Param, returns_descriptors
from .packing import WeightPack, bindings
from .artifact import ARTIFACT_SUFFIXES
from .output_checks import FLOAT_CTYPES, float_check, word_check, word_prepare
from .toolchain import Tools, host_link_inputs

if TYPE_CHECKING:
    from merlin.compiler.frontend import Bundle


# RV64 medany uses signed PC-relative offsets. Leave headroom for host code,
# compiled temporary arenas and platform objects that are outside the harness.
RV64_NEAR_IMAGE_BUDGET = (1 << 31) - (1 << 28)
_PAYLOAD_SECTION = '.section .merlin_session_payload,"a",@progbits'
_POINTER_SECTION = '.section .rodata.merlin_session_table,"a",@progbits'
_TENSOR_ALIGNMENT = 64


@dataclass(frozen=True)
class SessionHarness:
    source: Path
    arguments: Path
    far_arguments: bool
    input_sequences: tuple[dict, ...] = ()
    feedback_rotations: tuple[dict, ...] = ()


@dataclass(frozen=True)
class CompiledPhase:
    """A caller-checked native `forward` and its physical bare-pointer ABI."""

    name: str
    artifact: Path
    parameters: Sequence[Param]
    layouts: Mapping[int, dict] = field(default_factory=dict)
    packs: tuple[WeightPack, ...] = ()


@dataclass(frozen=True)
class LinkedSession:
    elf: Path
    harness: SessionHarness
    phase_objects: tuple[Path, ...]
    link_input_sha256: tuple[str, ...]


def rename_phase(obj, directory, entry, objcopy, *, symbol="forward", env=None):
    """Rename ``symbol`` and localize other definitions before linking a phase."""
    renamed, final = directory / "renamed.o", directory / "phase.o"
    subprocess.run([objcopy, "--redefine-sym", f"{symbol}={entry}", obj, renamed], check=True, env=env)
    subprocess.run([objcopy, "--keep-global-symbol", entry, renamed, final], check=True, env=env)
    return final


def link_compiled_session(bundle: Bundle | str | Path, phases: Sequence[CompiledPhase], out: str | Path, *,
                          tools: Tools, repeats=None, inputs=None, input_sequences=None, storage_type=None,
                          argument_layout="auto", link_inputs=None, host=False, rotate_feedback=False,
                          goldens=None) -> LinkedSession:
    """Link already-compiled phases in bundle order, validating their declared tensor ABI.

    Phase objects or assembly must implement the supplied bare-pointer `forward`.
    The caller owns compilation and verification of those machine artifacts.
    Supply independent final outputs in result order to check them on the
    target after timing. Otherwise the caller must validate the UART readback.
    """
    from merlin.compiler.frontend import Bundle, open_bundle

    from .host_phase import HostProfile

    if not isinstance(bundle, Bundle):
        bundle = open_bundle(bundle)
    if not phases or tuple(phase.name for phase in phases) != tuple(program.name for program in bundle.programs):
        raise ValueError("compiled phase names must match the bundle in order")
    if argument_layout not in {"auto", "near", "far"}:
        raise ValueError("argument layout must be near, far or auto")
    if tools.native is not None:
        if argument_layout == "far":
            raise ValueError("far session arguments require the built-in RV64 linker and startup")
        argument_layout = "near"

    out = Path(out).resolve()
    elf = out / "session.elf"
    objects = [Path(phase.artifact).resolve(strict=True) for phase in phases]
    if any(not obj.is_file() or obj.suffix not in ARTIFACT_SUFFIXES or not obj.stat().st_size for obj in objects):
        raise ValueError("a compiled phase must supply a nonempty object or assembly file")
    phase_dirs = [out / f"phase-{index}" for index in range(len(phases))]
    outputs = [elf, out / "arguments.S", out / "arguments.bin", out / "session.c"]
    for directory in phase_dirs:
        outputs.extend(directory / name for name in ("phase-input.o", "renamed.o", "phase.o"))
    if any(directory.is_symlink() for directory in phase_dirs) or any(
        path.exists() or path.is_symlink() for path in outputs
    ):
        raise ValueError("the output directory already contains session linker files")
    out.mkdir(parents=True, exist_ok=True)

    profile = tools.profile or HostProfile()
    with cpu_pool.slot(label="link compiled session"):
        harness = write_harness(out, bundle, repeats or {}, inputs or {},
                                [(phase.parameters, phase.layouts) for phase in phases],
                                cycle_reader=profile.cycle_reader, storage_type=storage_type,
                                packs={phase.name: phase.packs for phase in phases},
                                argument_layout=argument_layout, input_sequences=input_sequences,
                                rotate_feedback=rotate_feedback, goldens=goldens, stack_guard=tools.native is None)
        env = tools.child_env()
        linked, selected_digests = [], []
        for index, (obj, directory) in enumerate(zip(objects, phase_dirs, strict=True)):
            directory.mkdir(exist_ok=True)
            selected_digests.append(sha256_file(obj))
            if obj.suffix != ".o":
                assembled = directory / "phase-input.o"
                subprocess.run([tools.cc, *tools.cflags, "-c", obj, "-o", assembled], check=True, env=env)
                obj = assembled
            symbol = "_mlir_ciface_forward" if returns_descriptors(phases[index].parameters) else "forward"
            linked.append(rename_phase(obj, directory, f"merlin_phase_{index}", tools.objcopy, symbol=symbol, env=env))
        if error := tools.link([harness.source, harness.arguments, *linked], elf, host=host,
                               link_inputs=host_link_inputs(profile) if link_inputs is None else link_inputs,
                               far_session=harness.far_arguments):
            raise RuntimeError(f"session link: {error}")
    return LinkedSession(elf, harness, tuple(linked), tuple(selected_digests))


def session_bindings(bundle):
    """Separate first-invocation producers from same-phase feedback."""
    initial, feedback = {}, {}
    for edge in [*bundle.bindings, *bundle.feedback_bindings]:
        sink = edge["to"]["program"], edge["to"]["input"]
        source = edge["from"]["program"], edge["from"]["result"]
        ports = feedback if source[0] == sink[0] else initial
        if sink in ports:
            raise ValueError(f"ambiguous producers for {sink}")
        ports[sink] = source
    return initial, feedback


def _tensor_bytes(ref):
    return prod(ref.shape) * np.dtype(storage_dtype(ref.dtype)).itemsize


def _feedback_rotations(bundle, repeats, phases, recurrent, packs):
    """Admit only one-to-one feedback edges with the same dense native representation."""
    consumers = Counter(recurrent.values())
    rotations = {}
    for program, (params, layouts) in zip(bundle.programs, phases, strict=True):
        ports = {i: j for j, (i, _) in enumerate(bindings(program, packs.get(program.name, ())))}
        if repeats.get(program.name, 1) < 2 or len(params) != len(ports) + len(program.results):
            continue
        inputs = [(index, argument) for index, argument in enumerate(program.arguments) if argument.kind == "input"]
        for port, (index, argument) in enumerate(inputs):
            sink = program.name, port
            source = recurrent.get(sink)
            if source is None or consumers[source] != 1 or index in layouts:
                continue
            result = source[1]
            if source[0] != program.name or not 0 <= result < len(program.results):
                raise ValueError(f"{program.name}: feedback must name a result of the same phase")
            target, origin = params[ports[index]], params[len(ports) + result]
            stored = program.results[result].tensor
            if (target.output or not origin.output
                    or (stored.dtype, stored.shape) != (argument.tensor.dtype, argument.tensor.shape)
                    or (target.element, target.shape) != (origin.element, origin.shape) or not _tensor_bytes(stored)):
                continue
            rotations[sink] = source
    return rotations


def _aligned_tensor_bytes(size):
    return (max(1, size) + _TENSOR_ALIGNMENT - 1) // _TENSOR_ALIGNMENT * _TENSOR_ALIGNMENT


def _argument(program, arg, supplied, files):
    if supplied is None:
        file = arg.tensor.file
        path = (program.directory / file).resolve()
        if file not in program.record["files"] or not path.is_relative_to(program.directory.resolve()):
            raise ValueError(f"unexpected execution argument source {file!r}")
        if file not in files:
            read = read_safetensors if file.endswith(".safetensors") else read_npz
            files[file] = read(path)
        value = files[file][arg.tensor.key]
    else:
        value = np.asarray(supplied)
    if value.shape != arg.tensor.shape or value.dtype != np.dtype(storage_dtype(arg.tensor.dtype)):
        raise ValueError(f"{program.name} argument {arg.name}: expected {arg.tensor.dtype}{arg.tensor.shape}")
    return value


def _embed_argument(stream, arguments, weights, symbol, value, *, reusable):
    # Weight layout conversion has already run. Hash exactly the bytes the phase ABI reads.
    key = None
    if reusable:
        data = memoryview(value).cast("B") if value.nbytes else b""
        key = value.shape, value.dtype, sha256(data).digest()
        if (existing := weights.get(key)) is not None:
            return existing
    offset = stream.tell()
    value.tofile(stream)
    arguments.append((symbol, offset, value.nbytes))
    if key is not None:
        weights[key] = symbol
    return symbol


def _descriptor_words(rank):
    """The 64-bit words of a memref descriptor: two pointers, an offset, the sizes and the strides."""
    return 3 + 2 * rank


def _descriptor(value, shape):
    """A C expression for the address of the descriptor of a dense tensor at ``value``."""
    strides = [prod(shape[axis + 1:]) for axis in range(len(shape))]
    return f"(long[]){{{', '.join(map(str, [f'(long)({value})', f'(long)({value})', 0, *shape, *strides]))}}}"


def _assembly(binary, arguments, far):
    path = json.dumps(str(binary.resolve()))
    assembly = []
    for symbol, offset, size in arguments:
        assembly.extend([_PAYLOAD_SECTION if far else ".section .rodata", f".balign {_TENSOR_ALIGNMENT}"])
        if far:
            assembly.append(f".Lbytes_{symbol}:")
        else:
            assembly.extend([f".globl {symbol}", f"{symbol}:"])
        assembly.append(f".incbin {path}, {offset}, {size}" if size else ".byte 0")
    if far:
        assembly.extend([_POINTER_SECTION, ".balign 8"])
        for symbol, _, _ in arguments:
            assembly.extend([f".globl {symbol}", f".hidden {symbol}", f"{symbol}: .quad .Lbytes_{symbol}"])
    return "\n".join(assembly) + "\n"


def _session_checks(program, goldens, stream, embedded, final_output):
    """Poison the returned buffers before execution and compare them after completion."""
    if not program.results or len(program.results) != len(goldens):
        raise ValueError("expected one golden per final session result")
    prepare, checks = [], ["  long bad = 0; int reported_exact_mismatch = 0;"]
    for index, (result, expected) in enumerate(zip(program.results, goldens, strict=True)):
        tensor = result.tensor
        value = np.asarray(expected)
        if value.shape != tensor.shape or value.dtype != np.dtype(storage_dtype(tensor.dtype)):
            raise ValueError(f"session result {index}: expected {tensor.dtype}{tensor.shape}")
        name = f"returned_{index}"
        _embed_argument(stream, embedded, {}, name + "_expected", value, reusable=False)
        prepare.append(f"  unsigned char *const {name} = {final_output(program.name, index)};")
        prepare.append(word_prepare(name, value.nbytes))
        if value.dtype in FLOAT_CTYPES:
            checks.append(float_check(name, value, FloatPolicy()))
        else:
            checks.append(word_check(name, index, value.size, value.itemsize))
    checks.append(f'  printf("{MARKER} cycles=%lu mismatches=%ld\\n", elapsed, bad);')
    checks.append("  return bad != 0;")
    return prepare, checks


def write_harness(out, bundle, repeats, inputs, phases, *, packs=None, cycle_reader: Path | None = None, storage_type=None,
                  argument_layout="near", input_sequences=None, rotate_feedback=False, goldens=None,
                  stack_guard=False) -> SessionHarness:
    """Emit one ELF entry for the session using the declared argument sources and live producer edges."""
    if set(repeats) - {p.name for p in bundle.programs} or any(
        type(count) is not int or count < 1 or count > 2**31 - 1 for count in repeats.values()
    ):
        raise ValueError("repeat counts require declared phase names and positive int32 values")
    if argument_layout not in {"near", "far", "auto"}:
        raise ValueError("argument layout must be near, far or auto")

    def matches_storage(param, binding):
        stored = binding.tensor.dtype
        authored = storage_type(binding) if storage_type is not None else stored_element(stored)
        return (param.element == authored and (authored == stored
                or np.dtype(storage_dtype(authored)).itemsize == np.dtype(storage_dtype(stored)).itemsize))

    initial, recurrent = session_bindings(bundle)
    packs = packs or {}
    if set(packs) - {p.name for p in bundle.programs}:
        raise ValueError("weight packs require a declared phase")
    rotations = _feedback_rotations(bundle, repeats, phases, recurrent, packs) if rotate_feedback else {}
    rotated_results = set(rotations.values())
    pending = dict(inputs)
    sequences = dict(input_sequences or {})
    if sequences.keys() & pending.keys():
        raise ValueError("a session input cannot have both a constant override and an invocation sequence")
    phase_indexes = {p.name: i for i, p in enumerate(bundle.programs)}

    def output(phase, idx):
        return f"out_{phase_indexes[phase]}_{idx}"

    def final_output(phase, idx):
        symbol = output(phase, idx)
        return f"{symbol}[{(repeats[phase] - 1) % 2}]" if (phase, idx) in rotated_results else symbol

    declarations, calls, embedded = [], [], []
    sequence_records, rotation_records = [], []
    weights = {}
    mutable_bytes = 0
    binary = out / "arguments.bin"
    with binary.open("wb") as stream:
        for i, (p, phase) in enumerate(zip(bundle.programs, phases, strict=True)):
            params, layouts = phase
            count = repeats.get(p.name, 1)
            physical = bindings(p, packs.get(p.name, ()))
            if len(params) != len(physical) + len(p.results):
                raise ValueError(f"{p.name}: compiled function arity differs from bundle")
            described = returns_descriptors(params)
            if described and (count > 1 or p is not bundle.programs[-1] or goldens is not None):
                raise ValueError(f"{p.name}: only the last phase, run once and read back by the caller, can return "
                                 "a result that it sizes itself")
            argtypes = ["void *" if v.output else "const void *" for v in params]
            if described:
                argtypes = ["void *", *argtypes[:len(physical)]]
            declarations.append(f"extern void merlin_phase_{i}({', '.join(argtypes) or 'void'});")
            files, arguments, feedback = {}, [], []
            input_index = 0
            if any(type(index) is not int or not 0 <= index < len(p.arguments) for index in layouts):
                raise ValueError(f"{p.name}: compiled input layout index is outside the signature")

            def stored(index):
                value = _argument(p, p.arguments[index], None, files)
                if index in layouts:
                    layout = layouts[index]
                    axes = tuple(layout["permutation"])
                    if (any(type(axis) is not int for axis in axes) or sorted(axes) != list(range(value.ndim))
                            or tuple(value.shape[axis] for axis in axes) != tuple(layout["bound_shape"])):
                        raise ValueError(f"{p.name} argument {index}: invalid packed weight layout")
                    value = value.transpose(axes)
                return value

            for (j, pack), param in zip(physical, params[:len(physical)], strict=True):
                arg = p.arguments[j]
                if pack is not None:
                    if (param.output or param.shape != pack.shape
                            or not all(matches_storage(param, p.arguments[k]) for k in pack.sources)):
                        raise ValueError(f"{p.name}: invalid packed weight ABI")
                    value = np.ascontiguousarray(pack.bind(stored))
                    arguments.append(_embed_argument(stream, embedded, weights, f"in_{i}_{j}", value, reusable=True))
                    continue
                key = (p.name, input_index)
                source = next_source = None
                if arg.kind == "input":
                    source, next_source = initial.get(key), recurrent.get(key)
                    input_index += 1
                if (param.output or not matches_storage(param, arg)
                        or param.shape != tuple(layouts.get(j, {}).get("bound_shape", arg.tensor.shape))):
                    raise ValueError(f"{p.name} argument {j}: compiled signature differs from binding")
                if arg.kind == "input" and key in sequences and source is None and next_source is None:
                    sequence = np.asarray(sequences.pop(key))
                    if (sequence.shape != (count, *arg.tensor.shape)
                            or sequence.dtype != np.dtype(storage_dtype(arg.tensor.dtype))):
                        raise ValueError(f"{p.name} input {key[1]}: expected {count} invocations of "
                                         f"{arg.tensor.dtype}{arg.tensor.shape}")
                    sequence = np.ascontiguousarray(sequence)
                    sequence_records.append({"phase": p.name, "input": key[1], "invocations": count,
                                             "sha256": sha256(sequence.reshape(-1).view(np.uint8)).hexdigest()})
                    if j in layouts:
                        sequence = sequence.transpose(0, *(axis + 1 for axis in layouts[j]["permutation"]))
                        if sequence.shape[1:] != param.shape:
                            raise ValueError(f"{p.name} argument {j}: invalid physical input sequence layout")
                    size = _tensor_bytes(arg.tensor)
                    stride = _aligned_tensor_bytes(size)
                    aligned = np.zeros((count, stride), dtype=np.uint8)
                    aligned[:, :size] = np.ascontiguousarray(sequence).view(np.uint8).reshape(count, size)
                    base = _embed_argument(stream, embedded, weights, f"in_{i}_{j}", aligned, reusable=False)
                    first_value = f"{base} + (size_t)t * {stride}"
                elif source is not None:
                    if j in layouts:
                        raise ValueError(f"{p.name} argument {j}: a live result cannot use a file layout adapter")
                    first_value = final_output(*source)
                else:
                    value = _argument(p, arg, pending.pop(key, None) if arg.kind == "input" else None, files)
                    if j in layouts:
                        value = value.transpose(layouts[j]["permutation"])
                        if value.shape != param.shape:
                            raise ValueError(f"{p.name} argument {j}: invalid physical weight layout")
                    value = np.ascontiguousarray(value)
                    # File-backed buffers, like parameters, are const in merlin.c.
                    # Mutable state travels on the separate input and feedback edges.
                    first_value = _embed_argument(stream, embedded, weights, f"in_{i}_{j}", value,
                                                  reusable=arg.kind in STORED)
                if next_source is not None and count > 1:
                    if j in layouts:
                        raise ValueError(f"{p.name} argument {j}: recurrent state cannot use a file layout adapter")
                    size = _tensor_bytes(arg.tensor)
                    if key in rotations:
                        arguments.append(f"(t ? {output(*next_source)}[(t - 1) & 1] : {first_value})")
                        rotation_records.append({"phase": p.name, "input": key[1], "result": next_source[1],
                                                 "storage": "two_disjoint_buffers", "bytes_per_copy": size,
                                                 "eliminated_copies": count})
                    else:
                        state = f"state_{i}_{j}"
                        mutable_bytes += max(size, 1) + _TENSOR_ALIGNMENT - 1
                        declarations.append(f"static unsigned char {state}[{max(size, 1)}] "
                                            f"__attribute__((aligned({_TENSOR_ALIGNMENT})));")
                        arguments.append(f"(t ? {state} : {first_value})")
                        feedback.append(f"    memcpy({state}, {output(*next_source)}, {size});")
                else:
                    arguments.append(first_value)
            if described:
                arguments = [f"results_{i}", *(_descriptor(value, param.shape)
                                               for value, param in zip(arguments, params, strict=False))]
                words = sum(_descriptor_words(len(param.shape)) for param in params[len(physical):])
                declarations.append(f"static long results_{i}[{words}];")
            for j, (res, param) in enumerate(zip(p.results, params[len(physical):], strict=True)):
                if (not param.output or not matches_storage(param, res) or len(param.shape) != len(res.tensor.shape)
                        or any(0 <= size != stored for size, stored in zip(param.shape, res.tensor.shape, strict=True))):
                    raise ValueError(f"{p.name} output {j}: compiled signature differs from binding")
                if described:
                    continue
                symbol = output(p.name, j)
                size = max(_tensor_bytes(res.tensor), 1)
                if (p.name, j) in rotated_results:
                    stride = _aligned_tensor_bytes(size)
                    mutable_bytes += 2 * stride + _TENSOR_ALIGNMENT - 1
                    declarations.append(f"static unsigned char {symbol}[2][{stride}] "
                                        f"__attribute__((aligned({_TENSOR_ALIGNMENT})));")
                    arguments.append(f"{symbol}[t & 1]")
                    continue
                mutable_bytes += size + _TENSOR_ALIGNMENT - 1
                declarations.append(
                    f"static unsigned char {symbol}[{size}] __attribute__((aligned({_TENSOR_ALIGNMENT})));"
                )
                arguments.append(symbol)
            calls.append(f"  for (int t = 0; t < {count}; ++t) {{")
            calls.append(f"    merlin_phase_{i}({', '.join(arguments)});")
            calls.extend(feedback)
            calls.append("  }")
            files.clear()
        last = bundle.programs[-1]
        if goldens is not None:
            preparation, results = _session_checks(last, goldens, stream, embedded, final_output)
    if pending:
        raise ValueError(f"unknown or producer-bound session inputs: {list(pending)}")
    if sequences:
        raise ValueError(f"unknown or producer-bound session input sequences: {list(sequences)}")
    image_bytes = mutable_bytes + sum(max(size, 1) + _TENSOR_ALIGNMENT - 1 for _, _, size in embedded)
    far = bool(embedded) and (argument_layout == "far" or
                              (argument_layout == "auto" and image_bytes >= RV64_NEAR_IMAGE_BUDGET))
    extern = "extern const unsigned char *const {};" if far else "extern const unsigned char {}[];"
    declarations[:0] = [extern.format(symbol) for symbol, _, _ in embedded]
    # Use fixed-size rows so a UART, emulator or remote console need not support unbounded lines.
    code = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
"""
    code += cycle_reader.read_text() if cycle_reader is not None else r"""
static unsigned long cycle(void) {
  unsigned long v; __asm__ volatile("rdcycle %0" : "=r"(v) :: "memory"); return v;
}
"""
    if goldens is None:
        preparation = []
        results, word = [], 0
        for n, result in enumerate(last.results):
            if described:
                rank, width = len(result.tensor.shape), np.dtype(storage_dtype(result.tensor.dtype)).itemsize
                results.append(f"  emit_sized({n}, results_{len(phases) - 1} + {word}, {rank}, {width});")
                word += _descriptor_words(rank)
                continue
            results.append(f"  emit({n}, {final_output(last.name, n)}, {_tensor_bytes(result.tensor)});")
        results.extend([f'  printf("{MARKER} cycles=%lu mismatches=0\\n", elapsed);', "  return 0;"])
        code += r"""
static void emit(unsigned index, unsigned char *data, size_t bytes) {
  static const char hex[] = "0123456789abcdef";
  for (size_t off = 0; off < bytes; off += 32) {
    char text[65];
    size_t n = bytes - off < 32 ? bytes - off : 32;
    for (size_t j = 0; j < n; ++j) {
      text[2*j] = hex[data[off+j] >> 4];
      text[2*j+1] = hex[data[off+j] & 15];
    }
    text[2*n] = 0;
    printf("merlin-output %u %lu %s\n", index, (unsigned long)off, text);
  }
}
"""
    if described:
        code += r"""
static void emit_sized(unsigned index, const long *result, int rank, size_t width) {
  size_t bytes = width;
  printf("merlin-shape %u", index);
  for (int i = 0; i < rank; ++i) {
    printf(" %ld", result[3 + i]);
    bytes *= result[3 + i];
  }
  printf("\n");
  emit(index, (unsigned char *)result[1] + result[2] * width, bytes);
}
"""
    if stack_guard:
        code += rv64_stack.GUARD
        preparation.insert(0, rv64_stack.INITIALIZE)
        results.insert(0, rv64_stack.CHECK.format(overrun=STACK_OVERRUN_EXIT))
    code += "\n".join(declarations) + "\n__attribute__((noinline)) void forward(void) {\n"
    code += "\n".join(calls) + "\n}\n"
    code += "\nint main(void) {\n" + "\n".join(preparation)
    code += "\n  unsigned long start = cycle();\n  forward();\n"
    code += '  __asm__ volatile("fence rw, rw" ::: "memory");\n'
    code += "  unsigned long elapsed = cycle() - start;\n" + "\n".join(results) + "\n}\n"
    harness, arguments = out / "session.c", out / "arguments.S"
    harness.write_text(code)
    arguments.write_text(_assembly(binary, embedded, far))
    return SessionHarness(harness, arguments, far, tuple(sequence_records), tuple(rotation_records))


def read_outputs(log: Path, program):
    """Recover returned bytes in ordinal and offset order, including scalar and empty tensors.

    A result that the program sized itself has the shape that the program printed, not the declared one.
    """
    buffers = [bytearray() for result in program.results]
    tensors = [result.tensor for result in program.results]
    with log.open(errors="replace") as stream:
        for line in stream:
            if line.startswith("merlin-shape "):
                ordinal, *shape = line.split()[1:]
                if (not all(field.isdecimal() for field in (ordinal, *shape)) or int(ordinal) >= len(tensors)
                        or buffers[int(ordinal)] or len(shape) != len(tensors[int(ordinal)].shape)):
                    raise ValueError("invalid session result shape")
                tensors[int(ordinal)] = replace(tensors[int(ordinal)], shape=tuple(map(int, shape)))
            if not line.startswith("merlin-output "):
                continue
            fields = line.split()
            if len(fields) != 4:
                raise ValueError("invalid session readback")
            _, ordinal, offset, payload = fields
            if (not ordinal.isdecimal() or not offset.isdecimal()
                    or len(payload) not in range(2, 65, 2) or not hexadecimal(payload, lowercase=True)):
                raise ValueError("invalid session readback")
            ordinal, offset = int(ordinal), int(offset)
            if ordinal >= len(buffers) or len(buffers[ordinal]) != offset:
                raise ValueError("invalid session readback ordinal or offset")
            row = bytes.fromhex(payload)
            if offset + len(row) > _tensor_bytes(tensors[ordinal]):
                raise ValueError("oversized session readback")
            buffers[ordinal].extend(row)
    result = []
    for raw, tensor in zip(buffers, tensors, strict=True):
        if len(raw) != _tensor_bytes(tensor):
            raise ValueError("incomplete session readback")
        result.append(np.frombuffer(raw, dtype=storage_dtype(tensor.dtype)).reshape(tensor.shape))
    return tuple(result)
