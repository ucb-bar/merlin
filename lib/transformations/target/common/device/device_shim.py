"""The C adapter between compiled host code and a device kernel.

The host side of an offloaded contraction is an MLIR function call. Its lowered private declaration
passes a memref as ``(allocated, aligned, offset, sizes..., strides...)`` -- seven scalars for a rank-2
operand -- but calls the external ``_mlir_ciface_*`` as a result-descriptor pointer followed by one
pointer per operand descriptor. The device side is the target's own kernel. Under the logical
kernel ABI it takes dense row-major logical
tensors in the order the group's interface declares them.
Neither side can call the other directly, so something has to unpack one convention into the other.
That is all this emits.

Deliberately NOT emitted here: the kernel itself. The device kernel is the target's own backend
artifact -- the thing its compiler package builds and the thing its tests check -- and
regenerating a copy of it here would mean a model executes code that was never tested. The
shim declares the kernel ``extern`` and the archive supplies it.

One structural choice worth stating: a single ``void*``-based descriptor serves every element type.
The shim only passes pointers through -- it never reads an element -- and pointer fields have the same
size and alignment whatever they point at, so the struct is ABI-identical for i8, i32, f32 or a
microscaled format alike. The alternative, a typedef per dtype, is what forces the existing
matrix-unit shim to know which dtypes exist.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class LogicalBuffer:
    """One pointer of a kernel's logical interface: its name, direction, host role, shape and dtype.

    ``role`` is how the host call supplies it: ``input_<k>`` / ``weight_<k>`` / ``bias_<k>`` (the
    interface's own tensor roles, numbered in order) and ``out_<k>`` (the k-th result). A role the host
    call does not carry is a value with no host source."""

    name: str
    kind: str
    role: str
    shape: tuple[int, ...]
    dtype: str


def _memref_typedef(rank: int) -> str:
    if rank == 0:
        return "typedef struct { void *allocated; void *aligned; intptr_t offset; } merlin_lmemref_0d;"
    return (
        f"typedef struct {{ void *allocated; void *aligned; intptr_t offset; intptr_t sizes[{rank}]; "
        f"intptr_t strides[{rank}]; }} merlin_lmemref_{rank}d;"
    )


def _logical_entry(
    symbol: str,
    kernel: str,
    call: Sequence[LogicalBuffer],
    order: Sequence[LogicalBuffer],
    batch: int | None = None,
) -> str:
    """The expanded-memref entry for one call, plus its C-interface wrapper.

    Parameters arrive in the HOST CALL's order (``call`` carries the host shapes); the kernel is called
    in the logical ABI's order. Every buffer is checked against its shape (a contradiction returns an
    empty result rather than reaching the kernel) and must be dense row-major (otherwise trap), and no
    result may overlap another buffer. With ``batch`` every host buffer is ``batch`` disjoint slices of
    the kernel's logical tensor, and the kernel is called once per slice."""
    from merlin.compiler.target.common.device.shim import _elem_bytes

    params: list[str] = []
    shape_checks: list[str] = []
    stride_checks: list[str] = []
    spans: list[str] = []
    voids: list[str] = []
    for index, buf in enumerate(call):
        p = f"p{index}"
        rank = len(buf.shape)
        params += [f"void *{p}_alloc", f"void *{p}_aligned", f"intptr_t {p}_off"]
        params += [f"intptr_t {p}_s{d}" for d in range(rank)] + [f"intptr_t {p}_st{d}" for d in range(rank)]
        pitch = 1
        for d in reversed(range(rank)):
            shape_checks.append(f"{p}_s{d} != {buf.shape[d]}")
            stride_checks.append(f"{p}_st{d} != {pitch}")
            pitch *= buf.shape[d]
        rows = 1
        for extent in buf.shape[:-1]:
            rows *= extent
        cols = buf.shape[-1] if rank else 1
        spans.append(
            f"!merlin_span({p}_aligned, {p}_off, {rows}, {cols}, {_elem_bytes(buf.dtype)}u, &{p}_addr, &{p}_bytes)"
        )
        voids.append(f"(void){p}_alloc;")
    index_of = {buf.role: index for index, buf in enumerate(call)}
    outputs = [index for index, buf in enumerate(call) if buf.kind == "output"]
    disjoint = [
        f"!merlin_disjoint((void *)p{o}_addr, p{o}_bytes, (void *)p{other}_addr, p{other}_bytes)"
        for o in outputs
        for other in range(len(call))
        if other != o and not (call[other].kind == "output" and other < o)
    ]
    single = len(outputs) == 1
    result_t = f"merlin_lmemref_{len(call[outputs[0]].shape)}d" if single else f"{symbol}_results"
    lines: list[str] = []
    if not single:
        fields = " ".join(f"merlin_lmemref_{len(call[o].shape)}d r{k};" for k, o in enumerate(outputs))
        lines.append(f"typedef struct {{ {fields} }} {symbol}_results;")
    addr_decl = ", ".join(f"p{i}_addr, p{i}_bytes" for i in range(len(call)))
    lines.append(f"/* {symbol}: logical kernel ABI, pointer order {', '.join(b.name for b in order)}. */")
    lines.append(f"{result_t} {symbol}(\n    " + ",\n    ".join(params) + ")\n{")
    lines.append(f"  {result_t} r;\n  memset(&r, 0, sizeof r);")
    if shape_checks:
        lines.append(f"  if ({' || '.join(shape_checks)}) return r;")
        lines.append(f"  if ({' || '.join(stride_checks)}) __builtin_trap();")
    lines.append("  " + " ".join(voids))
    lines.append(f"  uintptr_t {addr_decl};")
    guard = " ||\n      ".join(spans + disjoint)
    lines.append(f"  if ({guard})\n    __builtin_trap();")
    if batch is None:
        args = ", ".join(f"(void *)p{index_of[buf.role]}_addr" for buf in order)
        lines.append(f"  {kernel}({args});")
    else:
        args = ", ".join(
            f"(void *)(p{index_of[buf.role]}_addr + (uintptr_t)slice * (p{index_of[buf.role]}_bytes / {batch}u))"
            for buf in order
        )
        lines.append(f"  for (long slice = 0; slice < {batch}; ++slice)\n    {kernel}({args});")
    for k, o in enumerate(outputs):
        target = "r" if single else f"r.r{k}"
        lines.append(f"  {target}.allocated = p{o}_alloc; {target}.aligned = p{o}_aligned; {target}.offset = p{o}_off;")
        for d in range(len(call[o].shape)):
            lines.append(f"  {target}.sizes[{d}] = p{o}_s{d}; {target}.strides[{d}] = p{o}_st{d};")
    lines.append("  return r;\n}")
    descriptors = ", ".join(f"const merlin_lmemref_{len(buf.shape)}d *d{i}" for i, buf in enumerate(call))
    fields: list[str] = []
    for i, buf in enumerate(call):
        fields += [f"d{i}->allocated", f"d{i}->aligned", f"d{i}->offset"]
        fields += [f"d{i}->sizes[{d}]" for d in range(len(buf.shape))]
        fields += [f"d{i}->strides[{d}]" for d in range(len(buf.shape))]
    lines.append(
        f"void _mlir_ciface_{symbol}({result_t} *result, {descriptors})\n"
        f"{{\n  *result = {symbol}(\n      " + ",\n      ".join(fields) + ");\n}"
    )
    return "\n".join(lines) + "\n"


def emit_logical_translation_unit(
    device: str,
    symbols: Mapping[str, tuple[Sequence[LogicalBuffer], Sequence[Mapping[str, Any]]]],
    *,
    kernel_symbol_for: Callable[[str], str],
    descriptor_results: bool = False,
) -> ShimUnit:
    """One entry per symbol, passing EVERY pointer of the kernel's logical interface.

    ``symbols[s] = (buffers, call)``: the kernel's logical buffers (in kernel
    order) and the host call's operands in call order, each ``{"role", "shape", "dtype"}`` -- what the
    rewrite that minted the call supplies (activation, stored weight, folded bias, destinations). Each
    buffer is matched to the call operand with its role; an interface value no operand supplies, or one
    whose host operand has another shape or dtype, is DECLINED by name, never called with a guess.
    """
    from merlin.compiler.target.common.device.shim import _RANK2_POINTER_GUARD, ShimUnit

    if type(descriptor_results) is not bool:
        raise ValueError("descriptor results require an explicit Boolean choice")
    if descriptor_results:
        raise NotImplementedError(
            "descriptor_results is not available: this library has no descriptor result identities"
        )
    entries: list[str] = []
    emitted: list[str] = []
    skipped: list[tuple[str, str]] = []
    ranks: set[int] = set()
    kernels: dict[str, int] = {}
    for sym in sorted(symbols):
        buffers, call = symbols[sym]
        by_role = {buf.role: buf for buf in buffers}
        supplied = {str(op.get("role")): op for op in call}
        missing = [buf for buf in buffers if buf.role not in supplied]
        if missing:
            skipped.append(
                (sym, "; ".join(f"interface value {b.name!r} ({b.role}) has no host source" for b in missing))
            )
            continue
        extra = [role for role in supplied if role not in by_role]
        if extra or len(supplied) != len(call):
            skipped.append(
                (sym, f"the host call passes {sorted(extra) or 'duplicate'} roles the interface does not take")
            )
            continue
        host = {r: tuple(int(v) for v in op.get("shape") or ()) for r, op in supplied.items()}
        # A BATCH IS A LOOP over disjoint slices: every host buffer is the same count of the kernel's
        # logical tensor, so the shim calls the one per-slice kernel once per slice.
        leading = {shape[0] for r, shape in host.items() if len(shape) == len(by_role[r].shape) + 1}
        batch = (
            next(iter(leading))
            if len(leading) == 1
            and all(
                len(shape) == len(by_role[r].shape) + 1 and shape[1:] == by_role[r].shape for r, shape in host.items()
            )
            else None
        )
        disagree = [
            f"interface value {by_role[r].name!r} is {list(by_role[r].shape)} {by_role[r].dtype}, "
            f"the host supplies {list(host[r])} {op.get('dtype')}"
            for r, op in supplied.items()
            if (batch is None and host[r] != by_role[r].shape) or str(op.get("dtype")) != by_role[r].dtype
        ]
        if disagree:
            skipped.append((sym, "; ".join(disagree)))
            continue
        if not any(buf.kind == "output" for buf in buffers):
            skipped.append((sym, "the interface declares no result"))
            continue
        call_buffers = [replace(by_role[str(op["role"])], shape=host[str(op["role"])]) for op in call]
        ranks.update(len(buf.shape) for buf in call_buffers)
        kernel = kernel_symbol_for(sym)
        kernels[kernel] = len(buffers)
        entries.append(_logical_entry(sym, kernel, call_buffers, buffers, batch))
        emitted.append(sym)
    if not emitted:
        return ShimUnit(text="", skipped=tuple(skipped))
    typedefs = "\n".join(_memref_typedef(rank) for rank in sorted(ranks))
    externs = "\n".join(
        f"extern void {k}({', '.join(f'void *arg_{i}' for i in range(n))});" for k, n in sorted(kernels.items())
    )
    text = (
        f"/* Generated by merlin.compiler.target.common.device.shim for device {device!r} (logical kernel ABI). Do not edit.\n"
        " * Each entry hands the kernel every pointer of its logical interface, dense row-major, in the\n"
        " * interface's own order; the kernels are supplied by the archive. */\n"
        "#include <stdint.h>\n#include <string.h>\n\n"
        f"{typedefs}\n{_RANK2_POINTER_GUARD}\n{externs}\n\n"
        + "\n".join(entries)
        + f"/* {len(emitted)} entry point(s) emitted. */\n"
    )
    return ShimUnit(
        text=text,
        symbols=tuple(emitted),
        kernels=tuple(sorted(kernels)),
        skipped=tuple(skipped),
    )
