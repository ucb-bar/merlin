from dataclasses import dataclass

from .abi import Param, prototype
from .device_calls import HOST_TEMPORARY_ALIGNMENT as HOST_TEMPORARY_ALIGNMENT

ALIGNMENT = 16


@dataclass(frozen=True)
class StaticDriver:
    source: str
    workspace_bytes: int


def static_driver(graph, *, inputs, returns, types, entries, host_temporaries=None):
    """Emit calls and allocate scratch using the linked graph's release schedule."""
    slots = {slot: f"inputs[{i}]" for i, slot in enumerate(inputs)}
    host_temporaries = host_temporaries or {}
    temporary_bytes = max(host_temporaries.values(), default=0)
    frames, free = {}, []
    workspace_bytes = 0
    declarations, calls = [], []
    has_callbacks = has_empty_slot = False
    for step, (entry, native) in zip(graph.steps, entries, strict=True):
        for slot in step.outputs:
            size = -(-types[slot].nbytes // ALIGNMENT) * ALIGNMENT
            if size == 0:
                slots[slot] = "empty"
                has_empty_slot = True
                continue
            block = next((block for block in free if block[1] >= size), None)
            if block is None:
                block = (workspace_bytes, size)
                workspace_bytes += size
            else:
                free.remove(block)
            frames[slot] = block
            slots[slot] = f"scratch + {block[0]}u"
        if native is not None:
            native = tuple(native)
            expected = [(types[slot].element, types[slot].shape, False) for slot in step.inputs]
            expected += [(types[slot].element, types[slot].shape, True) for slot in step.outputs]
            if [(param.element, param.shape, param.output) for param in native] != expected:
                raise ValueError(f"{entry}: native signature differs from the ordered graph slots")
            pointers = [f"(const void *)({slots[slot]})" for slot in step.inputs]
            pointers += [f"(void *)({slots[slot]})" for slot in step.outputs]
            if size := host_temporaries.get(entry):
                native = (*native, Param("temporary", "i8", (size,), output=True))
                pointers.append("host_temporary")
            declarations.append(prototype(native, named=False).replace("forward(", f"{entry}(", 1) + ";")
            calls.append(f"  {entry}({', '.join(pointers)});")
        else:
            has_callbacks = True
            args = ", ".join(slots[slot] for slot in step.inputs)
            outs = ", ".join(slots[slot] for slot in step.outputs)
            declarations.append(f"int {entry}(void *, const void *const *, void *const *);")
            args = f"(const void *[]){{{args}}}" if args else "NULL"
            outs = f"(void *[]){{{outs}}}" if outs else "NULL"
            calls.append(f"  if ((status = {entry}(context, {args}, {outs}))) return status;")
        for slot in step.release:
            if slot in frames:
                free.append(frames.pop(slot))
    checks = [f"!inputs[{i}]" for i in range(len(inputs))] + [f"!outputs[{i}]" for i in range(len(returns))]
    if inputs:
        checks.insert(0, "!inputs")
    if returns:
        checks.insert(0, "!outputs")
    lines = ["#include <stddef.h>", "#include <stdint.h>", "#include <string.h>", *dict.fromkeys(declarations),
             "static int merlin_forward(void *context, const void *const *inputs, void *const *outputs,",
             "                          void *workspace, size_t capacity) {",
             "  (void)context; (void)inputs; (void)outputs; (void)workspace; (void)capacity;"]
    if checks:
        lines.append(f"  if ({' || '.join(checks)}) return -1;")
    alignment = ALIGNMENT
    if temporary_bytes:
        alignment = HOST_TEMPORARY_ALIGNMENT
        offset = -(-workspace_bytes // alignment) * alignment
        workspace_bytes = offset + temporary_bytes
    if workspace_bytes:
        lines.extend([f"  if (!workspace || capacity < {workspace_bytes}u || (uintptr_t)workspace % {alignment}u) return -1;",
                      "  unsigned char *scratch = workspace;"])
    if temporary_bytes:
        lines.append(f"  void *host_temporary = scratch + {offset}u;")
    if has_empty_slot:
        lines.append(f"  _Alignas({ALIGNMENT}) unsigned char empty[{ALIGNMENT}];")
    if has_callbacks:
        lines.append("  int status;")
    lines.extend(calls)
    lines.extend(f"  memmove(outputs[{i}], {slots[slot]}, {types[slot].nbytes}u);" for i, slot in enumerate(returns))
    lines.extend(["  return 0;", "}", ""])
    return StaticDriver("\n".join(lines), workspace_bytes)
