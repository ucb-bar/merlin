"""Write the C function that runs a linked graph: every call in order, with its scratch space laid out ahead of time."""

from dataclasses import dataclass

from .abi import Param, prototype
from .device_calls import HOST_TEMPORARY_ALIGNMENT as HOST_TEMPORARY_ALIGNMENT

ALIGNMENT = 16
# A table entry is a multiple of ALIGNMENT into the workspace, or it names an input (bit 0) or an output (bit 1).
_FILL_LIST = """static void merlin_list(void **list, const uint32_t *table, size_t count, const void *const *inputs,
                        void *const *outputs, unsigned char *scratch) {
  for (size_t i = 0; i < count; ++i)
    list[i] = table[i] & 1 ? (void *)inputs[table[i] >> 1] : table[i] & 2 ? outputs[table[i] >> 2] : scratch + table[i];
}"""


@dataclass(frozen=True)
class StaticDriver:
    source: str
    workspace_bytes: int


def static_driver(graph, *, inputs, returns, types, entries, host_temporaries=None, pointer_lists=False,
                  results_in_place=False):
    """Emit calls and allocate scratch using the linked graph's release schedule.

    A callback must finish with its two pointer lists before it returns. The lists of all calls share one place in
    the workspace, so the stack does not hold them. An empty list is NULL.

    With ``pointer_lists``, host regions take such a list too and need POINTER_LIST_ABI. Otherwise they are merlin.c
    functions with one C argument for each pointer. ``link_input`` refuses an object of the other ABI.

    The caller's outputs change only once no call can fail any more. By default every result is copied at the end, one
    after another, so a state and its update can share one buffer. An output may not overlap the workspace or an input
    that a later copy still reads.

    With ``results_in_place``, a host region after the last callback writes its results into the outputs without that
    copy. Such an output may not overlap the workspace or an input that is still read, by a call or because the graph
    returns it, and the driver returns -1 if it does. Two outputs that overlap are the caller's error, and the driver
    does not look for them.
    """
    slots = {slot: 2 * i + 1 for i, slot in enumerate(inputs)}
    host_temporaries = host_temporaries or {}
    temporary_bytes = max(host_temporaries.values(), default=0)
    frames, free = {}, []
    workspace_bytes = 0
    declarations, calls = [], []
    empty, list_length, has_callbacks = None, 0, False
    first = max((i for i, (_, native) in enumerate(entries) if native is None), default=-1) + 1
    placed, overlaps = {}, []
    for i, step in enumerate(graph.steps[first:] if results_in_place else (), first):
        for slot in step.outputs:
            if returns.count(slot) == 1 and types[slot].nbytes:
                placed[slot] = returns.index(slot)
                later = dict.fromkeys(name for names in (*(step.inputs for step in graph.steps[i:]), returns)
                                      for name in names if name in slots)
                overlaps += [(placed[slot], types[slot].nbytes, f"inputs[{slots[name] >> 1}]", types[name].nbytes)
                             for name in later if types[name].nbytes]

    def pointer(slot):
        if slot in placed:
            return f"outputs[{placed[slot]}]"
        return f"inputs[{slots[slot] >> 1}]" if slots[slot] & 1 else f"scratch + {slots[slot]}u"

    for step, (entry, native) in zip(graph.steps, entries, strict=True):
        for slot in step.outputs:
            if slot in placed:
                slots[slot] = 4 * placed[slot] + 2
                continue
            size = -(-types[slot].nbytes // ALIGNMENT) * ALIGNMENT
            if size == 0:
                if empty is None:
                    empty = workspace_bytes
                    workspace_bytes += ALIGNMENT
                slots[slot] = empty
                continue
            block = next((block for block in free if block[1] >= size), None)
            if block is None:
                block = (workspace_bytes, size)
                workspace_bytes += size
            else:
                free.remove(block)
            frames[slot] = block
            slots[slot] = block[0]
        table = [slots[slot] for slot in (*step.inputs, *step.outputs)]
        if table and (native is None or pointer_lists):
            list_length = max(list_length, len(table))
            calls.append(f"  {{ static const uint32_t table[] = {{{', '.join(f'{value}u' for value in table)}}};\n"
                         f"    merlin_list(list, table, {len(table)}u, inputs, outputs, scratch); }}")
        if native is not None:
            native = tuple(native)
            expected = [(types[slot].element, types[slot].shape, False) for slot in step.inputs]
            expected += [(types[slot].element, types[slot].shape, True) for slot in step.outputs]
            if [(param.element, param.shape, param.output) for param in native] != expected:
                raise ValueError(f"{entry}: native signature differs from the ordered graph slots")
            size = host_temporaries.get(entry)
            if pointer_lists:
                declarations.append('_Static_assert(sizeof(void *) == 8, "a region reads its list as 64-bit pointers");')
                declarations.append(f"void {entry}(void *, void *const *{', void *' if size else ''});")
                calls.append(f"  {entry}(NULL, {'list' if table else 'NULL'}{', host_temporary' if size else ''});")
            else:
                pointers = [f"(const void *)({pointer(slot)})" for slot in step.inputs]
                pointers += [f"(void *)({pointer(slot)})" for slot in step.outputs]
                if size:
                    native = (*native, Param("temporary", "i8", (size,), output=True))
                    pointers.append("host_temporary")
                declarations.append(prototype(native, named=False).replace("forward(", f"{entry}(", 1) + ";")
                calls.append(f"  {entry}({', '.join(pointers)});")
        else:
            has_callbacks = True
            declarations.append(f"int {entry}(void *, const void *const *, void *const *);")
            reads = "(const void *const *)list" if step.inputs else "NULL"
            writes = f"list + {len(step.inputs)}" if step.outputs else "NULL"
            calls.append(f"  if ((status = {entry}(context, {reads}, {writes}))) return status;")
        for slot in step.release:
            if slot in frames:
                free.append(frames.pop(slot))
    checks = [f"!outputs[{i}]" for i in range(len(returns))]
    if inputs:
        checks.insert(0, "!inputs")
    if returns:
        checks.insert(0, "!outputs")
    lines = ["#include <stddef.h>", "#include <stdint.h>", "#include <string.h>", *dict.fromkeys(declarations),
             *([_FILL_LIST] if list_length else []),
             "static int merlin_forward(void *context, const void *const *inputs, void *const *outputs,",
             "                          void *workspace, size_t capacity) {",
             "  (void)context; (void)inputs; (void)outputs; (void)workspace; (void)capacity;"]
    if checks:
        lines.append(f"  if ({' || '.join(checks)}) return -1;")
    if inputs:  # a program can have 100,000 inputs, too many terms for one condition
        lines.append(f"  for (size_t i = 0; i < {len(inputs)}; ++i) if (!inputs[i]) return -1;")
    alignment = ALIGNMENT
    if temporary_bytes:
        alignment = HOST_TEMPORARY_ALIGNMENT
        offset = -(-workspace_bytes // alignment) * alignment
        workspace_bytes = offset + temporary_bytes
    if list_length:
        list_offset = -(-workspace_bytes // ALIGNMENT) * ALIGNMENT
        workspace_bytes = list_offset + 8 * list_length
        if workspace_bytes >> 32:
            raise ValueError("static driver workspace exceeds the 32-bit offsets of its pointer tables")
    if workspace_bytes:
        lines.extend([f"  if (!workspace || capacity < {workspace_bytes}u || (uintptr_t)workspace % {alignment}u) return -1;",
                      "  unsigned char *scratch = workspace;"])
        overlaps += [(i, types[slot].nbytes, "workspace", workspace_bytes) for slot, i in placed.items()]
    lines.extend(f"  if ((uintptr_t)outputs[{i}] < (uintptr_t){other} + {other_size}u && "
                 f"(uintptr_t){other} < (uintptr_t)outputs[{i}] + {size}u) return -1;"
                 for i, size, other, other_size in overlaps)
    if temporary_bytes:
        lines.append(f"  void *host_temporary = scratch + {offset}u;")
    if list_length:
        lines.append(f"  void **list = (void **)(void *)(scratch + {list_offset}u);")
    if has_callbacks:
        lines.append("  int status;")
    lines.extend(calls)
    lines.extend(f"  memmove(outputs[{i}], {pointer(slot)}, {types[slot].nbytes}u);"
                 for i, slot in enumerate(returns) if slot not in placed)
    lines.extend(["  return 0;", "}", ""])
    return StaticDriver("\n".join(lines), workspace_bytes)
