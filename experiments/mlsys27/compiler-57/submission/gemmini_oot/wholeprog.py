"""The explicit whole-program boundary: kernel_abi.kind = whole_program plus params.global_program_plan.

Used when the command vocabulary cannot state a source program exactly (a full-tensor int32 seed, a run-time
f32 readout scale, floating storage, host islands).  Every direct source operation is owned by exactly one
task; the lowered LLVM carries the same task index in `merlin.global_task`.
"""
from __future__ import annotations

import hashlib

from .linalg import ir
from .program import INPUT_ROLES, Program, Task


def bind_single_task(p: Program, func, kind="accel_mesh") -> Program:
    """Own all source operations with one device task.  `p` must declare every function argument (in order,
    input roles) and list its outputs in return order; each return must be a distinct operation result."""
    ops = ir.body_ops(func)
    index = {o: i for i, o in enumerate(ops)}
    names = [n for n, t in p.tensors.items() if t.role in INPUT_ROLES and t.data is None]
    p.entry_bindings = names
    p.source_values = [(index[v.owner], v.index, n) for v, n in zip(ir.returned(func), p.outputs, strict=True)]
    p.tasks = [Task(kind, list(range(len(ops))), list(range(len(p.ops))), names, list(p.outputs))]
    return p


def finish(p: Program, buffer: dict, kernel) -> dict:
    """Attach the whole-program declarations to a command buffer."""
    text = p.source_text.encode("utf-8")
    from .devir import HostCode, Mark
    counts, cur = [0] * len(p.tasks), 0
    for n in kernel.body:                       # static schedule items per task; ranges follow task order
        if isinstance(n, Mark):
            cur = n.task
        else:
            counts[cur] += 1 if isinstance(n, HostCode) else sum(1 for _ in kernel.walk([n]))
    regions = _regions(p.source_text)
    rows, at = [], 0
    for i, t in enumerate(p.tasks):
        n = max(counts[i], 1)
        rows.append({"task_index": i, "kind": t.kind, "source_op_indices": sorted(t.source_ops),
                     "source_region_ids": sorted({regions[j] for j in t.source_ops if regions[j] is not None}),
                     "instruction_start": at, "instruction_end": at + n, "reads": list(t.reads), "writes": list(t.writes)})
        at += n
    access = lambda t: "read" if t.role in INPUT_ROLES else "write"
    order = [n for n, t in p.tensors.items() if t.role in INPUT_ROLES and t.data is None]
    order += [n for n, t in p.tensors.items() if t.role == "intermediate"] + list(p.outputs)
    buffer["tensors"] = {n: buffer["tensors"][n] for n in order}
    buffer["kernel_abi"] = {"kind": "whole_program", "outputs": list(p.outputs),
                            "args": [{"tensor": n, "access": access(p.tensors[n])} for n in order]}
    buffer["params"]["global_program_plan"] = {
        "schema": "mixed_program_plan_v1", "source_sha256": hashlib.sha256(text).hexdigest(),
        "source_op_count": len(regions), "tasks": rows, "schedule_instruction_count": at,
        "prologue_instruction_range": [0, 0], "epilogue_instruction_range": [at, at],
        "entry_bindings": list(p.entry_bindings), "output_bindings": list(p.outputs),
        "source_values": [{"op_index": i, "result_index": j, "tensor": n} for i, j, n in p.source_values],
        "compiler_temporaries": [{"tensor": n, "source_op_index": i, "source_result_index": j, "purpose": why}
                                 for n, i, j, why in p.temporaries]}
    return buffer


def _regions(text: str) -> list:
    out = []
    for o in ir.body_ops(ir.load(text)):
        r = ir.attr(o, "prov.region_id")
        out.append(getattr(r, "data", None))
    return out
