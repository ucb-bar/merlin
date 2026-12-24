"""Persisted command buffers: the shared finalization of both carriers."""
from __future__ import annotations

import hashlib

BACKEND = "gemc_xdsl"
READS = ("src", "lhs", "rhs", "bias", "x", "y", "ifm", "weight", "a", "w", "q", "k", "p", "v", "dest",
         *(f"src{i}" for i in range(8)))


def command(opcode, operands, attributes):
    return {"opcode": opcode, "operands": operands, "attributes": attributes}


def _placement(commands):
    return [{"command_index": i, "opcode": c["opcode"], "lane": "mesh"} for i, c in enumerate(commands)]


def _with_fences(commands):
    """A command that reads a tensor an earlier command wrote follows a FENCE after that write."""
    out, dirty, handle = [], set(), {}
    for c in commands:
        ops = c["operands"]
        if c["opcode"] == "RES_PACK":
            handle[ops["dst"]] = ops["src"]
        reads = {handle.get(ops[k], ops[k]) for k in READS if k in ops}
        if c["opcode"] == "FENCE":
            dirty.clear()
        elif reads & dirty:
            out.append(command("FENCE", {}, {}))
            dirty.clear()
        out.append(c)
        if "dst" in ops and c["opcode"] != "RES_PACK":
            dirty.add(ops["dst"])
    return out


def interface_buffer(commands, tensors, outputs):
    commands = _with_fences(commands)
    cb = {
        "abi_version": "0.1", "target": "gemmini", "backend": BACKEND,
        "tensors": {n: {"shape": list(shape), "dtype": dt, "role": role} for n, ((shape, dt), role) in tensors.items()},
        "commands": commands,
        "params": {"lane_placement": _placement(commands)},
    }
    if any(t["role"] == "intermediate" for t in cb["tensors"].values()):
        cb["outputs"] = outputs
    return cb


def declined(reason, op=None):
    d = {"reason": reason}
    if op:
        d["op"] = op
    return {"abi_version": "0.1", "target": "gemmini", "backend": BACKEND, "tensors": {}, "commands": [], "declined": d}


def whole_program_buffer(source: bytes, func, args, results, kernel, tasks=None):
    """The task plan of a linalg function, bound to its exact source operations.

    args / results: [(name, shape, dtype)] in pointer order; the k-th result is the k-th returned value.
    tasks: [{lane, reason, ops: source op indices, reads, writes, count}] in emission order; by default the whole
    function is one fused device task.
    """
    ops = [o for o in func.body.block.ops if o.name != "func.return"]
    ret = func.body.block.last_op
    owner = {r: (i, j) for i, o in enumerate(ops) for j, r in enumerate(o.results)}
    n = kernel.instruction_count()
    tensors = {name: {"shape": list(s), "dtype": d, "role": "input"} for name, s, d in args}
    tensors.update({name: {"shape": list(s), "dtype": d, "role": "output"} for name, s, d in results})
    names_out = [r[0] for r in results]
    if tasks is None:
        tasks = [dict(lane="mesh", ops=list(range(len(ops))), reads=[a[0] for a in args], writes=names_out, count=n)]
    rows, placement, at = [], [], 0
    for i, t in enumerate(tasks):
        regions = sorted({ops[j].attributes["prov.region_id"].data for j in t["ops"] if "prov.region_id" in ops[j].attributes})
        rows.append({"task_index": i, "kind": t["lane"], "source_op_indices": t["ops"], "source_region_ids": regions,
                     "instruction_start": at, "instruction_end": at + t["count"], "reads": t["reads"], "writes": t["writes"]})
        at += t["count"]
        placement.append({"task_index": i, "region_ids": regions, "lane": t["lane"]})
        if t.get("reason"):
            placement[-1]["reason"] = t["reason"]
    n = at
    values = [{"op_index": owner[v][0], "result_index": owner[v][1], "tensor": t}
              for v, t in zip(ret.operands, names_out) if v in owner]
    plan = {
        "schema": "mixed_program_plan_v1", "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_op_count": len(ops),
        "tasks": rows,
        "schedule_instruction_count": n, "prologue_instruction_range": [0, 0],
        "epilogue_instruction_range": [n, n], "entry_bindings": [a[0] for a in args],
        "source_values": values, "output_bindings": names_out, "compiler_temporaries": [],
    }
    return {
        "abi_version": "0.1", "target": "gemmini", "backend": BACKEND, "operand_naming": "positional",
        "tensors": tensors, "outputs": names_out,
        "kernel_abi": {"kind": "whole_program", "outputs": names_out,
                       "args": [{"tensor": a[0], "access": "read"} for a in args]
                       + [{"tensor": r, "access": "write"} for r in names_out]},
        "commands": [],
        "params": {"global_program_plan": plan,
                   "lane_placement": placement},
    }
