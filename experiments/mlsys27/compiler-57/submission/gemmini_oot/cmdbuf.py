"""Program -> persisted command buffer (experiment ABI v0.1)."""
from __future__ import annotations

from .program import Program


def _fenced(cmds: list, tensors: dict) -> list:
    """Insert the FENCE owed before a command which reads DRAM an earlier command wrote."""
    out, pending = [], set()
    for c in cmds:
        o = c["operands"]
        if c["opcode"] == "FENCE":
            pending = set()
        elif pending & ({v for k, v in o.items() if k != "dst"} | {c["attributes"].get("bias")}):
            out.append({"opcode": "FENCE", "operands": {}, "attributes": {}})
            pending = set()
        out.append(c)
        if o.get("dst") in tensors:
            pending.add(o["dst"])
    return out


def command_buffer(p: Program, kernel=None) -> dict:
    # Declaration order carries the pointer ABI: inputs first, then results in result order.
    order = [n for n, t in p.tensors.items() if n not in p.outputs] + list(p.outputs)
    tensors = {n: {"shape": list(p.tensors[n].shape), "dtype": p.tensors[n].dtype, "role": p.tensors[n].role}
               for n in order}
    cmds = []
    for o in p.ops:
        rows = o.persist if o.persist is not None else [{"opcode": o.kind.upper(), "operands": dict(o.operands),
                                                         "attributes": dict(o.attrs)}]
        for r in rows:
            cmds.append({"opcode": r["opcode"], "operands": dict(r["operands"]),
                         "attributes": {k: v for k, v in r.get("attributes", {}).items() if not k.startswith("prov.")}})
    cmds = _fenced(cmds, tensors)
    lanes = [{"command": i, "opcode": c["opcode"], "lane": "accel_mesh"} for i, c in enumerate(cmds)]
    cb = {"abi_version": "0.1", "target": "gemmini", "backend": "gemmini_oot", "tensors": tensors,
          "outputs": list(p.outputs), "commands": cmds, "params": {"lane_placement": lanes}}
    if p.tasks is not None:
        from .wholeprog import finish
        for i, t in enumerate(p.tasks):
            if t.host is not None:
                lanes.append({"task": i, "lane": "host_scalar", "reason": t.kind})
            elif all(p.ops[j].persist == [] for j in t.ops):    # device work with no exact ABI spelling
                lanes.append({"task": i, "lane": "accel_mesh", "kind": t.kind})
            elif not cmds:   # a device task whose operations have no command spelling still states its placement
                lanes += [{"task": i, "op": p.ops[j].kind, "lane": "accel_mesh", "source_op_indices": sorted(t.source_ops)}
                          for j in t.ops]
        finish(p, cb, kernel)
    return cb


def declined_buffer(reason: str, op: str | None) -> dict:
    d = {"reason": reason}
    if op:
        d["op"] = op
    return {"abi_version": "0.1", "target": "gemmini", "backend": "gemmini_oot", "commands": [], "declined": d}
