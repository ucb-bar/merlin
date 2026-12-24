"""Lowering of interface programs: one documented command per source operation, one kernel."""
from __future__ import annotations

from importlib import import_module

from . import cmdbuf, iface
from .ctx import Ctx, Tensor
from .errors import Decline

# mnemonic -> (module, ABI opcode, operand keys); module.lower(ctx, op, operands, out)
WHOLE = {
    "movement": ("movement", "MOVEMENT", ("src",)),
    "concat": ("movement", "CONCAT", tuple(f"src{i}" for i in range(8))),
    "insert_slice": ("movement", "INSERT_SLICE", ("dest", "src")),
    "fill": ("movement", "FILL", ()),
    "window_sum": ("windows", "WINDOW_SUM", ("src",)),
    "affine_map": ("windows", "AFFINE_MAP", ("x", "y")),
    "residual_add": ("windows", "RESIDUAL_ADD", ("lhs", "rhs")),
    "bias_add": ("windows", "BIAS_ADD", ("src", "bias")),
    "conv2d": ("contraction", "CONV2D", ("ifm", "weight")),
    "matmul_batched": ("contraction", "BATCHED_MATMUL", ("a", "w")),
    "attention_qk": ("contraction", "ATTENTION_QK", ("q", "k")),
    "attention_pv": ("contraction", "ATTENTION_PV", ("p", "v")),
}


# target_contract.yaml readout_semantics.epilogue_capability: the stages each readout applies. A bias is not a readout
# stage; it is the accumulator seed of the contraction.
READOUT = {"i8": {"acc_scale", "relu", "maxpool"}, "i32": set()}


def check_readout(op):
    """Refuse a contraction whose command would declare a stage its readout does not perform."""
    if op.name not in ("commit", "conv2d", "attention_qk", "attention_pv"):
        return
    dt = op.attrs.get("output_dtype")
    bad = [s for s in op.attrs.get("epilogue", []) if s not in ("bias", "bias_add") and s not in READOUT.get(dt, READOUT["i8"])]
    if bad:
        raise Decline(f"no lowering for {iface.describe(op)}: the {dt} readout applies {sorted(READOUT.get(dt, READOUT['i8']))}, "
                      f"not {bad}")


def lower(text):
    """Returns (kernel, command buffer)."""
    ops = iface.parse(text)
    used = {o for op in ops for o in op.operands}
    leaves = [op for op in ops if op.name == "tensor"]
    results = [op for op in ops if isinstance(op.out, tuple) and op.name != "tensor"]
    outputs = [op for op in results if op.result not in used]
    if not outputs:
        raise Decline("interface program without a result: " + "; ".join(map(iface.describe, ops)))
    ctx = Ctx(len(leaves) + len(outputs))
    env, by_name, tensors = {}, {}, {}
    for i, op in enumerate(leaves):
        env[op.result] = by_name[op.attrs["name"]] = Tensor(op.attrs["name"], *op.out, ctx.k.arg(i))
        tensors[op.attrs["name"]] = (op.out, op.attrs["role"])
    slot = {op.result: len(leaves) + i for i, op in enumerate(outputs)}
    ctx.k.prologue()
    commands, handles, accs, resident = [], {}, {}, {}

    def dest(op):
        name = op.attrs["name"]
        tensors[name] = (op.out, "output" if op.result in slot else "intermediate")
        if op.result in slot:
            t = Tensor(name, *op.out, ctx.k.arg(slot[op.result]))
        else:
            t = ctx.temp(*op.out, name=name)
        env[op.result] = by_name[name] = t
        return t

    for op in ops:
        a = {k: v for k, v in op.attrs.items() if k != "name" and not k.startswith("prov.")}
        check_readout(op)
        if op.name == "tensor":
            continue
        if op.name == "resident_pack":
            handles[op.result] = resident[op.result] = env[op.operands[0]]
            commands.append(cmdbuf.command("RES_PACK", {"src": env[op.operands[0]].name, "dst": op.result}, a))
        elif op.name == "evict":
            commands.append(cmdbuf.command("EVICT", {"handle": op.operands[0]}, {}))
        elif op.name == "fence":
            ctx.k.fence()
            commands.append(cmdbuf.command("FENCE", {}, {}))
        elif op.name == "matmul":
            lhs, rhs = op.operands
            accs[op.result] = (env[lhs], handles.get(rhs) or env[rhs])
            opcode = "MATMUL_RESIDENT" if rhs in handles else "MATMUL"
            commands.append(cmdbuf.command(opcode, {"lhs": env[lhs].name, "rhs": rhs if rhs in handles else env[rhs].name,
                                                    "dst": op.result}, {}))
        elif op.name == "commit":
            lhs, w = accs[op.operands[0]]
            bias = by_name.get(a.get("bias"))
            out = dest(op)
            import_module(".contraction", __package__).commit(ctx, lhs, w, a, bias, out)
            operands = {"src": op.operands[0], "dst": out.name}
            if bias is not None:
                operands["bias"] = a["bias"]
            commands.append(cmdbuf.command("COMMIT", operands, a))
        elif op.name in WHOLE:
            module, opcode, keys = WHOLE[op.name]
            srcs = [handles.get(o) or env[o] for o in op.operands]
            if "bias" in a:
                a["bias"] = str(a["bias"])
                srcs.append(by_name[a["bias"]])
            out = dest(op)
            try:
                import_module("." + module, __package__).lower(ctx, op, srcs, out)
            except ModuleNotFoundError as e:
                raise Decline(f"no lowering for {iface.describe(op)} ({e})") from None
            operands = {k: (o if o in handles else env[o].name) for k, o in zip(keys, op.operands)}
            commands.append(cmdbuf.command(opcode, {**operands, "dst": out.name}, a))
        else:
            raise Decline("no lowering for " + iface.describe(op))
    ctx.k.fence()
    ctx.k.unroll()
    return ctx.k, cmdbuf.interface_buffer(commands, tensors, [op.attrs["name"] for op in outputs])
