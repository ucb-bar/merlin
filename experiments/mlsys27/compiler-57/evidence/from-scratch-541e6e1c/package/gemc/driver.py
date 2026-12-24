"""Command line driver: one lowering per input, printed as target MLIR, command buffer or LLVM artifact."""
from __future__ import annotations

import json
import sys

from . import cmdbuf, parse
from .errors import Decline


def compile_text(raw: bytes):
    """Returns (kernel or None, command buffer)."""
    text = raw.decode("utf-8")
    try:
        if parse.is_interface(text):
            from . import lower_iface
            return lower_iface.lower(text)
        from . import lower_linalg
        return lower_linalg.lower(raw)
    except Decline as d:
        return None, cmdbuf.declined(str(d))
    except (NotImplementedError, AssertionError, LookupError, AttributeError, ArithmeticError) as e:
        # An unforeseen program shape inside a family: state it, with where it stopped, instead of crashing.
        import traceback
        at = traceback.extract_tb(e.__traceback__)[-1]
        return None, cmdbuf.declined(f"internal limitation {type(e).__name__}: {e} at {at.name}:{at.lineno}")


def target_mlir(kernel, cb):
    """The scheduled target program: one gemmini operation per command, nested in its loops."""
    from .kir import Fence, Loop, Rocc, Task
    out = ["builtin.module {"]

    def expr(e):
        parts = [f"{b}{n}" for b, n in ([e.base] if e.base else [])] + [f"{c}*i{i}" for i, c in e.terms.items()]
        return "+".join(parts + [hex(e.const)])

    def walk(body, ind):
        for x in body:
            if isinstance(x, Loop):
                out.append(f'{ind}"gemmini.loop"() ({{')
                walk(x.body, ind + "  ")
                out.append(f"{ind}}}) {{iv = {x.iv} : i64, count = {x.count} : i64}} : () -> ()")
            elif isinstance(x, Rocc):
                out.append(f'{ind}"gemmini.rocc"() {{funct = {x.funct} : i64, rs1 = "{expr(x.rs1)}", '
                           f'rs2 = "{expr(x.rs2)}"}} : () -> ()')
            elif isinstance(x, Fence):
                out.append(f'{ind}"gemmini.fence"() : () -> ()')
            elif isinstance(x, Task):
                out.append(f'{ind}"gemmini.task"() {{index = {x.index} : i64, lane = "{x.lane}"}} : () -> ()')
            elif hasattr(x, "print_llvm"):
                out.append(f'{ind}"gemmini.host_nest"() {{instructions = {x.instructions} : i64}} : () -> ()')
            else:
                out.append(f'{ind}"gemmini.load_scale"() {{addr = "{expr(x.addr)}"}} : () -> ()')
    if kernel is not None:
        walk(kernel.body, "  ")
    else:
        out.append(f'  "gemmini.declined"() {{reason = {json.dumps(cb["declined"]["reason"])}}} : () -> ()')
    return "\n".join(out + ["}", ""])


def main(argv):
    raw = open(argv[-1], "rb").read()
    if "--verify-diagnostics" in argv:
        try:
            text = raw.decode("utf-8")
            if parse.is_interface(text):
                from . import iface
                iface.parse(text)
            else:
                parse.parse_linalg(text)
        except Exception as e:  # noqa: BLE001 - every parser failure is a diagnostic
            sys.stderr.write(f"error: {e}\n")
            return 1
        return 0
    kernel, cb = compile_text(raw)
    out = next((a.split("=", 1)[1] for a in argv if a.startswith("--emit-command-buffer=")), None)
    if out:
        with open(out, "w") as f:
            json.dump(cb, f)
    if "--emit-target-artifact" in argv:
        plan = cb.get("params", {}).get("global_program_plan")
        tag = None if plan is None else 0 if len(plan["tasks"]) == 1 else -1
        sys.stdout.write(kernel.to_llvm(tag=tag) if kernel else "builtin.module {\n}\n")
    elif not out:
        sys.stdout.write(target_mlir(kernel, cb))
    return 0
