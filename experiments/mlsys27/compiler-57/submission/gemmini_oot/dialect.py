"""Target-dialect view of a device program (generic MLIR syntax, one op per command or loop)."""
from __future__ import annotations

from .devir import Cmd, Fence, HostCode, Kernel, Loop, Mark, ScalarWord

_NAMES = {1: "mvin2", 2: "mvin", 3: "mvout", 4: "compute_preloaded", 5: "compute_accumulated", 6: "preload",
          7: "flush", 14: "mvin3"}


def _name(c: Cmd) -> str:
    return c.note if c.funct == 0 else _NAMES[c.funct]


def _text(x) -> str:
    if isinstance(x, ScalarWord):
        return f"(load32({_text(x.ptr)}) << 32) | {x.low}"
    parts = ([f"@{x.base.name}"] if x.base else []) + [f"i{v.id}*{c}" for v, c in x.terms]
    return " + ".join(parts + ([hex(x.const)] if x.const or not parts else []))


def emit_dialect(k: Kernel) -> str:
    out = ['"builtin.module"() ({', '  "gemmini.program"() ({']

    def go(nodes, ind):
        for n in nodes:
            if isinstance(n, Loop):
                out.append(f'{ind}"gemmini.loop"() ({{')
                go(n.body, ind + "  ")
                out.append(f'{ind}}}) {{iv = "i{n.var.id}", count = {n.var.count} : i64}} : () -> ()')
            elif isinstance(n, Mark):
                out.append(f'{ind}"gemmini.task"() {{index = {n.task} : i64}} : () -> ()')
            elif isinstance(n, HostCode):
                out.append(f'{ind}"gemmini.host_task"() : () -> ()')
            elif isinstance(n, Fence):
                out.append(f'{ind}"gemmini.fence"() : () -> ()')
            else:
                out.append(f'{ind}"gemmini.{_name(n)}"() {{rs1 = "{_text(n.rs1)}", rs2 = "{_text(n.rs2)}"}} : () -> ()')

    go(k.body, "    ")
    args = ", ".join(f'"{b.name}"' for b in k.args)
    return "\n".join(out + [f"  }}) {{args = [{args}]}} : () -> ()", "}) : () -> ()", ""])
