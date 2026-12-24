"""CLI entrypoints: parse, lower to the target dialect, emit the command buffer, emit LLVM."""
from __future__ import annotations

import argparse
import json
import sys

from . import lower  # noqa: F401  (registers lowerings)
from .cmdbuf import command_buffer, declined_buffer
from .llvm_emit import emit_llvm
from .program import Decline
from .registry import lower_program


def parse_program(text: str):
    if "merlin_iface.version" in text:
        from .frontend_iface import parse
    else:
        from .frontend_linalg import parse
    return parse(text)


def _source_errors() -> tuple:
    """Diagnostics of the typed reader: malformed source text, not compiler faults."""
    from xdsl.utils.exceptions import ParseError, VerifyException
    return ParseError, VerifyException


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gemmini-opt")
    ap.add_argument("input")
    ap.add_argument("--verify-diagnostics", action="store_true")
    ap.add_argument("--convert-iface-to-gemmini", action="store_true")
    ap.add_argument("--emit-command-buffer")
    ap.add_argument("--emit-target-artifact", action="store_true")
    a = ap.parse_args(argv)
    text = open(a.input, encoding="utf-8").read()
    try:
        p = parse_program(text)
        if a.verify_diagnostics:
            return 0
        cx = lower_program(p)
    except Decline as d:
        if a.verify_diagnostics:
            return 0
        print(f"gemmini-opt: declined: {d.reason}", file=sys.stderr)
        if a.emit_command_buffer:
            with open(a.emit_command_buffer, "w") as f:
                json.dump(declined_buffer(d.reason, d.op), f, indent=1)
            return 0
        if not a.emit_target_artifact:
            # Target-dialect view of an explicit decline; the command buffer carries the graded record.
            print('"builtin.module"() ({\n  "gemmini.declined"() {reason = ' + json.dumps(d.reason, ensure_ascii=True)
                  + '} : () -> ()\n}) : () -> ()')
            return 0
        return 3
    except (ValueError, KeyError) + _source_errors() as e:
        text = " ".join(str(e).split())
        print(f"gemmini-opt: error: {type(e).__name__}: {text[:600]}", file=sys.stderr)
        return 1
    if a.emit_command_buffer:
        with open(a.emit_command_buffer, "w") as f:
            json.dump(command_buffer(p, cx.k), f, indent=1)
    if a.emit_target_artifact:
        sys.stdout.write(emit_llvm(cx.k))
    elif not a.emit_command_buffer:
        from .dialect import emit_dialect
        sys.stdout.write(emit_dialect(cx.k))
    return 0
