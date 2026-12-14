"""Lower elaborated FIRRTL to CIRCT HW IR with source locations and keep one module's closure.

``firtool --ir-hw`` stops after lowering to the hw/comb/seq dialects. ``--mlir-print-debuginfo``
keeps the Chisel ``@[file line:col]`` locators as MLIR locations. ``circt-opt`` then prints the
generic form with every location inline, which is the only form ``ir.py`` reads. Only the top
module and the modules it instantiates are kept.

Adapted from merlin@2451b813:src/merlin/target/rtl/extraction/{source_selection,extract_module}.py.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from merlin.infra.processes import run
from merlin.infra.toolchains import resolve

FIRTOOL_ARGS = ("--ir-hw", "--mlir-print-debuginfo", "--disable-annotation-unknown")
GENERIC_ARGS = ("--mlir-print-op-generic", "--mlir-print-debuginfo", "--mlir-print-local-scope")


class ClosureError(ValueError):
    """The requested top or one of its instantiated modules is not defined in the IR."""


@dataclass(frozen=True)
class Lowered:
    hw: Path  # complete firtool output, pretty form with location aliases
    generic: Path  # closure of the top module, generic form with inline locations
    modules: tuple[str, ...]
    inputs: dict


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lower(fir: Path, top: str, out: Path, *, firtool: str | None = None, circt_opt: str | None = None) -> Lowered:
    """Lower ``fir`` into ``out``; reuse earlier results when the inputs and tools are unchanged."""
    fir, out = Path(fir).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tools = [resolve("firtool", firtool), resolve("circt-opt", circt_opt)]
    inputs = {
        "firrtl": {"path": str(fir), "sha256": sha256(fir)},
        "top": top,
        "tools": {t.name: {"path": str(t.path), "version": t.version()} for t in tools},
        "firtool_args": list(FIRTOOL_ARGS),
        "generic_args": list(GENERIC_ARGS),
    }
    hw, generic, record = out / "design.hw.mlir", out / "top.generic.mlir", out / "lower.json"
    if record.exists() and hw.exists() and generic.exists():
        previous = json.loads(record.read_text())
        if previous["inputs"] == inputs:
            return Lowered(hw, generic, tuple(previous["modules"]), inputs)

    firtool_tool, circt_opt_tool = tools
    run([firtool_tool.path, fir, *FIRTOOL_ARGS, "-o", hw], log=out / "firtool.log")
    full = out / "design.generic.mlir"
    run([circt_opt_tool.path, *GENERIC_ARGS, hw, "-o", full], log=out / "circt-opt.log")
    text, modules = closure(full.read_text(), top)
    full.unlink()
    generic.write_text(text)
    record.write_text(json.dumps({"inputs": inputs, "modules": modules}, indent=1) + "\n")
    return Lowered(hw, generic, tuple(modules), inputs)


def _top_level_ops(text: str) -> list[list[str]]:
    """Split a generic ``builtin.module`` into its top-level operations, as line groups."""
    lines = text.splitlines()
    if not lines or not lines[0].startswith('"builtin.module"'):
        raise ClosureError("expected generic MLIR starting with a builtin.module")
    end = len(lines)
    while end and not lines[end - 1].startswith("})"):
        end -= 1
    ops: list[list[str]] = []
    for line in lines[1 : end - 1]:
        if line.startswith('  "'):
            ops.append([line])
        elif ops:
            ops[-1].append(line)
    return ops


def _attribute_values(line, name, kind):
    """Read the named attribute's token, ignoring strings and comments."""
    from xdsl.utils.lexer import Input, Span
    from xdsl.utils.mlir_lexer import MLIRLexer, MLIRTokenKind, StringLiteral

    if name not in line:
        return
    lexer = MLIRLexer(Input(line, "<CIRCT HW>"))
    token = lexer.lex()
    while token.kind != MLIRTokenKind.EOF:
        if token.kind == MLIRTokenKind.BARE_IDENT and token.text == name:
            token = lexer.lex()
            if token.kind == MLIRTokenKind.EQUAL:
                token = lexer.lex()
                if token.kind == kind:
                    span = token.span
                    if kind == MLIRTokenKind.AT_IDENT:
                        span = Span(span.start + 1, span.end, span.input)
                    yield StringLiteral.from_span(span).string_contents if span.text.startswith('"') else span.text
        token = lexer.lex()


def closure(text: str, top: str) -> tuple[str, list[str]]:
    """Return the generic text holding ``top`` and every module it transitively instantiates."""
    from xdsl.utils.mlir_lexer import MLIRTokenKind

    defined: dict[str, list[str]] = {}
    for op in _top_level_ops(text):
        if op[0].startswith(('  "hw.module"', '  "hw.module.extern"')):
            name = next(_attribute_values(op[-1], "sym_name", MLIRTokenKind.STRING_LIT), None)
            if name is None:
                raise ClosureError(f"module without a readable sym_name: {op[0][:80]}")
            defined[name] = op
    if top not in defined:
        raise ClosureError(f"top module {top!r} is not among {len(defined)} defined modules")
    order, seen, stack = [], set(), [top]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        if name not in defined:
            raise ClosureError(f"module {name!r} is instantiated but not defined")
        seen.add(name)
        order.append(name)
        instances = (line for line in defined[name] if line.lstrip().startswith('"hw.instance"')
                     or ' = "hw.instance"' in line)
        refs = {ref for line in instances for ref in _attribute_values(line, "moduleName", MLIRTokenKind.AT_IDENT)}
        stack.extend(sorted(refs - seen, reverse=True))
    kept = [line for name in defined if name in seen for line in defined[name]]
    return '"builtin.module"() ({\n' + "\n".join(kept) + "\n}) : () -> ()\n", order
