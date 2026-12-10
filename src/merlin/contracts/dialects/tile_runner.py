"""Run a generated virtual tile function on raw operand bytes."""

import argparse
import importlib.util
from pathlib import Path

from xdsl.context import Context
from xdsl.dialects.builtin import Builtin
from xdsl.dialects.func import Func
from xdsl.interpreter import Interpreter
from xdsl.interpreters.func import FuncFunctions
from xdsl.parser import Parser


def run(directory, program, entry, *operands):
    """Call ``entry`` with one raw byte string per tile operand, in argument order."""
    spec = importlib.util.spec_from_file_location("generated_tile", directory / "dialect/tile/tile.py")
    tile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tile)
    ctx = Context()
    for dialect in (Builtin, Func, tile.Tile):
        ctx.load_dialect(dialect)
    module = Parser(ctx, program.read_text()).parse_module()
    module.verify()
    interpreter = Interpreter(module)
    interpreter.register_implementations(FuncFunctions())
    interpreter.register_implementations(tile.TileFunctions())
    (output,) = interpreter.call_op(entry, tuple(operands))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("entry")
    parser.add_argument("files", type=Path, nargs="+",
                        help="one file per operand in argument order (activation, weight, ...), then the output")
    args = parser.parse_args()
    *inputs, out = args.files
    if not inputs:
        parser.error("expected at least one operand file before the output file")
    out.write_bytes(run(Path(__file__).resolve().parents[1], args.program, args.entry,
                        *(path.read_bytes() for path in inputs)))
