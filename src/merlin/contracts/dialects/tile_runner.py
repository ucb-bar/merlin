"""Run a generated virtual tile function on raw operand bytes."""

import argparse
import importlib.util
from pathlib import Path

from xdsl.context import Context
from xdsl.dialects.builtin import Builtin
from xdsl.dialects.func import Func
from xdsl.interpreter import Interpreter
from xdsl.interpreters.func import FuncFunctions

from merlin.common.xdsl_parse import parse_module


def run_program(directory, program, entry, arguments):
    spec = importlib.util.spec_from_file_location("generated_tile", directory / "dialect/tile/tile.py")
    tile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tile)
    ctx = Context()
    for dialect in (Builtin, Func, tile.Tile):
        ctx.load_dialect(dialect)
    module = parse_module(ctx, program.read_text())
    module.verify()
    interpreter = Interpreter(module)
    interpreter.register_implementations(FuncFunctions())
    interpreter.register_implementations(tile.TileFunctions())
    return interpreter.call_op(entry, tuple(arguments))


def run(directory, program, entry, activation, weight):
    (output,) = run_program(directory, program, entry, (activation, weight))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("entry")
    parser.add_argument("single_tile", type=Path, nargs="*", metavar="BUFFER",
                        help="single-tile shorthand: activation weight output")
    parser.add_argument("--argument", type=Path, action="append", default=[], help="one input buffer, in ABI order")
    parser.add_argument("--result", type=Path, action="append", default=[], help="one output buffer, in ABI order")
    args = parser.parse_args()
    if args.single_tile:
        if len(args.single_tile) != 3 or args.argument or args.result:
            parser.error("supply activation, weight and output, or use --argument and --result")
        arguments, results = args.single_tile[:2], args.single_tile[2:]
    else:
        arguments, results = args.argument, args.result
        if not arguments or not results:
            parser.error("supply input and output buffers")
    outputs = run_program(Path(__file__).resolve().parents[1], args.program, args.entry,
                          [path.read_bytes() for path in arguments])
    if len(outputs) != len(results):
        parser.error(f"program returned {len(outputs)} buffers, got {len(results)} output paths")
    for path, output in zip(results, outputs, strict=True):
        path.write_bytes(output)
