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


def load_tile_dialect(path: Path, extra_dialects=()):
    """Load a trusted spec-generated tile module and a parser context for its host operations."""
    spec = importlib.util.spec_from_file_location("generated_tile", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load generated tile dialect from {path}")
    tile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tile)
    ctx = Context()
    for dialect in (Builtin, Func, tile.Tile, *extra_dialects):
        ctx.load_dialect(dialect)
    return tile, ctx


def run(directory, program, entry, activation, weight):
    tile, ctx = load_tile_dialect(directory / "dialect/tile/tile.py")
    module = Parser(ctx, program.read_text()).parse_module()
    module.verify()
    interpreter = Interpreter(module)
    interpreter.register_implementations(FuncFunctions())
    interpreter.register_implementations(tile.TileFunctions())
    (output,) = interpreter.call_op(entry, (activation, weight))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("entry")
    parser.add_argument("activation", type=Path)
    parser.add_argument("weight", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_bytes(run(Path(__file__).resolve().parents[1], args.program, args.entry,
                             args.activation.read_bytes(), args.weight.read_bytes()))
